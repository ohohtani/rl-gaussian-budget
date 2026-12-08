# -*- coding: utf-8 -*-
"""Sanity tests for the pieces every result depends on (no data, no checkpoint; a few seconds on CPU/GPU).
    python test_core.py        (or, with pytest installed: python -m pytest test_core.py)
1. block order: the policy input maps (grpo.block_maps), the policy output (Policy.forward) and the merge
   operator (merge.blockify) must index the same 2x2 block with the same number.
2. Gaussian count after merging: kept blocks contribute 4, merged blocks 1 -> 131072 * (1 - 0.75 * m) at budget m.
3. the budget shift: sigmoid(logit + s) averages to m (training).
4. the per-scene logit standardisation leaves the ranking (= the test-time action) unchanged.
5. grpo.bernoulli_logp (the per-block log-prob every estimator uses) matches torch.distributions.Bernoulli.
6. grpo.local_rewards itself, with a synthetic renderer of known error maps: the reward of each block is minus the
   box-averaged error at the pixel its Gaussian projects to; blocks behind the camera or outside the image get 0 and
   visibility 0; the scene reward is the PSNR of each mask.
7. grpo.topk_mask (the test-time action of every evaluation): exactly round(m * Nb) blocks, the highest scores.
8. grpo.advantages, the advantage training computes: GRPO / PPO scene reward (group-standardised), the block reward
   (zero group mean per block, A = 0 for unseen blocks, no gradient for a block every sample treated alike), and
   REINFORCE's EMA baseline (initialisation, update, scene and block reward, skipped update) against hand formulas.
9. the PPO surrogate (grpo.ppo_loss): at ratio 1 its gradient equals the score-function loss -mean(A log pi); the
   clip removes the gradient only on the side the advantage pushes towards (both signs of A).
10. the PPO update actually run by training (grpo.ppo_update) takes exactly E optimizer steps for E = 1, 2, 4, 8.
11. every update refuses a non-finite loss or gradient (grpo.sgd_step) instead of stepping.
12. grpo.py's command-line defaults equal integrity.DEFAULTS (what run_jobs.py compares job lines with), the
    checkpoint check's shapes equal grpo.Policy's, and invalid settings (G < 2 in every mode, even window, m = 1, ...)
    are refused.
13. (--data) the block reward is read at the right place on real data: a block's Gaussian projected into its own
    context camera lands inside the block's top-left pixel (a real RE10K test scene; the fraction is printed).
    python test_core.py --data     (exits non-zero if the --data test cannot run: missing data, checkpoint or GPU)
"""
import sys
import torch
import common as C
import merge as M
import grpo as Gp

V, H, W = 2, 256, 256
NB = V * (H // 2) * (W // 2)


def fake_scene(seed=0):
    g = torch.Generator().manual_seed(seed)
    N = V * H * W
    A = torch.randn(N, 3, 3, generator=g)
    gs = C.Gaussians(torch.randn(1, N, 3, generator=g) + torch.tensor([0, 0, 5.0]),
                     (A @ A.transpose(1, 2) + 0.1 * torch.eye(3))[None],
                     torch.randn(1, N, 3, 25, generator=g), torch.rand(1, N, generator=g))
    ctx = {"image": torch.rand(1, V, 3, H, W, generator=g), "extrinsics": torch.eye(4).repeat(1, V, 1, 1)}
    return gs, ctx


def test_block_order():
    gs, ctx = fake_scene()
    maps = Gp.block_maps(gs, ctx)                                  # (v, 24, 128, 128)
    col_pol = maps[:, :12].permute(0, 2, 3, 1).reshape(NB, 3, 4)   # same flattening as Policy.forward: (v, h2, w2)
    img = ctx["image"][0]
    col_mrg = M.blockify(img.permute(0, 2, 3, 1).reshape(-1, 3))  # (Nb, 4, 3), merge.py's order
    assert torch.allclose(col_pol + 0.5, col_mrg.permute(0, 2, 1), atol=1e-6), "policy and merge disagree on block order"
    # opacity channels too (a Gaussian-side quantity, not only the image)
    op_pol = maps[:, 16:20].permute(0, 2, 3, 1).reshape(NB, 4) + 0.5
    assert torch.allclose(op_pol, M.blockify(gs.opacities[0]), atol=1e-6)


def test_merge_count():
    gs, _ = fake_scene()
    orig, mer = M.merged_all(gs)
    for m in (0.0, 0.5, 0.75, 1.0):
        mask = torch.zeros(NB, dtype=torch.bool); mask[torch.randperm(NB)[:int(round(m * NB))]] = True
        out = M.assemble(orig, mer, mask)
        assert out.means.shape[1] == int(round(4 * NB * (1 - 0.75 * m))), (m, out.means.shape)
        assert out.means.shape[1] == out.covariances.shape[1] == out.harmonics.shape[1] == out.opacities.shape[1]
    # a merged block = its top-left Gaussian with covariance x4
    assert torch.equal(mer[0], orig[0][:, 0]) and torch.allclose(mer[1], orig[1][:, 0] * 4)


def test_budget():
    Gp.Policy.KAPPA = 2.0
    torch.manual_seed(0)                      # untrained weights: unseeded, the std check failed on some draws
    pol = Gp.Policy()
    gs, ctx = fake_scene(1)
    with torch.no_grad():
        l = pol(Gp.block_maps(gs, ctx))
        assert abs(l.mean().item()) < 1e-4 and abs(l.std().item() - 2.0) < 0.02   # standardised x kappa (eps 1e-6 matters for an untrained net)
        for m in (0.5, 0.75, 0.9):
            s = Gp.shift_for(l, m)
            assert abs(torch.sigmoid(l + s).mean().item() - m) < 1e-3, m
            topk = torch.zeros_like(l, dtype=torch.bool); topk[l.argsort(descending=True)[:int(round(m * NB))]] = True
            assert topk.sum().item() == int(round(m * NB))


def test_standardisation_keeps_ranking():
    pol = Gp.Policy()
    gs, ctx = fake_scene(2)
    with torch.no_grad():
        Gp.Policy.KAPPA = None; raw = pol(Gp.block_maps(gs, ctx))
        Gp.Policy.KAPPA = 2.0; std = pol(Gp.block_maps(gs, ctx))
    assert torch.equal(raw.argsort(), std.argsort())


def test_logprob():
    p = torch.rand(1000).clamp(0.01, 0.99)
    masks = torch.rand(3, 1000) < p                                  # (G, Nb), as in training
    lp = Gp.bernoulli_logp(masks, p)                                 # the function every estimator uses
    ref = torch.distributions.Bernoulli(probs=p).log_prob(masks.float())
    assert lp.shape == masks.shape and torch.allclose(lp, ref, atol=1e-4)


class Skip(Exception):
    pass


def _skip(msg):
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def test_local_rewards_readout():
    """grpo.local_rewards itself (the function training calls), with a synthetic renderer whose error map is known:
    one target camera at the origin looking down +z (normalised intrinsics), blocks whose Gaussian projects onto known
    pixel centres, one block behind the camera and one outside the image.  R[g, i] must be minus the win x win box
    average (zero padding) of mask g's squared-error map at block i's pixel; invisible blocks get R = 0 and vis = 0."""
    torch.manual_seed(0)
    Hh, Ww, win, Z = 24, 32, 9, 2.0
    pix = [(0, 0), (5, 7), (12, 20), (Hh - 1, Ww - 1)]                 # (row, col) of the visible blocks
    pts = [[((c + 0.5) / Ww - 0.5) * Z, ((r + 0.5) / Hh - 0.5) * Z, Z] for r, c in pix]
    pts += [[0.0, 0.0, -Z], [2.0 * Z, 0.0, Z]]                         # behind the camera; projects to x = 2.5 (outside)
    mer = (torch.tensor(pts),)
    K = torch.tensor([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1]])
    tgt = {"extrinsics": torch.eye(4)[None, None], "intrinsics": K[None, None]}
    gt = torch.rand(1, 3, Hh, Ww)
    delta = torch.randn(1, 3, Hh, Ww) * 0.1
    masks = torch.tensor([[1, 0, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    render = lambda mk: gt + delta * (1 + mk.float().sum())          # noqa: E731 (a different error map per mask)
    R, vis, r = Gp.local_rewards(None, None, mer, masks, tgt, gt, win, render=render)
    assert R.shape == (3, 6) and torch.isfinite(R).all()
    assert vis.tolist() == [1, 1, 1, 1, 0, 0]
    h = win // 2
    for g, mk in enumerate(masks):
        emap = ((render(mk) - gt) ** 2).mean(1)[0]                     # (H, W)
        for i, (row, col) in enumerate(pix):
            want = emap[max(row - h, 0):row + h + 1, max(col - h, 0):col + h + 1].sum() / win ** 2
            assert torch.allclose(R[g, i], -want, rtol=1e-5, atol=1e-7), (g, i, R[g, i].item(), -want.item())
        assert (R[g, 4:] == 0).all()
        assert torch.allclose(r[g], Gp.psnr(render(mk), gt))


def test_topk_mask():
    torch.manual_seed(0)
    s = torch.randn(1000)
    for m in (0.5, 0.75, 0.9):
        mk = Gp.topk_mask(s, m)
        assert mk.dtype == torch.bool and mk.sum().item() == int(round(m * 1000))
        assert s[mk].min() > s[~mk].max()                              # exactly the highest scores are merged


def test_advantages_group():
    """GRPO / PPO (scene reward) and the block reward (lgrpo, ppo --local): grpo.advantages, the function training uses"""
    torch.manual_seed(0)
    G, N = 8, 50
    r = torch.randn(G)
    A, st = Gp.advantages("grpo", False, r, None, None, (None, None), 0.95)
    assert A.shape == (G,) and abs(A.mean().item()) < 1e-6 and torch.allclose(A, (r - r.mean()) / (r.std() + 1e-6))
    assert st == (None, None)
    Ap, _ = Gp.advantages("ppo", False, r, None, None, (None, None), 0.95)
    assert Ap.shape == (G, 1) and torch.equal(Ap[:, 0], A)              # PPO: the same advantage for every block
    Rb = torch.randn(G, N); vis = (torch.rand(N) > 0.2).float(); vis[3] = 0
    for mode, local in (("lgrpo", False), ("ppo", True)):
        A, _ = Gp.advantages(mode, local, r, Rb, vis, (None, None), 0.95)
        assert A.shape == (G, N) and (A[:, vis == 0] == 0).all()        # blocks no target view sees: no credit
        assert A.mean(0).abs().max().item() < 1e-6                      # zero mean over the group, per block
    # a block every sample treated alike gets no gradient: its advantages sum to zero over the group
    p = torch.full((N,), 0.7, requires_grad=True)
    masks = torch.rand(G, N) < 0.7; masks[:, 5] = True; masks[:, 6] = False
    A, _ = Gp.advantages("lgrpo", False, r, Rb, torch.ones(N), (None, None), 0.95)
    (-(A * Gp.bernoulli_logp(masks, p)).mean()).backward()
    assert p.grad[5].abs().item() < 1e-6 and p.grad[6].abs().item() < 1e-6 and p.grad.abs().max().item() > 1e-4


def test_advantages_reinforce():
    """REINFORCE's EMA baseline: initialised from the first group, then updated; compared with the formula by hand"""
    r1, r2, ema = torch.tensor([20.0, 21.0, 23.0, 22.0]), torch.tensor([24.0, 22.0, 21.0, 25.0]), 0.9
    A1, st = Gp.advantages("reinforce", False, r1, None, None, (None, None), ema)
    b, v = r1.mean().item(), r1.var().item() + 1e-2
    assert torch.allclose(A1[:, 0], (r1 - b) / (v ** 0.5 + 1e-6))
    b2 = ema * b + (1 - ema) * r1.mean().item(); v2 = ema * v + (1 - ema) * ((r1 - b2) ** 2).mean().item()
    assert st == (b2, v2)
    A2, st2 = Gp.advantages("reinforce", False, r2, None, None, st, ema)  # second scene: the running baseline
    assert torch.allclose(A2[:, 0], (r2 - b2) / (v2 ** 0.5 + 1e-6))
    assert st2 == (ema * b2 + (1 - ema) * r2.mean().item(),
                   ema * v2 + (1 - ema) * ((r2 - (ema * b2 + (1 - ema) * r2.mean().item())) ** 2).mean().item())
    # block reward: the baseline is over the visible blocks' rewards, invisible blocks get A = 0
    Rb = torch.tensor([[-1.0, -2.0, -9.0], [-3.0, -1.0, -9.0]]); vis = torch.tensor([1.0, 1.0, 0.0])
    A, st = Gp.advantages("reinforce", True, None, Rb, vis, (None, None), ema)
    rv = Rb[:, :2]; b, v = rv.mean().item(), rv.var().item() + 1e-12
    assert torch.allclose(A, (Rb - b) / (v ** 0.5 + 1e-12) * vis[None]) and (A[:, 2] == 0).all()
    # no visible block: no update, baseline unchanged
    A, st3 = Gp.advantages("reinforce", True, None, Rb, torch.zeros(3), st, ema)
    assert A is None and st3 == st


def test_ppo_surrogate():
    torch.manual_seed(0)
    G, N, clip = 4, 50, 0.2
    lp_old = -torch.rand(G, N)
    A = torch.randn(G, N)
    # ratio 1 (first epoch): same gradient as the score-function loss
    x1 = lp_old.clone().requires_grad_(True)
    Gp.ppo_loss(x1, lp_old, A, clip).backward()
    x2 = lp_old.clone().requires_grad_(True)
    (-(A * x2).mean()).backward()
    assert torch.allclose(x1.grad, x2.grad)
    # ratio far above 1 + clip: no gradient where A > 0 (already pushed up), full gradient where A < 0
    x = (lp_old + 1.0).requires_grad_(True)
    Gp.ppo_loss(x, lp_old, A, clip).backward()
    assert (x.grad[A > 0] == 0).all() and (x.grad[A < 0] != 0).all()
    # ratio far below 1 - clip: no gradient where A < 0, full gradient where A > 0
    x = (lp_old - 1.0).requires_grad_(True)
    Gp.ppo_loss(x, lp_old, A, clip).backward()
    assert (x.grad[A < 0] == 0).all() and (x.grad[A > 0] != 0).all()


class _CountingAdam(torch.optim.Adam):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.steps = 0

    def step(self, *a, **k):
        self.steps += 1; return super().step(*a, **k)


def test_ppo_update_steps():
    torch.manual_seed(0); Gp.Policy.KAPPA = 2.0
    maps = torch.randn(2, 24, 8, 8)                                 # 128 blocks
    for E in (1, 2, 4, 8):
        pol = Gp.Policy(); opt = _CountingAdam(pol.parameters(), lr=1e-3)
        w0 = [q.detach().clone() for q in pol.parameters()]
        l = pol(maps); p = torch.sigmoid(l + Gp.shift_for(l.detach(), 0.75))
        masks = torch.rand(4, l.numel()) < p.detach()
        A = torch.randn(4, l.numel())
        assert Gp.ppo_update(pol, opt, maps, masks, p, A, 0.75, E, 0.2) == E
        assert opt.steps == E, (E, opt.steps)
        assert any(not torch.equal(a, b) for a, b in zip(w0, pol.parameters(), strict=True))


def test_update_guards():
    pol = Gp.Policy(); opt = _CountingAdam(pol.parameters(), lr=1e-3)
    w = next(pol.parameters())
    for bad in (w.sum() * float("nan"),                              # non-finite loss
                torch.sqrt(w - w.detach()).sum()):                   # finite loss (0), infinite gradient
        try:
            Gp.sgd_step(pol, opt, bad, "test"); raise AssertionError("no error")
        except FloatingPointError:
            pass
    assert opt.steps == 0


def test_cli_defaults_and_checks():
    import integrity as I
    ap = Gp.build_parser()
    d = vars(ap.parse_args([])); d.pop("overwrite")
    assert d == I.DEFAULTS, set(d.items()) ^ set(I.DEFAULTS.items())
    assert {k: tuple(v.shape) for k, v in Gp.Policy().state_dict().items()} == I.policy_shapes()
    for argv in (["--mode", "reinforce", "--G", "1"], ["--G", "0"], ["--win", "8"], ["--m", "1"], ["--ppo_epochs", "0"],
                 ["--mode", "lgrpo", "--scene_reward", "mse"], ["--mode", "grpo", "--lpips_w", "0.05"]):
        try:
            Gp.check_args(ap, ap.parse_args(argv)); raise AssertionError("accepted: %s" % argv)
        except SystemExit:
            pass


def test_projection_on_real_scene():
    """Needs data + checkpoint + GPU (run: python test_core.py --data).  The block reward reads the target-view error at
    the projection of each merged block's Gaussian.  Projecting into the block's OWN context camera must give back the
    block's top-left pixel (MVSplat Gaussians are unprojected from the pixel centres), so the reward is read at the
    right place.  Skipped when the checkpoint or the RE10K test data is missing."""
    import os
    if not (os.path.exists(os.path.join(C.HERE, "checkpoints", "re10k.ckpt")) and os.path.isdir(os.path.join(C.DATA, "test"))
            and torch.cuda.is_available()):
        _skip("test_projection_on_real_scene needs checkpoints/re10k.ckpt, data/re10k/test and a GPU")
    from src.geometry.projection import project
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    ex = next(iter(C.iterate(cfg))); b = C.to_batch(ex); ctx = b["context"]
    with torch.no_grad():
        g = enc(ctx, 0, deterministic=False)
        _, orig, mer = M.block_features(g, ctx["image"])
        mu = mer[0].reshape(V, H // 2, W // 2, 3)
        errs = []
        for v in range(V):
            xy, front = project(mu[v].reshape(-1, 3), ctx["extrinsics"][0, v], ctx["intrinsics"][0, v])   # normalised [0,1]
            ii, jj = torch.meshgrid(torch.arange(H // 2, device="cuda"), torch.arange(W // 2, device="cuda"), indexing="ij")
            want = torch.stack([(2 * jj + 0.5) / W, (2 * ii + 0.5) / H], -1).reshape(-1, 2)            # top-left pixel centre
            err_px = ((xy - want).abs() * torch.tensor([W, H], device="cuda")).max(-1).values
            assert front.all(), "a block lies behind its own camera"
            # MVSplat shifts each Gaussian by a learned sub-pixel offset, so "right place" = inside its own pixel
            assert (err_px <= 0.5 + 1e-3).float().mean().item() > 0.999, (err_px.median().item(), err_px.max().item())
            errs.append(err_px)
    e = torch.cat(errs)
    print("    projection: %d / %d blocks within 0.5 px of their pixel centre (median %.3f px, max %.3f px)" % (
        int((e <= 0.5 + 1e-3).sum()), e.numel(), e.median().item(), e.max().item()))


if __name__ == "__main__":
    tests = [test_block_order, test_merge_count, test_budget, test_standardisation_keeps_ranking, test_logprob,
             test_local_rewards_readout, test_topk_mask, test_advantages_group, test_advantages_reinforce,
             test_ppo_surrogate, test_ppo_update_steps, test_update_guards, test_cli_defaults_and_checks]
    if "--data" in sys.argv:
        tests.append(test_projection_on_real_scene)
    skipped = []
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Skip as e:
            skipped.append(t.__name__)
            print("SKIP", t.__name__, "--", e)
    if skipped:
        print("NOT all tests ran: %d skipped" % len(skipped))
        sys.exit(1)
    print("all %d tests passed" % len(tests))
