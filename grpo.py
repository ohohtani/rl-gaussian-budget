# -*- coding: utf-8 -*-
"""Gaussian-budget policy for a frozen feed-forward 3DGS model (MVSplat), trained with reinforcement learning.

Problem.  MVSplat outputs one Gaussian per pixel of each context view.  For every 2x2 pixel block the policy decides
merge (1 Gaussian, see merge.py) or keep (4 Gaussians); exactly a fraction m of the blocks is merged.
MDP.      One scene = one step of a contextual bandit.
            state  : per-block maps from the context views only (block_maps: RGB, relative log depth, opacity, log cov)
            action : a 32,768-dim binary vector (2 views x 128 x 128 blocks), merge = 1
            reward : rendering quality of the merged scene in a training target view (never a test scene)
Policy.   A dilated CNN gives one logit per block.  Training samples Bernoulli(sigmoid(logit + s)) masks, where the
          shift s makes the expected merge fraction m; testing merges exactly the top round(m*Nb) logits.

  --mode grpo       G masks per scene, reward = scene PSNR, group-relative advantage (r - mean_G) / std_G
  --mode lgrpo      block-wise reward (local_rewards): each block gets the blurred target-view error at the place its
                    Gaussian projects to; advantage is group-relative PER BLOCK.  (the method proposed in the report)
  --mode reinforce  scene PSNR, advantage against a running (EMA) baseline shared by all scenes -- no group
  --mode ppo        group-relative advantage, ppo_epochs clipped updates on the per-block probability ratios
  --local           with reinforce / ppo: use the block-wise reward of lgrpo instead of the scene PSNR
  --lpips_w w       block-wise reward on MSE + w * LPIPS (per-pixel maps) instead of MSE alone
All modes render G=8 masks per scene, so the render budget per step is the same.  They differ in the reward (scene or
block-wise) and the advantage, and PPO also in compute: it takes ppo_epochs optimizer steps per sampled group
(the others take one).

    python grpo.py --mode lgrpo --steps 2000 --eval_every 250 --seed 0
Outputs runs/<mode>_m<m>_s<seed><tag>.json (curve + per-scene test metrics + the SHA-256 of the .pt saved with the
last eval) and .pt (policy weights).  A name that already holds a complete run, or a run with other settings, is
refused unless --overwrite; an interrupted run is restarted.  Files that are replaced are moved to runs/_set_aside/
(integrity.py), never deleted.
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common as C
import integrity as I
import merge as M
from src.geometry.projection import project


def block_maps(g, ctx):
    """GT-free per-block input maps from the context views, (v, 24, 128, 128).
    Channel groups (4 = the 4 pixels of a block): RGB 12 | log distance to the camera, centred per view 4 |
    opacity 4 | log covariance trace, centred per view 4."""
    v = ctx["image"].shape[1]
    img = ctx["image"][0]                                                  # v,3,256,256
    x = img.reshape(v, 3, 128, 2, 128, 2).permute(0, 1, 3, 5, 2, 4).reshape(v, 12, 128, 128)
    mu = g.means[0].reshape(v, 256, 256, 3)
    cam = ctx["extrinsics"][0][:, :3, 3]                                   # c2w translation = camera centre
    d = (mu - cam[:, None, None]).norm(dim=-1).clamp_min(1e-4).log()
    d = d - d.mean(dim=(1, 2), keepdim=True)
    op = g.opacities[0].reshape(v, 256, 256)
    tr = g.covariances[0].diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12).log().reshape(v, 256, 256)
    tr = tr - tr.mean(dim=(1, 2), keepdim=True)

    def blk(t):                                                            # (v,256,256) -> (v,4,128,128)
        return t.reshape(v, 128, 2, 128, 2).permute(0, 2, 4, 1, 3).reshape(v, 4, 128, 128)
    return torch.cat([x - 0.5, blk(d), blk(op) - 0.5, blk(tr) * 0.1], 1)


class Policy(nn.Module):
    """3x3 conv 24->64, five 3x3 convs with dilation 1,2,4,8,1 (GELU), 1x1 conv -> one logit per block.
    Receptive field ~35x35 blocks.  ~0.2M parameters."""
    KAPPA = None   # set from --kappa

    def __init__(self, c=24, h=64):
        super().__init__()
        L = [nn.Conv2d(c, h, 3, padding=1), nn.GELU()]
        for dil in (1, 2, 4, 8, 1):
            L += [nn.Conv2d(h, h, 3, padding=dil, dilation=dil), nn.GELU()]
        L += [nn.Conv2d(h, 1, 1)]
        self.net = nn.Sequential(*L)

    def forward(self, x):                      # (v,24,128,128) -> (v*128*128,) logits, block order = merge.blockify
        l = self.net(x)[:, 0].reshape(-1)
        if Policy.KAPPA is not None:
            # Per-scene standardisation removes the logit-SCALE degree of freedom.  Without it the policy drove the
            # logits to about -1e3, the budget shift saturated at its bound and training merged far fewer blocks than
            # m (budget reward hacking, see the report).  The ranking, i.e. the test-time action, is unchanged.
            l = (l - l.mean()) / (l.std() + 1e-6) * Policy.KAPPA
        return l


def shift_for(logits, m, iters=40):
    """bisection for s with mean(sigmoid(logits + s)) = m.  Used as a constant (no gradient through s)."""
    lo, hi = -30.0, 30.0
    with torch.no_grad():
        for _ in range(iters):
            s = 0.5 * (lo + hi)
            if torch.sigmoid(logits + s).mean() < m: lo = s
            else: hi = s
    return 0.5 * (lo + hi)


def topk_mask(score, m):
    """the test-time action: merge exactly the round(m * Nb) blocks with the highest score (policy logit, or minus a
    rule's cost).  Used by every evaluation (grpo.evaluate, eval130, eval_budget, eval_dtu, figures, mask analysis)."""
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[score.argsort(descending=True)[:int(round(m * score.numel()))]] = True
    return mask


def psnr(pred, gt):
    """mean over target views of the per-view PSNR"""
    return (-10 * torch.log10(((pred.clamp(0, 1) - gt) ** 2).mean(dim=(1, 2, 3)))).mean()


def bernoulli_logp(masks, p):
    """per-block log-probability of the sampled masks, (G, Nb)"""
    mf = masks.float()
    return mf * torch.log(p + 1e-8) + (1 - mf) * torch.log(1 - p + 1e-8)


def ppo_loss(lp_new, lp_old, A, clip):
    """PPO clipped surrogate, factor-wise: one probability ratio per block (G, Nb), clipped separately, then averaged.
    (The ratio of the joint 32,768-block action would be a product of 32,768 factors; this is the per-factor version.)"""
    ratio = torch.exp(lp_new - lp_old)
    return -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()


_LPIPS = None


def lpips_map(pred, gt):
    """per-pixel LPIPS (VGG, as in MVSplat's metric), (V, 1, H, W)"""
    global _LPIPS  # noqa: PLW0603 (lazily built once, shared by all calls)
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(pred.device).eval()
        for q in _LPIPS.parameters(): q.requires_grad_(False)
    return _LPIPS(gt, pred.clamp(0, 1), normalize=True)


def local_rewards(dec, orig, mer, masks, tgt, gt, win, lpips_w=0.0, render=None):
    """Block-wise (local-credit) reward shared by lgrpo and --local reinforce/ppo.
    R[g, i] = -(win x win box-blurred error map of the target-view render under mask g, sampled at the projection of
    block i's Gaussian), averaged over the target views in which block i is visible (in front and inside the image).
    error map = per-pixel squared error (+ lpips_w * per-pixel LPIPS when lpips_w > 0).
    render(mask) -> (Vt, 3, H, W) target-view images; default: MVSplat's decoder on the merged scene (training always
    uses the default; test_core.py passes a synthetic renderer to check the read-out on known error maps).
    Returns R (G, Nb), visibility (Nb,) as 0/1 and the scene PSNR of each mask (G,)."""
    xy, front = project(mer[0][None], tgt["extrinsics"][0][:, None], tgt["intrinsics"][0][:, None])  # Vt,Nb,2 in [0,1]
    ok = (front & (xy >= 0).all(-1) & (xy <= 1).all(-1)).float()
    grid = (xy * 2 - 1)[:, None]                                          # Vt,1,Nb,2 for grid_sample
    R = []; rr = []
    for mk in masks:
        pred = C.render(dec, M.assemble(orig, mer, mk), tgt) if render is None else render(mk)
        # unclamped render (the metrics clamp to [0,1]); measured on 10 training scenes: 0.14% of the channels fall
        # outside [0,1] and the block advantages with / without clamping correlate at >= 0.99998
        emap = ((pred - gt) ** 2).mean(1, keepdim=True)                  # Vt,1,H,W
        if lpips_w > 0:
            emap = emap + lpips_w * lpips_map(pred, gt)
        err = F.avg_pool2d(emap, win, 1, win // 2)
        e = F.grid_sample(err, grid, align_corners=False)[:, 0, 0]       # Vt,Nb
        # where() instead of e * ok: a block that projects outside / behind a view can have a non-finite sample, and
        # NaN * 0 is NaN.  For finite samples this is the same number as e * ok.
        R.append(-torch.where(ok > 0, e, torch.zeros_like(e)).sum(0) / ok.sum(0).clamp_min(1)); rr.append(psnr(pred, gt))
    R = torch.stack(R)
    if not torch.isfinite(R).all():
        raise FloatingPointError("non-finite block reward (render or error map): %d entries" % (~torch.isfinite(R)).sum())
    return R, (ok.sum(0) > 0).float(), torch.stack(rr)


def evaluate(pol, enc, dec, cfg_test, n, m):
    """first n scenes of the official RE10K evaluation index; exact top-k merge; returns {scene: (PSNR, SSIM, LPIPS)}"""
    pol.eval(); out = {}
    for k, ex in enumerate(C.iterate(cfg_test)):
        if k >= n: break
        b = C.to_batch(ex)
        with torch.no_grad():
            # deterministic=False is what MVSplat's own test code passes; its multi-view depth predictor ignores the flag,
            # so encoding and rendering are deterministic (re-evaluating a saved policy reproduces the metrics bit for bit)
            g = enc(b["context"], 0, deterministic=False)
            _, orig, mer = M.block_features(g, b["context"]["image"])
            l = pol(block_maps(g, b["context"]))
            mask = topk_mask(l, m)
            out[b["scene"][0]] = C.metrics(C.render(dec, M.assemble(orig, mer, mask), b["target"]), b["target"]["image"][0])
    pol.train()
    return out


_replace = I.replace          # os.replace retried on Windows file locks (kept under its old name)


def check_budget(p, m, where):
    frac = p.detach().mean().item()        # the expected merge fraction must equal m (budget reward hacking guard)
    if abs(frac - m) >= 0.01:
        raise RuntimeError("budget not met (%s): expected merge fraction %.3f vs m %.2f" % (where, frac, m))


def sgd_step(pol, opt, loss, where):
    """the single policy update used by every mode: finite loss -> backward -> finite gradient norm -> clip -> step"""
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss (%s)" % where)
    opt.zero_grad(); loss.backward()
    gn = nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
    if not torch.isfinite(gn):
        raise FloatingPointError("non-finite gradient norm (%s)" % where)
    opt.step()


def advantages(mode, local, r, Rb, vis, ema_state, ema):
    """Advantage of one sampled group, per estimator (REPORT 3.1).  r: scene reward (G,); Rb, vis: block reward (G, Nb)
    and visibility (Nb,) for the block-reward modes (None otherwise); ema_state = (baseline, variance) of REINFORCE,
    (None, None) before its first update.  Returns (A, ema_state):
      grpo              (G,)     (r - mean_G r) / (std_G r + 1e-6)
      lgrpo, ppo --local (G, Nb) D / (std(D) + 1e-12) * vis,  D = Rb - mean_G Rb   (group-relative per block)
      ppo               (G, 1)   as grpo, broadcast over the blocks
      reinforce         (G, 1) or (G, Nb) against the EMA baseline shared by all scenes, initialised from the first
                        group; A is None (no update, baseline unchanged) when no block is visible in any target view."""
    if mode == "grpo":
        return (r - r.mean()) / (r.std() + 1e-6), ema_state
    if mode == "lgrpo" or (mode == "ppo" and local):
        D = Rb - Rb.mean(0, keepdim=True)                                     # group-relative per block
        return D / (D.std() + 1e-12) * vis[None], ema_state                   # blocks seen by no target: A = 0
    if mode == "ppo":
        return ((r - r.mean()) / (r.std() + 1e-6))[:, None], ema_state
    # reinforce: running baseline shared by all scenes (no group): EMA of the reward and of its variance
    ema_b, ema_v = ema_state
    rv = Rb[:, vis > 0] if local else r
    if rv.numel() == 0:                  # no block visible in any target view: no reward, no update, baseline unchanged
        return None, ema_state
    if ema_b is None:                    # first step with a reward (= step 1 unless it had no visible block)
        ema_b, ema_v = rv.mean().item(), rv.var().item() + (1e-12 if local else 1e-2)
    if local:
        A = (Rb - ema_b) / (ema_v ** 0.5 + 1e-12) * vis[None]
    else:
        A = ((r - ema_b) / (ema_v ** 0.5 + 1e-6))[:, None]
    ema_b = ema * ema_b + (1 - ema) * rv.mean().item()
    ema_v = ema * ema_v + (1 - ema) * ((rv - ema_b) ** 2).mean().item()
    return A, (ema_b, ema_v)


def ppo_update(pol, opt, maps, masks, p, A, m, epochs, clip, where=""):
    """PPO on one sampled group: `epochs` policy updates in total.  Update 0 uses the probabilities p the masks were
    sampled with (ratio 1); every later update re-runs the policy (with the budget shift) on the same masks."""
    lp_old = bernoulli_logp(masks, p).detach()
    for ep in range(epochs):
        if ep > 0:
            l = pol(maps); s = shift_for(l.detach(), m); p = torch.sigmoid(l + s)
            check_budget(p, m, "%s PPO epoch %d" % (where, ep))
        sgd_step(pol, opt, ppo_loss(bernoulli_logp(masks, p), lp_old, A, clip), "%s PPO epoch %d" % (where, ep))
    return epochs


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="lgrpo", choices=["grpo", "lgrpo", "reinforce", "ppo"])
    ap.add_argument("--local", action="store_true", help="reinforce/ppo: use the block-wise reward of lgrpo")
    ap.add_argument("--ppo_epochs", type=int, default=4, help="ppo: policy updates per sampled group")
    ap.add_argument("--ppo_clip", type=float, default=0.2)
    ap.add_argument("--ema", type=float, default=0.95, help="reinforce: EMA decay of the reward baseline")
    ap.add_argument("--m", type=float, default=0.75, help="fraction of blocks merged (0.75 -> 44%% of the Gaussians)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--G", type=int, default=8, help="masks sampled (= renders) per scene")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--win", type=int, default=9, help="block reward: box-blur window (pixels)")
    ap.add_argument("--lpips_w", type=float, default=0.0, help="block reward: error map = MSE + lpips_w * LPIPS map "
                                                               "(0.05 = MVSplat's own training loss weight)")
    ap.add_argument("--kappa", type=float, default=2.0, help="per-scene standardised logits x kappa; <=0 = raw logits: "
                                                             "the logits then run away and the budget assert below stops "
                                                             "training within 50 steps (the hacked run kept in "
                                                             "runs/invalid_budgetleak predates that assert)")
    ap.add_argument("--scene_reward", default="psnr", choices=["psnr", "mse"],
                    help="scene reward of grpo/ppo/reinforce without --local: psnr (all reported scene-reward runs) or "
                         "mse = -(unclamped squared error averaged over target views and pixels), the same error the "
                         "block reward uses; isolates the reward unit from the PSNR log transform")
    ap.add_argument("--tag", default="")
    ap.add_argument("--overwrite", action="store_true", help="retrain even if runs/<name> already holds a complete run "
                                                              "or one with other settings (the old files are set aside)")
    return ap


def check_args(ap, a):
    if a.G < 2:
        ap.error("--G must be >= 2: the group-relative advantage divides by the group's std, and REINFORCE's baseline "
                 "is initialised from the variance of the first group")
    if a.win < 1 or a.win % 2 == 0:
        ap.error("--win must be a positive odd number (centred box window)")
    if a.ppo_epochs < 1 or not 0 < a.m < 1 or a.steps < 1 or a.eval_every < 1:
        ap.error("need --ppo_epochs >= 1, 0 < --m < 1, --steps >= 1, --eval_every >= 1")
    if a.scene_reward != "psnr" and (a.mode == "lgrpo" or a.local):
        ap.error("--scene_reward only applies to the scene reward (grpo, or ppo/reinforce without --local)")
    if a.lpips_w > 0 and not (a.mode == "lgrpo" or a.local):
        ap.error("--lpips_w only changes the block-wise reward (lgrpo or --local)")
    if a.local and a.mode not in ("reinforce", "ppo"):
        ap.error("--local is for reinforce/ppo (lgrpo is GRPO with the block-wise reward)")


def main():
    ap = build_parser(); a = ap.parse_args(); check_args(ap, a)
    want = {k: v for k, v in vars(a).items() if k != "overwrite"}
    name = I.run_name(want)
    os.makedirs(os.path.join(C.HERE, "runs"), exist_ok=True)
    with I.exclusive(os.path.join(C.HERE, "runs", name)):   # one training per run name (runs/<name>.lock)
        train(ap, a, want, name)


def train(ap, a, want, name):
    # one definition of a finished run for grpo.py, run_jobs.py and the evaluations (integrity.run_status)
    state, why = I.run_status(name, want)
    if state in I.NEED_OVERWRITE and not a.overwrite:
        ap.error("runs/%s: %s%s -- pass --overwrite to set it aside and train again, or use another --tag"
                 % (name, state, (" (%s)" % why) if why else ""))
    if state != "absent":                                    # partial runs and --overwrite: keep the old files aside
        print("setting aside runs/%s (%s %s):" % (name, state, why), I.set_aside(name, state), flush=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    Policy.KAPPA = a.kappa if a.kappa > 0 else None
    cfg_test = C.load_cfg()
    cfg_train = C.load_cfg(sampler="bounded", extra=["dataset.view_sampler.warm_up_steps=0",
                                  "dataset.view_sampler.initial_min_distance_between_context_views=45",
                                  "dataset.view_sampler.initial_max_distance_between_context_views=192"])
    enc, dec = C.load_model(cfg_test)
    for p in list(enc.parameters()) + list(dec.parameters()): p.requires_grad_(False)   # MVSplat stays frozen
    log = dict(args=want, curve=[])
    pol = Policy().cuda()
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr)

    def stream():                               # RE10K train chunks, shuffled by MVSplat's loader (seeded above)
        while True:
            for ex in C.iterate(cfg_train, "train"):
                yield ex
    data = stream(); t0 = time.time(); rs = []; ema_state = (None, None)
    for step in range(1, a.steps + 1):
        b = C.to_batch(next(data)); tgt = b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(b["context"], 0, deterministic=False)
            _, orig, mer = M.block_features(g, b["context"]["image"])
            maps = block_maps(g, b["context"])
        l = pol(maps); s = shift_for(l.detach(), a.m)
        p = torch.sigmoid(l + s)
        check_budget(p, a.m, "step %d" % step)  # budget check on every step: expected merge fraction must equal m
        with torch.no_grad():
            masks = torch.rand(a.G, l.numel(), device="cuda") < p.detach()       # G x Nb Bernoulli samples
            Rb = vis = None
            if a.mode == "lgrpo" or a.local:
                Rb, vis, r = local_rewards(dec, orig, mer, masks, tgt, gt, a.win, a.lpips_w)
                r_psnr = r
            else:
                preds = [C.render(dec, M.assemble(orig, mer, mk), tgt) for mk in masks]
                r_psnr = torch.stack([psnr(pr, gt) for pr in preds])
                r = r_psnr if a.scene_reward == "psnr" else torch.stack([-((pr - gt) ** 2).mean() for pr in preds])
        if not torch.isfinite(r).all():       # e.g. PSNR of a render equal to the target (MSE 0): stop, do not train on it
            raise FloatingPointError("non-finite scene reward at step %d: %s" % (step, r.tolist()))
        rs.append(r_psnr.mean().item())                                           # logged as PSNR whatever the reward

        A, ema_state = advantages(a.mode, a.local, r, Rb, vis, ema_state, a.ema)
        if a.mode == "ppo":
            ppo_update(pol, opt, maps, masks, p, A, a.m, a.ppo_epochs, a.ppo_clip, "step %d" % step)
        elif A is None:                                                           # reinforce, no visible block
            print("step %d: no visible block, update skipped" % step, flush=True)
        else:
            lp = bernoulli_logp(masks, p)
            loss = -(A * lp.mean(1)).mean() if a.mode == "grpo" else -(A * lp).mean()   # grpo: one scene-level A
            sgd_step(pol, opt, loss, "step %d" % step)

        if step % 50 == 0:
            print("step %5d  train psnr %.3f  %.0fs" % (step, np.mean(rs[-50:]), time.time() - t0), flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(pol, enc, dec, cfg_test, a.n_eval, a.m)
            mm = np.mean(list(ev.values()), 0)
            log["curve"].append(dict(step=step, psnr=mm[0], ssim=mm[1], lpips=mm[2]))
            print("EVAL step %d  PSNR %.3f SSIM %.4f LPIPS %.4f (n=%d)" % (step, *mm, len(ev)), flush=True)
            log["test"] = ev
            # weights first, then the json that records their SHA-256 and step; each written to a temp file and renamed
            # into place.  A crash between the two leaves a json whose recorded hash or step does not match the .pt, which
            # integrity.run_status never counts as complete.
            base = os.path.join(C.HERE, "runs", name); pid = os.getpid()
            torch.save(pol.state_dict(), "%s.pt.%d.tmp" % (base, pid))
            log["ckpt"] = dict(step=step, sha256=I.sha256("%s.pt.%d.tmp" % (base, pid)))
            _replace("%s.pt.%d.tmp" % (base, pid), base + ".pt")
            with open("%s.json.%d.tmp" % (base, pid), "w") as fh:
                json.dump(log, fh, indent=1)
            _replace("%s.json.%d.tmp" % (base, pid), base + ".json")


if __name__ == "__main__":
    main()
