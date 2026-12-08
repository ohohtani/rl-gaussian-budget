# -*- coding: utf-8 -*-
"""Quick demo (about 1 minute): apply one trained merge policy to the first N RE10K test scenes and compare it with
no merging and with the colvar rule, at the same budget (75% of 2x2 blocks merged -> 43.75% of the Gaussians).

    python demo.py                                  # block-reward GRPO, seed 0, first 5 test scenes
    python demo.py --policy runs/ppo_m0.75_s0_loc.pt --n 10

Prints PSNR / SSIM / LPIPS per scene and on average, saves demo_out/scene<k>.png
(GT | no merging | colvar rule | policy, first target view), and checks that the numbers equal the ones stored in
runs/eval130.json (the table's source) -- on the same GPU/torch build they match bit for bit; elsewhere they should
agree to ~0.01 dB.
Needs: setup (README "설치"), `python download_data.py --test_only`, and the policy zip unpacked into this folder.
"""
import argparse, json, os
import numpy as np, torch
import common as C, merge as M
import grpo as Gm
from integrity import load_policy

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(HERE, "runs", "lgrpo_m0.75_s0_fix.pt"))
    ap.add_argument("--n", type=int, default=5, help="number of test scenes (official evaluation order)")
    ap.add_argument("--m", type=float, default=0.75, help="fraction of 2x2 blocks merged (trained with 0.75)")
    ap.add_argument("--out", default=os.path.join(HERE, "demo_out"))
    a = ap.parse_args()
    if not os.path.exists(a.policy):
        raise SystemExit("policy not found: %s\n-> download rl_ffgs_policies.zip (README, '학습된 정책 내려받기') and "
                         "unzip it into %s" % (a.policy, HERE))
    os.makedirs(a.out, exist_ok=True)

    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    Gm.Policy.KAPPA = 2.0                                     # same logit standardisation as in training
    sd, _ = load_policy(a.policy)
    pol = Gm.Policy(c=24).cuda(); pol.load_state_dict(sd); pol.eval()
    name = os.path.splitext(os.path.basename(a.policy))[0]
    cache_path = os.path.join(HERE, "runs", "eval130.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    rows, diffs = [], []
    print("%-18s | %-22s | %-22s | %-22s" % ("scene", "no merging", "colvar rule", "policy"))
    for k, ex in enumerate(C.iterate(cfg)):
        if k >= a.n: break
        b = C.to_batch(ex); ctx, tgt = b["context"], b["target"]; gt = tgt["image"][0]; sc = b["scene"][0]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
            f, orig, mer = M.block_features(g, ctx["image"])
            nm = int(round(a.m * f.shape[0]))
            col = torch.zeros(f.shape[0], dtype=torch.bool, device="cuda"); col[f[:, 0].argsort()[:nm]] = True
            pmask = Gm.topk_mask(pol(Gm.block_maps(g, ctx)), a.m)
            imgs = {"full": C.render(dec, g, tgt),
                    "colvar": C.render(dec, M.assemble(orig, mer, col), tgt),
                    "policy": C.render(dec, M.assemble(orig, mer, pmask), tgt)}
            met = {kk: C.metrics(v, gt) for kk, v in imgs.items()}
        rows.append([met["full"], met["colvar"], met["policy"]])
        fmt = lambda t: "%.2f / %.3f / %.3f" % t
        print("%-18s | %-22s | %-22s | %-22s" % (sc, fmt(met["full"]), fmt(met["colvar"]), fmt(met["policy"])), flush=True)
        if a.m == 0.75 and sc in cache and name in cache[sc]:          # policy, no-merging and colvar rows of the table
            diffs.append(max(abs(x - y) for mine, key in ((met["policy"], name), (met["full"], "full"), (met["colvar"], "colvar"))
                             for x, y in zip(mine, cache[sc][key])))
        save_png(os.path.join(a.out, "scene%d.png" % k), gt[0], imgs, met)

    r = np.array(rows)                                         # scenes x {full, colvar, policy} x {PSNR, SSIM, LPIPS}
    n_gauss = lambda frac: int(round(2 * 256 * 256 * (1 - 0.75 * frac)))
    print("\nmean over %d scenes (PSNR dB / SSIM / LPIPS, lower LPIPS is better)" % len(rows))
    for i, (lab, ng) in enumerate([("no merging", n_gauss(0)), ("colvar rule", n_gauss(a.m)), ("policy", n_gauss(a.m))]):
        print("  %-12s %7d Gaussians  %.3f / %.4f / %.4f" % (lab, ng, *r[:, i].mean(0)))
    print("  policy - colvar: PSNR %+.3f dB, better in %d/%d scenes" % (
        (r[:, 2, 0] - r[:, 1, 0]).mean(), int((r[:, 2, 0] > r[:, 1, 0]).sum()), len(rows)))
    if diffs:
        print("check vs runs/eval130.json (%d scenes): max |difference| = %.2g %s" % (
            len(diffs), max(diffs), "(identical)" if max(diffs) == 0 else "(<0.01 expected on another GPU)"))
    else:
        print("check vs runs/eval130.json: skipped (this policy/budget is not in the cache)")
    print("images: %s" % a.out)


def save_png(path, gt, imgs, met):
    """GT | no merging | colvar | policy (first target view) with PSNR/SSIM/LPIPS under each panel"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("GT", gt, None), ("no merging (131,072)", imgs["full"][0], met["full"]),
              ("colvar rule (57,344)", imgs["colvar"][0], met["colvar"]), ("policy (57,344)", imgs["policy"][0], met["policy"])]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.8))
    for x, (t, im, m) in zip(ax, panels):
        x.imshow(im.clamp(0, 1).permute(1, 2, 0).cpu().numpy()); x.set_title(t, fontsize=10); x.axis("off")
        if m is not None:
            x.text(0.5, -0.06, "%.2f dB / %.3f / %.3f (3-view mean)" % m, transform=x.transAxes, ha="center", va="top", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
