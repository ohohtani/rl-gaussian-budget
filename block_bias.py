# -*- coding: utf-8 -*-
"""How biased is the block-wise reward?  (report 3.2: 'a biased surrogate'; measured here directly.)
On training scenes (never test scenes), take one Bernoulli merge plan sampled from a trained policy, as in training.
For random blocks j that are visible in the target view, flip only block j's action and render again.  Then compare
  true effect   dT_j = change of the TOTAL squared error over the whole target image   (what the scene reward sees)
  block reward  dL_j = change of the 9x9-window error at block j's projection           (what the block reward reads)
both as sums of per-pixel squared error (RGB mean) of the render clamped to [0,1] as the metrics do (the training reward
uses the unclamped render: 0.14% of the channels differ, block advantages correlate at >= 0.99998), so they are
directly comparable.  Reported:
  locality   : share of the flip's |error change| that falls inside the 9x9 window (1 = perfectly local)
  sign agree : fraction of blocks where dL_j and dT_j have the same sign (only |dT_j| above 1e-6 of the image error)
  corr       : Pearson correlation of dL_j and dT_j over blocks, and the slope dT ~ dL
  dPSNR      : one block's effect on the scene PSNR, to compare with the scene reward's noise (reward_snr.py)
  size       : the block's merged Gaussian as seen in the target view, sqrt(trace cov) / distance * focal (pixels);
               locality vs size, and how much of the error change comes from blocks wider than half the window
    python block_bias.py [--n 10] [--k 300]   -> runs/block_bias.json
"""
import argparse, json, os
import numpy as np, torch, torch.nn.functional as F
from scipy import stats
import common as C, merge as M, grpo as Gp
from src.geometry.projection import project


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="training scenes")
    ap.add_argument("--k", type=int, default=300, help="flipped blocks per scene")
    ap.add_argument("--win", type=int, default=9)
    ap.add_argument("--m", type=float, default=0.75)
    ap.add_argument("--policy", default=os.path.join("runs", "lgrpo_m0.75_s0_fix.pt"))
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); Gp.Policy.KAPPA = 2.0
    cfg = C.load_cfg(sampler="bounded", extra=["dataset.view_sampler.warm_up_steps=0",
                                           "dataset.view_sampler.initial_min_distance_between_context_views=45",
                                           "dataset.view_sampler.initial_max_distance_between_context_views=192"])
    enc, dec = C.load_model(cfg)
    pol = Gp.Policy().cuda(); pol.load_state_dict(torch.load(a.policy, map_location="cuda")); pol.eval()
    out = []; h = a.win // 2
    for i, ex in enumerate(C.iterate(cfg, "train")):
        if i >= a.n: break
        b = C.to_batch(ex); tgt = b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(b["context"], 0, deterministic=False)
            _, orig, mer = M.block_features(g, b["context"]["image"])
            l = pol(Gp.block_maps(g, b["context"])); p = torch.sigmoid(l + Gp.shift_for(l, a.m))
            mask = torch.rand(l.numel(), device="cuda") < p                     # one training-style sample
            xy, front = project(mer[0][None], tgt["extrinsics"][0][:, None], tgt["intrinsics"][0][:, None])
            ok = (front & (xy >= 0).all(-1) & (xy <= 1).all(-1))[0]            # first (only) target view
            err = lambda mk: ((C.render(dec, M.assemble(orig, mer, mk), tgt)[0].clamp(0, 1) - gt[0]) ** 2).mean(0).double()  # noqa: B023 (called only within this loop iteration)
            e0 = err(mask); Hh, Ww = e0.shape
            cand = torch.nonzero(ok).squeeze(1); js = cand[torch.randperm(len(cand), device="cuda")[:a.k]]
            cam = tgt["extrinsics"][0][0][:3, 3]; fpx = tgt["intrinsics"][0][0][0, 0].item() * Ww
            size = (mer[1].diagonal(dim1=-2, dim2=-1).sum(-1).sqrt() / (mer[0] - cam).norm(dim=-1) * fpx)   # pixels
            rec = []
            for j in js.tolist():
                mk = mask.clone(); mk[j] = ~mk[j]
                D = err(mk) - e0                                                 # per-pixel change, H x W
                win = F.avg_pool2d(D[None, None], a.win, 1, h)[0, 0] * a.win ** 2  # 9x9 window sums
                grid = (xy[0, j] * 2 - 1).float().view(1, 1, 1, 2)
                dL = F.grid_sample(win[None, None].float(), grid, align_corners=False).item()
                px = int((xy[0, j, 0] * Ww).clamp(0, Ww - 1)); py = int((xy[0, j, 1] * Hh).clamp(0, Hh - 1))
                inside = D[max(py - h, 0):py + h + 1, max(px - h, 0):px + h + 1].abs().sum().item()
                rec.append(dict(block=j, merged=bool(mask[j]), dT=D.sum().item(), dL=dL, abs_total=D.abs().sum().item(),
                                abs_inside=inside, size_px=size[j].item()))
            out.append(dict(scene=b["scene"][0], base_err=e0.sum().item(), flips=rec))
        r = rec; dT = np.array([x["dT"] for x in r]); dL = np.array([x["dL"] for x in r])
        sel = np.abs(dT) > 1e-6 * out[-1]["base_err"]
        print("%d %s  locality %.3f  sign agree %.3f (n=%d)  corr %.3f" % (
            i, b["scene"][0], np.sum([x["abs_inside"] for x in r]) / max(np.sum([x["abs_total"] for x in r]), 1e-30),
            np.mean(np.sign(dT[sel]) == np.sign(dL[sel])), sel.sum(), np.corrcoef(dT, dL)[0, 1]), flush=True)
    # pooled summary ------------------------------------------------------------------------------------------------
    allr = [(x, s["base_err"]) for s in out for x in s["flips"]]
    dT = np.array([x["dT"] for x, _ in allr]); dL = np.array([x["dL"] for x, _ in allr])
    sel = np.array([abs(x["dT"]) > 1e-6 * be for x, be in allr])
    loc = np.array([x["abs_inside"] / max(x["abs_total"], 1e-30) for x, _ in allr if x["abs_total"] > 0])
    per_scene_sign = [np.mean(np.sign([x["dT"] for x in s["flips"] if abs(x["dT"]) > 1e-6 * s["base_err"]]) ==
                              np.sign([x["dL"] for x in s["flips"] if abs(x["dT"]) > 1e-6 * s["base_err"]])) for s in out]
    summ = dict(n_scenes=len(out), n_flips=len(allr), n_signed=int(sel.sum()),
                locality_median=float(np.median(loc)), locality_mean=float(loc.mean()),
                sign_agree=float(np.mean(np.sign(dT[sel]) == np.sign(dL[sel]))),
                sign_agree_per_scene_min=float(np.min(per_scene_sign)), sign_agree_per_scene_max=float(np.max(per_scene_sign)),
                corr=float(np.corrcoef(dT, dL)[0, 1]), slope_dT_on_dL=float(np.polyfit(dL, dT, 1)[0]),
                # one block's effect on the scene PSNR, to set against the scene reward's within-group std (reward_snr.py)
                abs_dpsnr_one_block_median=float(np.median([abs(10 * np.log10((be + x["dT"]) / be)) for x, be in allr])),
                abs_dpsnr_one_block_mean=float(np.mean([abs(10 * np.log10((be + x["dT"]) / be)) for x, be in allr])))
    # why locality fails: wide Gaussians spread a block's effect beyond the window
    lr = np.array([(x["abs_inside"] / x["abs_total"], x["size_px"]) for x, _ in allr if x["abs_total"] > 0])
    summ["spearman_size_vs_locality"] = float(stats.spearmanr(lr[:, 1], lr[:, 0])[0])
    summ["spearman_size_vs_locality_per_scene"] = [float(stats.spearmanr([x["size_px"] for x in s["flips"] if x["abs_total"] > 0],
        [x["abs_inside"] / x["abs_total"] for x in s["flips"] if x["abs_total"] > 0])[0]) for s in out]
    for s in out:                                      # per scene: blocks wider than half the window
        w = np.array([x["abs_total"] for x in s["flips"]]); ins = np.array([x["abs_inside"] for x in s["flips"]])
        big = np.array([x["size_px"] > a.win / 2 for x in s["flips"]])
        s["wide"] = dict(n=int(big.sum()), share_of_change=float(w[big].sum() / w.sum()),
                         locality_wide=float(ins[big].sum() / max(w[big].sum(), 1e-30)), locality_rest=float(ins[~big].sum() / w[~big].sum()),
                         locality_all=float(ins.sum() / w.sum()))
    print(json.dumps(summ, indent=1))
    json.dump(dict(args=vars(a), summary=summ, per_scene=out), open(os.path.join(C.HERE, "runs", "block_bias.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
