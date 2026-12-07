# -*- coding: utf-8 -*-
"""Post-hoc check of what the policies learned (analyze_masks.py: they keep FAR blocks).  Does a hand rule built from
that observation reach the RL policy?  No training; the 130 test scenes of eval130.py, m=0.75, exact top-k.
  depth rule    : merge the nearest 75% of blocks (distance from the block's own context camera)
  colvar+depth  : merge by z(colour spread) + z(log distance), ascending (equal weights, not tuned)
Compared per scene with block-reward GRPO (mean over its seeds, from runs/eval130.json).
    python rule_check.py  -> runs/rule_check130.json + table
"""
import json, os
import numpy as np, torch
import common as C, merge as M
from registry import POL

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")


def main():
    out_f = os.path.join(R, "rule_check130.json")
    res = json.load(open(out_f)) if os.path.exists(out_f) else {}
    r130 = json.load(open(os.path.join(R, "eval130.json")))
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    for i, ex in enumerate(C.iterate(cfg)):
        sc = ex["scene"]
        if sc not in r130 or sc in res: continue
        b = C.to_batch(ex); ctx, tgt = b["context"], b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
            f, orig, mer = M.block_features(g, ctx["image"])
            Nb = f.shape[0]; nm = int(round(0.75 * Nb)); v = ctx["image"].shape[1]
            mu = g.means[0].reshape(v, 256, 256, 3); cam = ctx["extrinsics"][0][:, :3, 3]
            d = (mu - cam[:, None, None]).norm(dim=-1).reshape(v, 128, 2, 128, 2).mean((2, 4)).reshape(-1).clamp_min(1e-6).log()
            z = lambda t: (t - t.mean()) / (t.std() + 1e-6)
            out = {}
            for n, c in {"depth rule (merge nearest)": d, "colvar+depth": z(f[:, 0]) + z(d)}.items():
                mk = torch.zeros(Nb, dtype=torch.bool, device="cuda"); mk[c.argsort()[:nm]] = True
                out[n] = C.metrics(C.render(dec, M.assemble(orig, mer, mk), tgt), gt)
        res[sc] = out
        json.dump(res, open(out_f, "w"), indent=1)
        print(i, sc, flush=True)
    from scipy import stats
    sc = sorted(res)
    L = np.array([np.mean([r130[s][n] for n in POL["lgrpo"]], 0) for s in sc])
    print("\n%d test scenes, m=0.75   PSNR / SSIM / LPIPS" % len(sc))
    print("  %-28s %.3f / %.4f / %.4f" % ("colvar (reference)", *np.mean([r130[s]["colvar"] for s in sc], 0)))
    print("  %-28s %.3f / %.4f / %.4f" % ("block-reward GRPO (%d seeds)" % len(POL["lgrpo"]), *L.mean(0)))
    for n in res[sc[0]]:
        a = np.array([res[s][n] for s in sc])
        print("  %-28s %.3f / %.4f / %.4f" % (n, *a.mean(0)))
        for i, m in enumerate(["PSNR", "SSIM", "LPIPS"]):
            dd = a[:, i] - L[:, i]; w = (dd > 0).sum() if m != "LPIPS" else (dd < 0).sum()
            print("      rule - RL %s %+.4f p=%.1e  rule better %d/%d" % (m, dd.mean(), stats.ttest_rel(a[:, i], L[:, i]).pvalue, w, len(sc)))


if __name__ == "__main__":
    main()
