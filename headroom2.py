# -*- coding: utf-8 -*-
"""Headroom before any learning (report section 1): how much does the CHOICE of blocks matter at a fixed budget?
Each rule ranks the blocks; exactly round(m*Nb) lowest-cost blocks are merged.
  random   : uniform random order
  colvar   : lowest colour spread in the context image first                       (GT-free rule)
  opt_ctx  : per-scene optimisation of a soft mask on the CONTEXT views, 150 renders  (GT-free, slow)
  opt_tgt  : the same optimisation on the TARGET views                              (uses test GT: oracle, reference only)
  all@1.00 : every block merged (25% of the Gaussians)
    python headroom2.py --n 40          -> runs/headroom2.json + table
"""
import argparse, json, os, time
import numpy as np, torch
import common as C
import merge as M


def merge_cost_opt(dec, orig, mer, views, gt, m, steps=150, lam=3.0):
    """Per-scene optimisation of a soft merge mask a = sigmoid(z): the opacity of a block's 4 originals is scaled by
    (1-a) and that of its merged Gaussian by a; loss = 100*MSE(render, gt) + lam*|mean(a) - m|; Adam lr 0.1.
    Returns -z (low = merge first); the caller then merges exactly the round(m*Nb) lowest."""
    mu, cov, sh, op = orig; mu_m, cov_m, sh_m, op_m = mer
    Nb = mu.shape[0]
    z = torch.zeros(Nb, device=mu.device, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.1)
    base = [torch.cat([mu.reshape(-1, 3), mu_m])[None].detach(), torch.cat([cov.reshape(-1, 3, 3), cov_m])[None].detach(),
            torch.cat([sh.reshape(-1, *sh.shape[2:]), sh_m])[None].detach()]
    for _ in range(steps):
        a = torch.sigmoid(z)
        g = C.Gaussians(*base, torch.cat([(op.detach() * (1 - a[:, None])).reshape(-1), op_m.detach() * a])[None])
        loss = ((C.render(dec, g, views) - gt) ** 2).mean() * 100 + lam * (a.mean() - m).abs()
        opt.zero_grad(); loss.backward(); opt.step()
    return -z.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--ms", default="0.5,0.75,0.9,1.0")
    ap.add_argument("--out", default=os.path.join(C.HERE, "runs", "headroom2.json"))
    a = ap.parse_args()
    ms = [float(x) for x in a.ms.split(",")]
    if not ms or any(not 0 < m <= 1 for m in ms) or len({"%.2f" % m for m in ms}) != len(ms):
        ap.error("--ms: distinct budgets in (0, 1], e.g. 0.5,0.75,0.9,1.0")
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    gen = torch.Generator(device="cuda").manual_seed(0)
    res = {}; t0 = time.time()
    for k, ex in enumerate(C.iterate(cfg)):
        if k >= a.n:
            break
        b = C.to_batch(ex); tgt, ctx = b["target"], b["context"]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
        f, orig, mer = M.block_features(g, ctx["image"])
        Nb = f.shape[0]
        r = {}
        with torch.no_grad():
            r["full"] = C.metrics(C.render(dec, g, tgt), tgt["image"][0])
        cost = {"random": torch.rand(Nb, device="cuda", generator=gen), "colvar": f[:, 0]}
        for m in ms:
            nm = int(round(m * Nb))
            if m < 1.0:
                cost["opt_ctx"] = merge_cost_opt(dec, orig, mer, ctx, ctx["image"][0], m)
                cost["opt_tgt"] = merge_cost_opt(dec, orig, mer, tgt, tgt["image"][0], m)
            for name, c in cost.items():
                if m == 1.0 and name != "random":
                    continue                     # at m=1 every block is merged: one row is enough
                mask = torch.zeros(Nb, dtype=torch.bool, device="cuda"); mask[c.argsort()[:nm]] = True
                with torch.no_grad():
                    r["%s@%.2f" % (name if m < 1 else "all", m)] = C.metrics(C.render(dec, M.assemble(orig, mer, mask), tgt), tgt["image"][0])
        res[b["scene"][0]] = r
        print("%3d full %.2f | " % (k, r["full"][0]) + " ".join("%s %.2f" % (kk, v[0]) for kk, v in r.items()
                                                                  if kk.endswith("@0.75") or kk == "all@1.00") +
              " | %.0fs" % (time.time() - t0), flush=True)   # only the budgets requested with --ms
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    keys = list(next(iter(res.values())).keys())
    print("\n%-16s %7s %7s %7s  (n=%d)" % ("rule", "PSNR", "SSIM", "LPIPS", len(res)))
    for kn in keys:
        print("%-16s %7.3f %7.4f %7.4f" % (kn, *np.mean([res[s][kn] for s in res], 0)))


if __name__ == "__main__":
    main()
