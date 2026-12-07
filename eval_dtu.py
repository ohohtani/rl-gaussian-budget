# -*- coding: utf-8 -*-
"""Cross-dataset test: the policies trained on RE10K, applied to DTU with no retraining.
Same frozen MVSplat (re10k.ckpt) and the same protocol as eval130.py (m=0.75, exact top-k merge, 256x256), on the
official MVSplat DTU evaluation index (2 context views, 1 target view, 4 examples per scan) as built by
convert_dtu_local.py: 15 scans (scan1 was not on the machine used for the report; --skip 1 there) = 60 examples.  DTU is object-centric with a
black/white background and a much wider baseline than RE10K, so this tests whether the learned merge rule transfers.
Per-example results are appended to runs/eval_dtu.json (resumable).
    python convert_dtu_local.py --rect <Rectified> --calib <Calibration/cal18> --skip 1
    python eval_dtu.py [--n 1000] [--out runs/eval_dtu.json] [--allow_missing]  ->  python summarize_dtu.py [--res ...]
"""
import argparse, json, os, time
import numpy as np, torch
import common as C, merge as M
import grpo as Gm
from eval130 import Nb_ALL
from integrity import assert_unchanged, check_cache, commit_cache, exclusive, load_policy, save_json
from registry import POL, require_all
from hydra import compose, initialize_config_dir
from src.config import load_typed_root_config
from src.global_cfg import set_cfg

R = os.path.join(C.HERE, "runs")


def load_cfg_dtu():
    idx = os.path.join(C.MVS, "assets", "evaluation_index_dtu_nctx2.json").replace("\\", "/")
    root = os.path.join(C.HERE, "data", "dtu").replace("\\", "/")
    ov = ["+experiment=dtu", "mode=test", "dataset/view_sampler=evaluation", "dataset.view_sampler.index_path=" + idx,
          "dataset.roots=[" + root + "]", "test.compute_scores=true", "wandb.mode=disabled"]
    with initialize_config_dir(config_dir=os.path.join(C.MVS, "config"), version_base=None):
        cd = compose("main", overrides=ov)
    set_cfg(cd)
    return load_typed_root_config(cd)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(R, "eval_dtu.json"))
    ap.add_argument("--allow_missing", action="store_true", help="evaluate even if some registered runs are not complete")
    a = ap.parse_args(); require_all(a.allow_missing)
    with exclusive(a.out):
        evaluate_all(a)


def evaluate_all(a):
    m = 0.75
    cfg = load_cfg_dtu(); enc, dec = C.load_model(cfg)
    Gm.Policy.KAPPA = 2.0
    pols, hashes = {}, {}
    for names in POL.values():
        for n in names:
            sd, hashes[n] = load_policy(os.path.join(R, n + ".pt"))    # hash of exactly the bytes that are evaluated
            p = Gm.Policy(c=24).cuda(); p.load_state_dict(sd); p.eval()
            pols[n] = p
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    man_path = os.path.splitext(a.out)[0] + "_manifest.json"          # see eval130.py: cached results follow the policy hash
    man = check_cache(res, man_path, list(pols), hashes=hashes); commit_cache(res, a.out, man, man_path)
    gen = torch.Generator(device="cuda").manual_seed(0); t0 = time.time()
    for k, ex in enumerate(C.iterate(cfg)):
        if k >= a.n: break
        sc = ex["scene"]
        rand_cost = torch.rand(Nb_ALL, device="cuda", generator=gen)
        if sc in res and all(n in res[sc] for n in pols):
            continue
        b = C.to_batch(ex); ctx, tgt = b["context"], b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
        f, orig, mer = M.block_features(g, ctx["image"]); Nb = f.shape[0]; nm = int(round(m * Nb)); v = ctx["image"].shape[1]

        def ev(mask):
            with torch.no_grad():
                return C.metrics(C.render(dec, M.assemble(orig, mer, mask), tgt), gt)  # noqa: B023 (called only within this loop iteration)

        if sc in res:                         # rules done earlier: evaluate only the policies that are missing
            with torch.no_grad():
                bm = Gm.block_maps(g, ctx)
                for n, p in pols.items():
                    if n in res[sc]: continue
                    mk = Gm.topk_mask(p(bm), m)
                    res[sc][n] = [float(x) for x in ev(mk)]
            save_json(res, a.out)
            print("%3d %s policies added | %.0fs" % (k, sc, time.time() - t0), flush=True)
            continue
        r = {}

        def by_cost(c):
            mk = torch.zeros(Nb, dtype=torch.bool, device="cuda"); mk[c.argsort()[:nm]] = True; return mk  # noqa: B023 (called only within this loop iteration)
        with torch.no_grad():
            r["full"] = C.metrics(C.render(dec, g, tgt), gt)
            mu = g.means[0].reshape(v, 256, 256, 3); cam = ctx["extrinsics"][0][:, :3, 3]
            d = (mu - cam[:, None, None]).norm(dim=-1).reshape(v, 128, 2, 128, 2).mean((2, 4)).reshape(-1).clamp_min(1e-6).log()
        r["random"] = ev(by_cost(rand_cost))
        r["colvar"] = ev(by_cost(f[:, 0]))
        r["depth"] = ev(by_cost(d))
        r["opt_ctx"] = ev(by_cost(__import__("headroom2").merge_cost_opt(dec, orig, mer, ctx, ctx["image"][0], m)))
        with torch.no_grad():
            bm = Gm.block_maps(g, ctx)
            for n, p in pols.items():
                r[n] = ev(Gm.topk_mask(p(bm), m))
        res[sc] = {kk: [float(x) for x in vv] for kk, vv in r.items()}
        save_json(res, a.out)
        print("%3d %s full %.2f colvar %.2f lgrpo %.2f opt %.2f | %.0fs" % (
            k, sc, r["full"][0], r["colvar"][0], np.mean([r[n][0] for n in POL["lgrpo"]]) if "lgrpo" in POL else float("nan"),
            r["opt_ctx"][0], time.time() - t0), flush=True)
    assert_unchanged(man, list(pols))
    print("DONE", len(res))


if __name__ == "__main__":
    main()
