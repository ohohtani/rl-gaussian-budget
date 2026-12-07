# -*- coding: utf-8 -*-
"""Re-evaluate the FINAL saved policies (no retraining) and the rules on every evaluable RE10K test scene we have
on disk (10 test chunks -> 130 scenes of the official MVSplat evaluation index).  Same protocol as grpo.evaluate /
headroom2 / rule_check: m=0.75, exact top-k merge, 256x256, 3 target views per scene.
Per-scene results are appended to runs/eval130.json after every scene (resumable).
Cache provenance: runs/eval130_manifest.json records the SHA-256 of every policy file whose results are in the cache.
A policy whose .pt no longer matches (retrained under the same name) has its cached results dropped and re-evaluated;
the json is written before the manifest (integrity.commit_cache).  One evaluation per output file at a time (lock).
--n only limits how many scenes this call evaluates; scenes already in the json stay there (the tables use all of them).
A scene whose results are all cached is skipped: the default run re-checks hashes but computes nothing new.
A scene already in the json is taken to hold every rule row (rules are computed only for new scenes); a missing
rule row is not filled in here -- the table's completeness check reports it -- so evaluate into a fresh --out.  To
recompute everything, write a fresh file and build the table from it (the official table is not touched):
    python eval130.py --out runs/eval130_fresh.json && python summarize130.py --res runs/eval130_fresh.json
Stops if a registered run is not complete (registry.require_all) unless --allow_missing.
    python eval130.py [--n 1000] [--out runs/eval130.json] [--allow_missing]
"""
import argparse, json, os, time
import numpy as np, torch
import common as C, merge as M
import grpo as Gm
from integrity import assert_unchanged, check_cache, commit_cache, exclusive, load_policy, save_json
from registry import POL, require_all   # the seeds of every method and their completeness check (registry.py)

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")
Nb_ALL = 2 * 128 * 128                         # 2 context views x 128 x 128 blocks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(R, "eval130.json"))
    ap.add_argument("--allow_missing", action="store_true", help="evaluate even if some registered runs are not complete")
    a = ap.parse_args(); require_all(a.allow_missing)
    with exclusive(a.out):
        evaluate_all(a)


def evaluate_all(a):
    m = 0.75
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    Gm.Policy.KAPPA = 2.0
    pols, hashes = {}, {}
    for names in POL.values():
        for n in names:
            sd, hashes[n] = load_policy(os.path.join(R, n + ".pt"))    # hash of exactly the bytes that are evaluated
            p = Gm.Policy(c=24).cuda(); p.load_state_dict(sd); p.eval()
            pols[n] = p
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    man_path = os.path.splitext(a.out)[0] + "_manifest.json"
    man = check_cache(res, man_path, list(pols), hashes=hashes); commit_cache(res, a.out, man, man_path)
    gen = torch.Generator(device="cuda").manual_seed(0); t0 = time.time()
    for k, ex in enumerate(C.iterate(cfg)):
        if k >= a.n: break
        sc = ex["scene"]
        rand_cost = torch.rand(Nb_ALL, device="cuda", generator=gen)   # drawn for every scene: same random rule on a re-run
        if sc in res and all(n in res[sc] for n in pols):
            continue
        b = C.to_batch(ex); ctx, tgt = b["context"], b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
        f, orig, mer = M.block_features(g, ctx["image"]); Nb = f.shape[0]; nm = int(round(m * Nb)); v = ctx["image"].shape[1]
        if sc in res:                         # rules done earlier: evaluate only the policies that are missing
            with torch.no_grad():
                bm = Gm.block_maps(g, ctx)
                for n, p in pols.items():
                    if n in res[sc]: continue
                    mk = Gm.topk_mask(p(bm), m)
                    with torch.no_grad():
                        res[sc][n] = [float(x) for x in C.metrics(C.render(dec, M.assemble(orig, mer, mk), tgt), gt)]
            save_json(res, a.out)
            print("%3d %s policies added | %.0fs" % (k, sc, time.time() - t0), flush=True)
            continue
        r = {}

        def ev(mask):
            with torch.no_grad():
                return C.metrics(C.render(dec, M.assemble(orig, mer, mask), tgt), gt)  # noqa: B023 (called only within this loop iteration)

        def by_cost(c):                       # low cost = merged first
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
        lg = np.mean([r[n][0] for n in POL["lgrpo"]]) if "lgrpo" in POL else float("nan")
        print("%3d %s full %.2f colvar %.2f lgrpo %.2f opt %.2f | %d done %.0fs" % (
            k, sc, r["full"][0], r["colvar"][0], lg, r["opt_ctx"][0], len(res), time.time() - t0), flush=True)
    assert_unchanged(man, list(pols))
    print("DONE", len(res))


if __name__ == "__main__":
    main()
