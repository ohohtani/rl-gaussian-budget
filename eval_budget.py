# -*- coding: utf-8 -*-
"""Budget transfer: policies trained at m=0.75 are evaluated, WITHOUT retraining, at other budgets m (the policy
ranks blocks; the test-time action merges the top round(m*Nb) blocks).  Rules use the same top-k protocol.
130 RE10K test scenes, 3 target views, 256x256 -- the protocol of eval130.py.  The budgets are m=0.5 and m=0.9;
m=0.75 is read from eval130.json.  Per-scene results are appended to runs/eval_budget.json (resumable; cache
provenance and write order as in eval130.py).
The table requires every registered seed and rule on exactly the 130 scenes of runs/eval_ids.json at every budget,
with the policy files matching both evaluation manifests; --partial reports what exists into summary_budget_partial.txt.
    python eval_budget.py [--ms 0.5,0.9]  -> runs/eval_budget.json, then the table runs/summary_budget.txt
    python eval_budget.py --summary [--partial]  -> only the table, from the json
    python eval_budget.py --out runs/eval_budget_fresh.json && python eval_budget.py --summary --out runs/eval_budget_fresh.json \
        --r130 runs/eval130_fresh.json   -> recomputed from scratch into runs/summary_budget_eval_budget_fresh.txt
"""
import argparse, io, json, os, time
import numpy as np, torch
import common as C, merge as M
import grpo as Gm
from eval130 import R
from integrity import (assert_unchanged, check_cache, commit_cache, eval_ids, exclusive, fail_or_partial, final_step_provenance,
                       load_policy, partial_header, require_complete, run_problems, runs_named, save_json, verify_manifest)
from registry import POL, POL_ALL, REG, require_all

ROWS = [("random", "random"), ("colvar rule", "colvar"), ("depth rule", "depth"), ("REINFORCE", "reinforce"),
        ("REINFORCE + block reward", "reinforce_loc"), ("PPO", "ppo"), ("PPO + block reward", "ppo_loc"),
        ("GRPO (scene reward)", "grpo"), ("GRPO (scene reward = -MSE)", "grpo_mse"), ("block-reward GRPO (ours)", "lgrpo"),
        ("block-reward GRPO, MSE+LPIPS reward", "lgrpo_lp"), ("PPO + block reward, MSE+LPIPS", "ppo_loclp")]
BUDGETS = ["0.50", "0.90"]                       # evaluated here; "0.75" is eval130.json
RULES = ["random", "colvar", "depth"]


def run(a):
    require_all(a.allow_missing)
    with exclusive(a.out):
        evaluate_all(a)
    summary(a)                                    # the table: runs/summary_budget.txt (also: python eval_budget.py --summary)


def evaluate_all(a):
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    Gm.Policy.KAPPA = 2.0
    pols, hashes = {}, {}
    for names in POL.values():
        for n in names:
            sd, hashes[n] = load_policy(os.path.join(R, n + ".pt"))    # hash of exactly the bytes that are evaluated
            p = Gm.Policy(c=24).cuda(); p.load_state_dict(sd); p.eval()
            pols[n] = p
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    man_path = os.path.splitext(a.out)[0] + "_manifest.json"          # see eval130.py: cached results follow the policy hash
    man = check_cache(res, man_path, list(pols), cells=lambda res: [c for sc in res.values() for c in sc.values()],
                      hashes=hashes)
    commit_cache(res, a.out, man, man_path)
    ms = [float(x) for x in a.ms]
    gen = torch.Generator(device="cuda").manual_seed(0); t0 = time.time()
    for k, ex in enumerate(C.iterate(cfg)):
        if k >= a.n: break
        rand_cost = torch.rand(2 * 128 * 128, device="cuda", generator=gen)
        sc = ex["scene"]
        need = [m for m in ms if not all(n in res.get(sc, {}).get("%.2f" % m, {}) for n in list(pols) + ["random", "colvar", "depth"])]
        if not need: continue
        b = C.to_batch(ex); ctx, tgt = b["context"], b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
            f, orig, mer = M.block_features(g, ctx["image"]); v = ctx["image"].shape[1]
            mu = g.means[0].reshape(v, 256, 256, 3); cam = ctx["extrinsics"][0][:, :3, 3]
            d = (mu - cam[:, None, None]).norm(dim=-1).reshape(v, 128, 2, 128, 2).mean((2, 4)).reshape(-1).clamp_min(1e-6).log()
            bm = Gm.block_maps(g, ctx)
            score = {"random": -rand_cost, "colvar": -f[:, 0], "depth": -d}          # high score = merged first
            for n, p in pols.items():
                score[n] = p(bm)
            for m in need:
                cell = res.setdefault(sc, {}).setdefault("%.2f" % m, {})
                for n, s in score.items():
                    if n in cell: continue
                    mk = Gm.topk_mask(s, m)
                    cell[n] = [float(x) for x in C.metrics(C.render(dec, M.assemble(orig, mer, mk), tgt), gt)]
        save_json(res, a.out)
        print("%3d %s m=%s | %.0fs" % (k, sc, need, time.time() - t0), flush=True)
    assert_unchanged(man, list(pols))
    print("DONE", len(res))


def summary(a):
    from scipy import stats
    res = json.load(open(a.out)); r130 = json.load(open(a.r130))
    names = [n for v in POL_ALL.values() for n in v]; scenes = eval_ids()["re10k130"]
    problems = run_problems(names, REG) + verify_manifest(os.path.splitext(a.out)[0] + "_manifest.json", names) + \
        verify_manifest(os.path.splitext(a.r130)[0] + "_manifest.json", names) + \
        final_step_provenance(names, r130, eval_ids()["old40"], exact=os.path.abspath(a.r130) == os.path.abspath(
            os.path.join(R, "eval130.json")))   # the evaluated .pt is each run's final-step policy
    srcs = {"0.75": r130}
    for m in BUDGETS:
        srcs[m] = {s: res[s][m] for s in res if m in res[s]}
    for m in ["0.50", "0.75", "0.90"]:
        problems += require_complete(srcs[m], scenes, names + RULES, "m=" + m)
    fail_or_partial(problems, a.partial)
    left_out = runs_named(problems, names)   # --partial: runs with any problem are not used (empty when strict)
    buf = io.StringIO()
    def out(*x): print(*x); print(*x, file=buf)
    if a.partial:
        out(partial_header(problems, left_out))
    for m in ["0.50", "0.75", "0.90"]:
        src = srcs[m]
        sc = [s for s in scenes if s in src]
        if not sc: continue
        out("\n== m=%s (gaussians %.2f%%), n=%d scenes ==" % (m, 100 * (1 - 0.75 * float(m)), len(sc)))
        out("%-28s %-16s %-8s %-8s" % ("method", "PSNR", "SSIM", "LPIPS"))
        pol = {k: [n for n in v if n not in left_out and all(n in src[s] for s in sc)] for k, v in POL_ALL.items()}   # = POL_ALL when strict
        pol = {k: v for k, v in pol.items() if v}
        ref = np.array([np.mean([src[s][n] for n in pol["lgrpo"]], 0) for s in sc]) if "lgrpo" in pol else None
        for nm, key in ROWS:
            ks = pol.get(key, [key])
            if key in POL_ALL and key not in pol or not all(k in src[s] for s in sc for k in ks): continue
            per = np.array([np.mean([src[s][k] for k in ks], 0) for s in sc]); mean = per.mean(0)
            ci = ""
            if key in pol:
                seeds = np.array([np.mean([src[s][k][0] for s in sc]) for k in ks]); n = len(seeds)
                ci = " +-%.3f" % (stats.t.ppf(0.975, n - 1) * seeds.std(ddof=1) / np.sqrt(n)) if n > 1 else " +-n/a"
            if ref is None or key == "lgrpo":
                tail = ""
            else:
                d = per[:, 0] - ref[:, 0]
                tail = "  PSNR vs ours %+.3f (ours better %d/%d)" % (d.mean(), (d < 0).sum(), len(sc))
            out("%-28s %-16s %-8.4f %-8.4f%s" % (nm, "%.3f" % mean[0] + ci, mean[1], mean[2], tail))
    official = os.path.abspath(a.out) == os.path.abspath(os.path.join(R, "eval_budget.json")) and \
        os.path.abspath(a.r130) == os.path.abspath(os.path.join(R, "eval130.json"))
    fn = "summary_budget" + ("" if official else "_" + os.path.splitext(os.path.basename(a.out))[0]) + \
        ("_partial" if a.partial else "") + ".txt"            # other inputs never overwrite the official table
    open(os.path.join(R, fn), "w", encoding="utf-8").write(buf.getvalue())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ms", default="0.5,0.9", help="subset of 0.5,0.9")
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--partial", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(R, "eval_budget.json"))
    ap.add_argument("--r130", default=os.path.join(R, "eval130.json"), help="m=0.75 results for the table (eval130.py --out)")
    ap.add_argument("--allow_missing", action="store_true", help="evaluate even if some registered runs are not complete")
    a = ap.parse_args()
    a.ms = sorted({"%.2f" % float(x) for x in a.ms.split(",")})
    if not set(a.ms) <= set(BUDGETS):
        ap.error("--ms must be a subset of 0.5,0.9 (m=0.75 is eval130.py; other budgets are not part of the tables)")
    summary(a) if a.summary else run(a)
