# -*- coding: utf-8 -*-
"""Table from runs/eval130.json: every method on all evaluated scenes, and split into the 40 scenes used during
development (the old test set) vs the remaining new scenes.  Policies: mean over seeds (+-95% CI over seed means).
Paired per-scene comparison of every method against block-reward GRPO (seed-averaged per scene), then the direct
comparisons the report makes (A vs B, A - B), with a paired 95% CI, Holm-adjusted p for the three main hypotheses and
a seed-level (Welch) test that treats each training run as one sample.  The scene-level tests compare the fixed,
trained policies on the test scenes; the seed-level test asks whether independent training runs differ.  A p above
0.05 means no difference was detected, not that the methods are equal.
Strict by default: every seed in registry.POL_ALL must be a complete run (registered settings, jobs_all.txt) whose .pt
matches runs/eval130_manifest.json and, for runs saved before checkpoint hashes, reproduces the run's final
in-training evaluation on the 40 scenes it used (integrity.final_step_provenance: bit for bit for the official cache,
within integrity.PROV_TOL for another --res),
and every seed and rule must have three finite metrics on exactly the 130 scenes of runs/eval_ids.json (old/new split
from the same file).  --partial reports what exists (actual seed counts; a CI needs >= 2 seeds) into
runs/summary130_partial.txt and never overwrites the strict table.
    python summarize130.py [--partial]   -> runs/summary130.txt
    python summarize130.py --res runs/eval130_fresh.json   -> runs/summary130_eval130_fresh.txt (a re-evaluation from
        scratch, eval130.py --out runs/eval130_fresh.json; manifest = <res>_manifest.json; official table untouched)
"""
import argparse, io, json, os
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")
from integrity import (eval_ids, fail_or_partial, final_step_provenance, partial_header, require_complete, run_problems,
                       runs_named, verify_manifest)
from registry import POL, POL_ALL, REG
ap = argparse.ArgumentParser(); ap.add_argument("--partial", action="store_true")
ap.add_argument("--res", default=os.path.join(R, "eval130.json"), help="results of eval130.py (--out)")
A = ap.parse_args(); PARTIAL = A.partial
OFFICIAL = os.path.abspath(A.res) == os.path.abspath(os.path.join(R, "eval130.json"))
res = json.load(open(A.res))
IDS = eval_ids(); NAMES = [n for v in POL_ALL.values() for n in v]
RULE_KEYS = ["full", "random", "colvar", "depth", "opt_ctx"]
problems = run_problems(NAMES, REG)          # complete, with the settings registered in jobs_all.txt
problems += verify_manifest(os.path.splitext(A.res)[0] + "_manifest.json", NAMES)
problems += final_step_provenance(NAMES, res, IDS["old40"], exact=OFFICIAL)   # each evaluated .pt is its run's final step
problems += require_complete(res, IDS["re10k130"], NAMES + RULE_KEYS, os.path.basename(A.res))
fail_or_partial(problems, PARTIAL)
LEFT_OUT = runs_named(problems, NAMES)        # --partial: runs with any problem are not used (empty when strict)
POL = {k: [n for n in v if n not in LEFT_OUT] for k, v in POL.items()}
# a policy group is reported only if every seed it has was evaluated on every scene (all of POL_ALL when strict)
POL = {k: v for k, v in POL.items() if v and all(n in res[s] for s in res for n in v)}
old40 = set(IDS["old40"])
ROWS0 = [("original (no merge)", "full"), ("random", "random"), ("colvar rule", "colvar"), ("depth rule", "depth"),
        ("REINFORCE", "reinforce"), ("REINFORCE + block reward", "reinforce_loc"), ("PPO", "ppo"),
        ("PPO + block reward", "ppo_loc"), ("GRPO (scene reward)", "grpo"), ("GRPO (scene reward = -MSE)", "grpo_mse"),
        ("block-reward GRPO (ours)", "lgrpo"),
        ("block-reward GRPO, MSE+LPIPS reward", "lgrpo_lp"), ("PPO + block reward, MSE+LPIPS", "ppo_loclp"),
        ("per-scene opt (150 renders)", "opt_ctx")]
ROWS = [(nm, k) for nm, k in ROWS0 if k in POL or k in ("full", "random", "colvar", "depth", "opt_ctx")]
buf = io.StringIO()
def out(*x): print(*x); print(*x, file=buf)
if PARTIAL:
    out(partial_header(problems, LEFT_OUT))


def per_scene(key, sc):                       # (n_scene, 3) seed-averaged
    ks = POL.get(key, [key])
    return np.array([np.mean([res[s][k] for k in ks], 0) for s in sc])


def table(sc, title):
    out("\n== %s (n=%d scenes, m=0.75) ==" % (title, len(sc)))
    out("%-30s %-16s %-8s %-8s" % ("method", "PSNR", "SSIM", "LPIPS"))
    ref = per_scene("lgrpo", sc) if "lgrpo" in POL else None
    for nm, key in ROWS:
        a = per_scene(key, sc).mean(0)
        ci = ""
        if key in POL:
            seeds = np.array([np.mean([res[s][k][0] for s in sc]) for k in POL[key]])
            n = len(seeds)                      # 95% CI of the mean over seeds (t with n-1 dof)
            ci = " +-%.3f" % (stats.t.ppf(0.975, n - 1) * seeds.std(ddof=1) / np.sqrt(n)) if n > 1 else " +-n/a"
        out("%-30s %-16s %-8.4f %-8.4f %s" % (nm, "%.3f" % a[0] + ci, a[1], a[2], ("(%d seeds)" % len(POL[key])) if key in POL else ""))
    if ref is None:
        out("paired vs block-reward GRPO: not available (no block-reward GRPO seed in this partial table)"); return
    out("paired vs block-reward GRPO: diff (method - ours), p, #scenes where OURS is better")
    for nm, key in ROWS:
        if key in ("lgrpo", "full"): continue
        b = per_scene(key, sc); cells = []
        for i, m in enumerate(["PSNR", "SSIM", "LPIPS"]):
            d = b[:, i] - ref[:, i]; ours = (d < 0).sum() if m != "LPIPS" else (d > 0).sum()
            cells.append("%s %+.3f p=%.1e ours %d/%d" % (m, d.mean(), stats.ttest_rel(b[:, i], ref[:, i]).pvalue, ours, len(sc)))
        out("  %-28s %s" % (nm, " | ".join(cells)))


PAIRS = [("reinforce_loc", "reinforce"), ("ppo_loc", "ppo"), ("lgrpo", "grpo"),          # block vs scene reward (main)
         ("lgrpo_lp", "lgrpo"), ("ppo_loclp", "ppo_loc"), ("ppo_loclp", "lgrpo_lp"),   # LPIPS mix
         ("lgrpo", "grpo_mse"), ("grpo_mse", "grpo")]   # control: same squared error, scene vs block unit; MSE vs PSNR
MAIN = PAIRS[:3]
CONTROL = PAIRS[6:]                                     # seed level too, reported separately (not in the Holm family)


def seed_level(A, B, sc):
    sa = np.array([np.mean([res[s][k][0] for s in sc]) for k in POL[A]])
    sb = np.array([np.mean([res[s][k][0] for s in sc]) for k in POL[B]])
    p = stats.ttest_ind(sa, sb, equal_var=False).pvalue if min(len(sa), len(sb)) > 1 else float("nan")
    out("    %-14s vs %-14s %+.3f dB  p=%.1e  (seeds %d vs %d; A mean %.3f min %.3f max %.3f | B mean %.3f min %.3f "
        "max %.3f; min A > max B: %s)" % (A, B, sa.mean() - sb.mean(), p, len(sa), len(sb), sa.mean(), sa.min(),
                                          sa.max(), sb.mean(), sb.min(), sb.max(), sa.min() > sb.max()))


def pairwise(sc, title):
    out("\n== direct comparisons, %s (n=%d scenes): A - B, paired 95%% CI over scenes, two-sided paired t-test; "
        "'A better' counts scenes (PSNR/SSIM higher, LPIPS lower), ties listed ==" % (title, len(sc)))
    pv = {}
    for A, B in PAIRS:
        if A not in POL or B not in POL:
            out("  %-14s vs %-14s (not available)" % (A, B)); continue
        a, b = per_scene(A, sc), per_scene(B, sc); cells = []
        for i, m in enumerate(["PSNR", "SSIM", "LPIPS"]):
            d = a[:, i] - b[:, i]; n = len(d); h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            better = int(((d > 0) if m != "LPIPS" else (d < 0)).sum()); p = stats.ttest_rel(a[:, i], b[:, i]).pvalue
            f = "%+.3f" if m == "PSNR" else "%+.4f"
            cells.append(("%s " + f + " [" + f + "," + f + "] p=%.1e A better %d/%d ties %d") %
                         (m, d.mean(), d.mean() - h, d.mean() + h, p, better, n, int((d == 0).sum())))
            if m == "PSNR": pv[(A, B)] = p
        out("  %-14s vs %-14s %s" % (A, B, " | ".join(cells)))
    main = [k for k in MAIN if k in pv]
    if main:                                       # Holm step-down over the three block-vs-scene PSNR hypotheses
        order = sorted(main, key=lambda k: pv[k]); adj, run = {}, 0.0
        for r_, k in enumerate(order):
            run = max(run, min(1.0, (len(order) - r_) * pv[k])); adj[k] = run
        out("  Holm-adjusted p (PSNR, %d main hypotheses): %s" % (len(main), ", ".join(
            "%s vs %s %.1e" % (A, B, adj[(A, B)]) for A, B in main)))
        out("  seed level (each run = one sample, scene-mean PSNR, Welch t-test):")
        for A, B in main:
            seed_level(A, B, sc)
    ctrl = [k for k in CONTROL if k in pv]
    if ctrl:
        out("  seed level, scene reward = -MSE control (additional comparisons, not Holm-adjusted):")
        for A, B in ctrl:
            seed_level(A, B, sc)


sc_all = sorted(res); sc_old = [s for s in sc_all if s in old40]; sc_new = [s for s in sc_all if s not in old40]
table(sc_all, "ALL scenes")
table(sc_new, "NEW scenes only (not the 40 used during development)")
table(sc_old, "OLD 40 scenes (sanity: must equal the earlier tables)")
pairwise(sc_new, "NEW 90 scenes (not used for hyper-parameter selection)")
pairwise(sc_all, "ALL scenes")
pairwise(sc_old, "OLD 40 development scenes")
fn = "summary130" + ("" if OFFICIAL else "_" + os.path.splitext(os.path.basename(A.res))[0]) + ("_partial" if PARTIAL else "")
open(os.path.join(R, fn + ".txt"), "w", encoding="utf-8").write(buf.getvalue())   # other inputs never overwrite the official table
