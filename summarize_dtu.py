# -*- coding: utf-8 -*-
"""Table for the cross-dataset test (runs/eval_dtu.json from eval_dtu.py): RE10K-trained policies on DTU, no retraining.
Policies: mean over seeds (+-95% CI over seed means).  Paired comparisons use the 15 scans as units (the 4 examples
of a scan share a scene, so they are averaged first); 'n/60' counts examples.
Strict by default: every seed of registry.POL_ALL must be a complete run under its registered settings, every seed
and rule must have three finite metrics on exactly the 60 examples (15 scans x 4) of runs/eval_ids.json, and the
policy files must match runs/eval_dtu_manifest.json and runs/eval130_manifest.json; runs saved before checkpoint
every policy must reproduce its final in-training evaluation in eval130.json (integrity.final_step_provenance; the
same .pt files are evaluated on DTU; bit for bit for the official eval130.json, within PROV_TOL for another --r130).  --partial reports what exists into runs/summary_dtu_partial.txt.
    python summarize_dtu.py [--partial]     -> runs/summary_dtu.txt
    python summarize_dtu.py --res runs/eval_dtu_fresh.json [--r130 runs/eval130_fresh.json]
        -> runs/summary_dtu_eval_dtu_fresh.txt (a re-evaluation from scratch; the official table is untouched)
"""
import argparse, io, json, os
import numpy as np
from scipy import stats
from integrity import (eval_ids, fail_or_partial, final_step_provenance, partial_header, require_complete, run_problems,
                       runs_named, verify_manifest)
from registry import POL, POL_ALL, REG

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
ap = argparse.ArgumentParser(); ap.add_argument("--partial", action="store_true")
ap.add_argument("--res", default=os.path.join(R, "eval_dtu.json"), help="results of eval_dtu.py (--out)")
ap.add_argument("--r130", default=os.path.join(R, "eval130.json"), help="RE10K results, for the provenance check")
A = ap.parse_args(); PARTIAL = A.partial
res = json.load(open(A.res))
NAMES = [n for v in POL_ALL.values() for n in v]
problems = run_problems(NAMES, REG) + verify_manifest(os.path.splitext(A.res)[0] + "_manifest.json", NAMES) + \
    verify_manifest(os.path.splitext(A.r130)[0] + "_manifest.json", NAMES) + \
    final_step_provenance(NAMES, json.load(open(A.r130)), eval_ids()["old40"],
                          exact=os.path.abspath(A.r130) == os.path.abspath(os.path.join(R, "eval130.json"))) + \
    require_complete(res, eval_ids()["dtu60"], NAMES + ["full", "random", "colvar", "depth", "opt_ctx"], os.path.basename(A.res))
fail_or_partial(problems, PARTIAL)
LEFT_OUT = runs_named(problems, NAMES)        # --partial: runs with any problem are not used (empty when strict)
POL = {k: [n for n in v if n not in LEFT_OUT] for k, v in POL.items()}
POL = {k: v for k, v in POL.items() if v and all(n in res[e] for e in res for n in v)}   # = POL_ALL when strict
EX = sorted(res); SCANS = sorted({e.rsplit("_", 2)[0] for e in EX}, key=lambda s: int(s[4:]))
ROWS = [("full (no merge, upper bound)", "full"), ("random", "random"), ("colvar rule", "colvar"), ("depth rule", "depth"),
        ("REINFORCE", "reinforce"), ("REINFORCE + block reward", "reinforce_loc"), ("PPO", "ppo"),
        ("PPO + block reward", "ppo_loc"), ("GRPO (scene reward)", "grpo"), ("GRPO (scene reward = -MSE)", "grpo_mse"), ("block-reward GRPO", "lgrpo"),
        ("block-reward GRPO, MSE+LPIPS", "lgrpo_lp"), ("PPO + block reward, MSE+LPIPS", "ppo_loclp"),
        ("per-scene optimisation (150 renders)", "opt_ctx")]
buf = io.StringIO()
if PARTIAL:
    buf.write(partial_header(problems, LEFT_OUT) + "\n")


def out(*x):
    print(*x); print(*x, file=buf)


def per_example(key):
    """(examples, 3) seed-averaged metrics"""
    ks = POL.get(key, [key])
    return np.array([np.mean([res[e][k] for k in ks], 0) for e in EX])


def per_scan(key):
    v = per_example(key)
    return np.array([v[[i for i, e in enumerate(EX) if e.rsplit("_", 2)[0] == s]].mean(0) for s in SCANS])


out("DTU cross-dataset (RE10K-trained, no retraining): %d scans, %d examples, m=0.75 (43.75%% of Gaussians kept)" % (len(SCANS), len(EX)))
out("%-38s %-16s %-8s %-8s" % ("method", "PSNR", "SSIM", "LPIPS"))
for nm, key in ROWS:
    if key not in POL and key not in res[EX[0]]:
        continue
    a = per_example(key).mean(0); ci = ""
    if key in POL:
        seeds = np.array([np.mean([res[e][k][0] for e in EX]) for k in POL[key]])
        ci = (" +-%.3f" % (stats.t.ppf(0.975, len(seeds) - 1) * seeds.std(ddof=1) / np.sqrt(len(seeds)))) if len(seeds) > 1 else " +-n/a"
    out("%-38s %-16s %-8.4f %-8.4f %s" % (nm, "%.3f" % a[0] + ci, a[1], a[2], ("(%d seeds)" % len(POL[key])) if key in POL else ""))


def paired(key, ref):
    if any(k not in POL and k not in res[EX[0]] for k in (key, ref)):
        out("  %-30s vs %-14s (not available)" % (key, ref)); return
    A, B = per_scan(key), per_scan(ref); Ae, Be = per_example(key), per_example(ref); row = []
    for i, m in enumerate(["PSNR", "SSIM", "LPIPS"]):
        d = A[:, i] - B[:, i]; de = Ae[:, i] - Be[:, i]
        w = (d > 0).sum() if m != "LPIPS" else (d < 0).sum(); we = (de > 0).sum() if m != "LPIPS" else (de < 0).sum()
        row.append("%s %+.3f p=%.1e %d/%d scans %d/%d ex" % (m, d.mean(), stats.ttest_rel(A[:, i], B[:, i]).pvalue, w, len(SCANS), we, len(EX)))
    out("  %-30s vs %-14s %s" % (key, ref, " | ".join(row)))


out("\nblock reward vs scene reward (same estimator; 'n/N' = units where the first-named row is better); the last two "
    "rows: the scene reward = -MSE control")
for b_, s_ in [("reinforce_loc", "reinforce"), ("ppo_loc", "ppo"), ("lgrpo", "grpo"), ("lgrpo", "grpo_mse"), ("grpo_mse", "grpo")]:
    paired(b_, s_)
out("\nvs the colvar rule and among the block-reward rows")
for k in ["lgrpo", "ppo_loc", "reinforce_loc", "grpo", "ppo", "reinforce", "lgrpo_lp", "ppo_loclp", "depth", "random"]:
    paired(k, "colvar")
for k in ["ppo_loc", "lgrpo_lp", "ppo_loclp"]:
    paired(k, "lgrpo")
OFFICIAL = os.path.abspath(A.res) == os.path.abspath(os.path.join(R, "eval_dtu.json"))
fn = "summary_dtu" + ("" if OFFICIAL else "_" + os.path.splitext(os.path.basename(A.res))[0]) + ("_partial" if PARTIAL else "")
open(os.path.join(R, fn + ".txt"), "w", encoding="utf-8").write(buf.getvalue())   # other inputs never overwrite the official table
