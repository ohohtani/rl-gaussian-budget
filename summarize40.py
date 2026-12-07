# -*- coding: utf-8 -*-
"""Table from the in-training evaluation (first 40 test scenes, final step of every run): mean +- 95% CI over seeds
and a paired per-scene comparison against block-reward GRPO.  Used for the hyper-parameter study (lr, G), which was run
on 40 scenes only; the PPO rows (epochs, clip) are compared with PPO + block reward, seeds 0-2.
Strict by default: every listed run must have finished (json at its final step) and evaluated exactly the 40
development scenes of runs/eval_ids.json with three finite metrics; the rule row needs the same 40 scenes in
runs/headroom2.json.  Every run must also be registered in jobs_all.txt with the settings its json records
(integrity.run_problems; no .pt needed: no_weights is accepted, these are the json results of training).
--partial lists every problem, leaves the runs it names out and lists groups without runs as "(not run)"; it writes
runs/summary40_partial.txt; nothing is filled in.
    python summarize40.py [--partial]     -> runs/summary40.txt
"""
import io, json, os, sys
import numpy as np
from scipy import stats
from registry import POL_ALL, REG
from integrity import eval_ids, fail_or_partial, partial_header, require_complete, run_problems, runs_named
PARTIAL = "--partial" in sys.argv

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")
G = {
    "colvar rule (no learning)": None,
    "REINFORCE (EMA baseline)": POL_ALL["reinforce"],
    "REINFORCE + block reward": POL_ALL["reinforce_loc"],
    "PPO (clip 0.2, 4 epochs)": POL_ALL["ppo"],
    "PPO + block reward": POL_ALL["ppo_loc"],
    "GRPO (scene reward)": POL_ALL["grpo"],
    "GRPO (scene reward = -MSE)": POL_ALL["grpo_mse"],
    "block-reward GRPO": POL_ALL["lgrpo"],
    "block-reward GRPO, MSE+LPIPS": POL_ALL["lgrpo_lp"],
    "PPO + block reward, MSE+LPIPS": POL_ALL["ppo_loclp"],
    "block-reward GRPO, seeds 0-2": POL_ALL["lgrpo"][:3],    # the reference for the hyper-parameter rows below
    "  lr 1e-4": ["lgrpo_m0.75_s%d_lr1e-4" % s for s in range(3)],
    "  lr 1e-3": ["lgrpo_m0.75_s%d_lr1e-3" % s for s in range(3)],
    "  G 4": ["lgrpo_m0.75_s%d_G4" % s for s in range(3)],
    "  G 16": ["lgrpo_m0.75_s%d_G16" % s for s in range(3)],
    "PPO + block reward, seeds 0-2": POL_ALL["ppo_loc"][:3],  # reference for the PPO rows below (4 epochs, clip 0.2)
    "  PPO epochs 1": ["ppo_m0.75_s%d_locE1" % s for s in range(3)],
    "  PPO epochs 2": ["ppo_m0.75_s%d_locE2" % s for s in range(3)],
    "  PPO epochs 8": ["ppo_m0.75_s%d_locE8" % s for s in range(3)],
    "  PPO clip 0.1": ["ppo_m0.75_s%d_locC01" % s for s in range(3)],
    "  PPO clip 0.3": ["ppo_m0.75_s%d_locC03" % s for s in range(3)],
}
REF, REF_HP, REF_PPO = "block-reward GRPO", "block-reward GRPO, seeds 0-2", "PPO + block reward, seeds 0-2"
buf = io.StringIO()


def out(*x):
    print(*x); print(*x, file=buf)


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), (stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)


hr = json.load(open(os.path.join(R, "headroom2.json")))
OLD40 = eval_ids()["old40"]
problems = require_complete({s: {"colvar": v.get("colvar@0.75")} for s, v in hr.items() if "colvar@0.75" in v},
                            OLD40, ["colvar"], "headroom2.json")
for g, names in G.items():
    for n in names or []:
        f = os.path.join(R, n + ".json")
        try:
            r = json.load(open(f))
        except Exception:
            problems.append("%s: no readable runs/%s.json" % (g.strip(), n)); continue
        if r["curve"][-1]["step"] < r["args"]["steps"]:
            problems.append("%s: %s stopped at step %d of %d" % (g.strip(), n, r["curve"][-1]["step"], r["args"]["steps"]))
        problems += require_complete({s: {n: v} for s, v in r["test"].items()}, OLD40, [n], n)
ALL_RUNS = [n for names in G.values() for n in names or []]
problems += run_problems(ALL_RUNS, REG, json_only=True)   # registered settings; the .pt is not read here
fail_or_partial(problems, PARTIAL)
LEFT_OUT = runs_named(problems, ALL_RUNS)     # --partial only (empty when strict)
per = {"colvar rule (no learning)": [{s: v["colvar@0.75"] for s, v in hr.items()}]}
if PARTIAL:
    buf.write(partial_header(problems, LEFT_OUT) + "\n")
out("%-32s %5s  %-16s %-18s %-18s" % ("group (40 test scenes)", "seeds", "PSNR", "SSIM", "LPIPS"))
for g, names in G.items():
    if names is not None:
        runs = []
        for n in names:
            f = os.path.join(R, n + ".json")
            if os.path.exists(f) and n not in LEFT_OUT:
                r = json.load(open(f))
                if r["curve"][-1]["step"] >= r["args"]["steps"]:
                    runs.append(r["test"])
        per[g] = runs
    if not per[g]:
        out("%-32s %5d  (not run)" % (g, 0)); continue
    fin = [np.mean(list(t.values()), 0) for t in per[g]]
    cells = []
    for i in range(3):
        m, h = ci([f[i] for f in fin])
        cells.append(("%.3f" if i == 0 else "%.4f") % m + ("" if np.isnan(h) else (" +-%.3f" if i == 0 else " +-%.4f") % h))
    out("%-32s %5d  %-16s %-18s %-18s" % (g, len(fin), *cells))
out("\npaired per-scene difference (seed-averaged per scene; LPIPS: lower is better; 'n/40' = scenes where the row is better)")
for g in G:
    ref = (REF_PPO if g.startswith("  PPO") else REF_HP) if g.startswith("  ") else REF
    if g in (REF, REF_HP, REF_PPO) or not per.get(g) or not per.get(ref):
        continue
    A, B = per[g], per[ref]
    sc = sorted(set.intersection(*[set(d) for d in A + B]))
    row = []
    for i, nm in enumerate(["PSNR", "SSIM", "LPIPS"]):
        a = np.array([np.mean([d[s][i] for d in A]) for s in sc]); b = np.array([np.mean([d[s][i] for d in B]) for s in sc])
        d = a - b; win = (d > 0).sum() if nm != "LPIPS" else (d < 0).sum()
        row.append("%s %+.4f p=%.1e %d/%d" % (nm, d.mean(), stats.ttest_rel(a, b).pvalue, win, len(sc)))
    out("  %-30s vs %-26s %s" % (g.strip(), ref, " | ".join(row)))
open(os.path.join(R, "summary40_partial.txt" if PARTIAL else "summary40.txt"), "w", encoding="utf-8").write(buf.getvalue())
