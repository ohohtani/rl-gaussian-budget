# -*- coding: utf-8 -*-
"""The runs behind every reported table: the seeds of each method (POL_ALL) and the settings each run is registered
with (jobs_all.txt).  Imported by the evaluations (eval130.py, eval_budget.py, eval_dtu.py) and the tables
(summarize*.py); no MVSplat import, so the tables run without the generator installed.
POL keeps the runs that are complete under their registered settings (integrity.run_problems: final step, valid .pt,
saved settings = registered settings); EXCLUDED lists the others with the reason.  The evaluations stop when a run is
excluded unless --allow_missing is given (require_all); the strict tables refuse it in any case.
"""
from integrity import registered, run_problems

POL_ALL = {   # final-step policy of every seed (seeds 0-2: first batch, seeds 3-4: a later batch; all runs are listed in jobs_all.txt)
    "grpo": ["grpo_m0.75_s0_fix_plain", "grpo_m0.75_s1_fix_plain_s1", "grpo_m0.75_s2_fix_plain_s2",
             "grpo_m0.75_s3_x", "grpo_m0.75_s4_x"],
    "reinforce": ["reinforce_m0.75_s%d_alg" % s for s in range(5)],
    "ppo": ["ppo_m0.75_s%d_alg" % s for s in range(5)],
    "lgrpo": ["lgrpo_m0.75_s0_fix", "lgrpo_m0.75_s1_fix_s1", "lgrpo_m0.75_s2_fix_s2", "lgrpo_m0.75_s3_x", "lgrpo_m0.75_s4_x"],
    "ppo_loc": ["ppo_m0.75_s%d_loc" % s for s in range(5)],
    "reinforce_loc": ["reinforce_m0.75_s%d_loc" % s for s in range(5)],
    "lgrpo_lp": ["lgrpo_m0.75_s%d_lp" % s for s in range(3)],     # block reward on MSE + 0.05 LPIPS (jobs3.txt)
    "ppo_loclp": ["ppo_m0.75_s%d_loclp" % s for s in range(3)],   # PPO, same MSE + 0.05 LPIPS block reward (jobs4.txt)
    # control: scene reward = -MSE (the block reward's error, summed over the scene) instead of PSNR (jobs6.txt)
    "grpo_mse": ["grpo_m0.75_s%d_smse" % s for s in range(5)],
}
NAMES = [n for v in POL_ALL.values() for n in v]
REG = registered()
EXCLUDED = {n: why for n in NAMES for why in run_problems([n], REG)}
POL = {k: [n for n in v if n not in EXCLUDED] for k, v in POL_ALL.items()}
POL = {k: v for k, v in POL.items() if v}


def require_all(allow_missing):
    """print every excluded run with its reason; stop unless the caller allows evaluating a subset"""
    for why in EXCLUDED.values():
        print("not evaluated:", why, flush=True)
    if EXCLUDED and not allow_missing:
        raise SystemExit("%d registered run(s) are not complete (listed above): unzip rl_ffgs_policies.zip / finish "
                         "them, or pass --allow_missing to evaluate the others" % len(EXCLUDED))
