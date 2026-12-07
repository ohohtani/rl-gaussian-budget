# -*- coding: utf-8 -*-
"""Report figures from saved results (runs/*.json); the policy lists come from registry.POL, so the figures and the
tables always use the same runs.  GPU is needed only for fig3/fig4 (renders) and the merge-fraction panel of fig2.
    python make_figures.py            # all figures -> figs/
    python make_figures.py --no_gpu   # skip the rendered figures (fig3, fig4) and reuse fig2's saved fraction
Figures
  fig1_curves.png   test PSNR / SSIM / LPIPS vs training step (first 40 test scenes), mean over seeds, band = seed min..max
  fig2_hack.png     budget reward hacking: train reward and test PSNR of the hacked vs the fixed run, realised merge fraction
  fig3_qual.png     renders on 3 test scenes chosen by a fixed rule (90th percentile / median / minimum of the RL gain)
  fig4_mask.png     which blocks are kept, same scenes
  fig5_hparam.png   block-reward GRPO: lr and G (40 scenes; non-default settings were run on a second machine)
  fig12_ppo_hparam.png  PPO + block reward: epochs per batch and clip (40 scenes, seeds 0-2)
  fig13_dtu.png  RE10K-trained policies on DTU, no retraining (eval_dtu.py)
  fig6_final.png    final comparison on the 130 test scenes, 3 metrics, small dots = seeds
  fig8_2x2.png      estimator (REINFORCE / PPO / GRPO) x reward (scene PSNR / block-wise), 130 scenes, 3 metrics
  fig9_budget.png   policies trained at m=0.75 evaluated at m=0.5 / 0.75 / 0.9 (no retraining), gain over colvar
  fig10_tradeoff.png PSNR vs LPIPS of every method (130 scenes), arrows = reward changes
  fig11_block_bias.png one-block flips: block-reward change vs true image-error change (block_bias.py)
  (fig7_keep.png comes from analyze_masks.py)
"""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from registry import POL

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs"); OUT = os.path.join(HERE, "figs")
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e3e6ea", "grid.linewidth": 0.8, "axes.edgecolor": "#9aa3ad", "axes.labelcolor": "#2b3440",
                     "xtick.color": "#4a5566", "ytick.color": "#4a5566", "savefig.dpi": 200, "savefig.bbox": "tight"})
# Okabe-Ito based (colour-blind safe); a block-reward variant is the darker shade of its estimator
NAME = {"reinforce": "REINFORCE", "reinforce_loc": "REINFORCE + 블록 보상", "ppo": "PPO", "ppo_loc": "PPO + 블록 보상",
        "grpo": "GRPO (장면 보상)", "lgrpo": "블록 보상 GRPO", "lgrpo_lp": "블록 보상 GRPO (MSE+LPIPS)",
        "ppo_loclp": "PPO + 블록 보상 (MSE+LPIPS)"}
COL = {"reinforce": "#CC79A7", "reinforce_loc": "#8B3A73", "ppo": "#E69F00", "ppo_loc": "#9E6A00", "grpo": "#56B4E9",
       "lgrpo": "#0072B2", "lgrpo_lp": "#009E73", "ppo_loclp": "#66C2A5", "colvar": "#D55E00", "random": "#999999", "depth": "#7f7f7f",
       "opt_ctx": "#555555", "full": "#333333"}
MET = [("PSNR (dB) ↑", 0), ("SSIM ↑", 1), ("LPIPS ↓", 2)]


def J(n):
    return json.load(open(os.path.join(R, n + ".json")))


def savefig(fig, name):
    os.makedirs(OUT, exist_ok=True); fig.savefig(os.path.join(OUT, name)); plt.close(fig)


def fig_curves():
    hr = json.load(open(os.path.join(R, "headroom2.json"))); colvar = np.mean([v["colvar@0.75"] for v in hr.values()], 0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for key in ["reinforce", "ppo", "grpo", "reinforce_loc", "ppo_loc", "lgrpo"]:
        if key not in POL: continue
        runs = [J(n)["curve"] for n in POL[key]]; steps = [c["step"] for c in runs[0]]
        for _lab, i in MET:
            k = ["psnr", "ssim", "lpips"][i]; Y = np.array([[c[k] for c in r] for r in runs])
            ax[i].plot(steps, Y.mean(0), "-" if key in ("lgrpo",) or not key.endswith("loc") else "--", color=COL[key], lw=2,
                       marker="o", ms=3, label="%s (%d시드)" % (NAME[key], len(runs)))
            ax[i].fill_between(steps, Y.min(0), Y.max(0), color=COL[key], alpha=0.12, lw=0)
    for lab, i in MET:
        ax[i].axhline(colvar[i], color=COL["colvar"], lw=1.5, ls=":", label="colvar 규칙 (학습 없음)")
        ax[i].set_xlabel("학습 step"); ax[i].set_title(lab, loc="left", fontsize=11)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle("학습 곡선: 테스트 앞 40장면 (선 = 시드 평균, 띠 = 시드 최소~최대, 점선 = REINFORCE·PPO의 블록 보상 변형)", x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig1_curves.png")


def parse_train(log):
    s, v = [], []
    for ln in open(log, encoding="utf-8", errors="ignore"):
        m = re.match(r"step\s+(\d+)\s+train psnr ([\d.]+)", ln)
        if m: s.append(int(m.group(1))); v.append(float(m.group(2)))
    return np.array(s), np.array(v)


def fig_hack(frac):
    hr = json.load(open(os.path.join(R, "headroom2.json"))); colvar = np.mean([v["colvar@0.75"] for v in hr.values()], 0)
    sm = lambda v, k=5: np.convolve(np.pad(v, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(1, 3 if frac else 2, figsize=(13 if frac else 9, 3.8))
    s1, v1 = parse_train(os.path.join(R, "invalid_budgetleak", "train_lgrpo_s0.log"))
    s2, v2 = parse_train(os.path.join(R, "train_lgrpo_fix.log"))
    ax[0].plot(s1, sm(v1), color="#D55E00", lw=2, label="수정 전 (예산 우회)"); ax[0].plot(s2, sm(v2), color="#0072B2", lw=2, label="수정 후")
    ax[0].set_title("학습 중 받은 보상 (train PSNR, 이동평균)", loc="left", fontsize=11); ax[0].set_xlabel("학습 step")
    ax[0].legend(frameon=False, fontsize=9, loc="center right")
    e1 = J("invalid_budgetleak/lgrpo_m0.75_s0")["curve"]; e2 = J("lgrpo_m0.75_s0_fix")["curve"]
    ax[1].plot([c["step"] for c in e1], [c["psnr"] for c in e1], "-o", ms=3, color="#D55E00", lw=2, label="수정 전")
    ax[1].plot([c["step"] for c in e2], [c["psnr"] for c in e2], "-o", ms=3, color="#0072B2", lw=2, label="수정 후")
    ax[1].axhline(colvar[0], color="#999999", ls=":", lw=1.2, label="colvar 규칙")
    ax[1].set_title("테스트 PSNR (정확히 75% 병합해서 평가)", loc="left", fontsize=11); ax[1].set_xlabel("학습 step"); ax[1].legend(frameon=False, fontsize=9)
    if frac:
        vals = [0.75, frac["hacked_mean"], frac["fixed_mean"]]
        b = ax[2].bar(["목표", "수정 전 정책", "수정 후 정책"], vals, color=["#bbbbbb", "#D55E00", "#0072B2"], width=0.55)
        for r_, v in zip(b, vals, strict=True): ax[2].text(r_.get_x() + r_.get_width() / 2, v + 0.02, "%.0f%%" % (v * 100), ha="center", fontsize=10)
        ax[2].set_ylim(0, 1); ax[2].set_title("학습 방식대로 샘플할 때의 병합 비율", loc="left", fontsize=11)
        ax[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax[2].text(0.5, -0.2, "학습 장면 %d개 평균 (기댓값)" % frac["n"], transform=ax[2].transAxes, ha="center", fontsize=8, color="#666")
    fig.suptitle("보상 해킹: 정책이 '75% 병합' 제약을 우회해 학습 보상만 올림", x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig2_hack.png")


def fig_hparam():
    lg = POL["lgrpo"][:3]                  # the hyper-parameter runs exist for seeds 0-2 only: compare like with like
    sets = [("lr 3e-4, G 8\n(기준)", lg, "#0072B2"),
            ("G 4\n[기기2]", ["lgrpo_m0.75_s%d_G4" % s for s in range(3)], "#56B4E9"),
            ("G 16\n[기기2]", ["lgrpo_m0.75_s%d_G16" % s for s in range(3)], "#56B4E9"),
            ("lr 1e-4\n[기기2]", ["lgrpo_m0.75_s%d_lr1e-4" % s for s in range(3)], "#E69F00"),
            ("lr 1e-3\n[기기2]", ["lgrpo_m0.75_s%d_lr1e-3" % s for s in range(3)], "#E69F00")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for lab, i in MET:
        for j, (_nm, ns, c) in enumerate(sets):
            v = [np.mean([t[i] for t in J(n)["test"].values()]) for n in ns]
            ax[i].scatter([j] * len(v), v, color=c, s=18, alpha=0.6, zorder=3)
            ax[i].plot([j - 0.25, j + 0.25], [np.mean(v)] * 2, color=c, lw=2.5, zorder=4)
        ax[i].set_xticks(range(len(sets))); ax[i].set_xticklabels([s[0] for s in sets], fontsize=8)
        ax[i].set_title(lab, loc="left", fontsize=11); ax[i].grid(axis="x", visible=False)
    fig.suptitle("블록 보상 GRPO의 하이퍼파라미터 민감도 (테스트 40장면, 시드 0~2; 점 = 시드, 막대 = 평균)", x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig5_hparam.png")


def fig_ppo_hparam():
    """PPO + block reward: epochs per batch and clip range (40 scenes, seeds 0-2, all on the local RTX 3090)."""
    ref = POL["ppo_loc"][:3]; nm = lambda t: ["ppo_m0.75_s%d_%s" % (s, t) for s in range(3)]
    sets = [("반복 1", nm("locE1"), "#E69F00"), ("반복 2", nm("locE2"), "#E69F00"), ("반복 4\n(기준)", ref, "#0072B2"),
            ("반복 8", nm("locE8"), "#E69F00"), ("clip 0.1", nm("locC01"), "#009E73"), ("clip 0.3", nm("locC03"), "#009E73")]
    sets = [x for x in sets if all(os.path.exists(os.path.join(R, n + ".json")) for n in x[1])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    gr = [np.mean([t for t in J(n)["test"].values()], 0) for n in POL["lgrpo"][:3]]
    for lab, i in MET:
        for j, (_nm, ns, c) in enumerate(sets):
            v = [np.mean([t[i] for t in J(n)["test"].values()]) for n in ns]
            ax[i].scatter([j] * len(v), v, color=c, s=18, alpha=0.6, zorder=3)
            ax[i].plot([j - 0.25, j + 0.25], [np.mean(v)] * 2, color=c, lw=2.5, zorder=4)
        ax[i].axhline(np.mean([g[i] for g in gr]), color="#666", lw=1, ls="--", zorder=2)
        nE = sum(1 for x in sets if not x[0].startswith("clip"))              # separator between epochs and clip
        if 0 < nE < len(sets): ax[i].axvline(nE - 0.5, color="#ccc", lw=1)
        ax[i].set_xticks(range(len(sets))); ax[i].set_xticklabels([s[0] for s in sets], fontsize=8)
        ax[i].set_title(lab, loc="left", fontsize=11); ax[i].grid(axis="x", visible=False)
    fig.suptitle("PPO + 블록 보상: 배치당 반복 횟수와 clip (테스트 40장면, 시드 0~2; 점 = 시드, 막대 = 평균, 점선 = 블록 보상 GRPO)", x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig12_ppo_hparam.png")


def load130():
    res = json.load(open(os.path.join(R, "eval130.json"))); sc = sorted(res)
    return res, sc


def fig_final():
    res, sc = load130()
    mean = lambda k: np.mean([res[s][k] for s in sc], 0)
    rows = [("무작위", "random", None), ("colvar 규칙", "colvar", None), ("거리 규칙", "depth", None)]
    for key in ["reinforce", "ppo", "grpo", "reinforce_loc", "ppo_loc", "lgrpo", "lgrpo_lp", "ppo_loclp"]:
        if key in POL and all(n in res[s] for s in sc for n in POL[key]):
            rows.append((NAME[key], key, np.array([mean(n) for n in POL[key]])))
    rows.append(("장면별 최적화\n(렌더 150회)", "opt_ctx", None))
    full = mean("full")
    fig, ax = plt.subplots(1, 3, figsize=(13, 0.42 * len(rows) + 1.2))
    for lab, i in MET:
        for j, (_nm, key, fin) in enumerate(rows):
            m = fin.mean(0) if fin is not None else mean(key)
            if fin is not None:
                ax[i].scatter(fin[:, i], [j] * len(fin), color=COL[key], s=16, alpha=0.5, zorder=3)
            ax[i].scatter([m[i]], [j], color=COL[key], s=60, zorder=4, edgecolor="white", linewidth=1.5)
        ax[i].axvline(full[i], color="#333333", ls=":", lw=1.2)
        ax[i].text(full[i], -0.75, ("원본 (병합 없음) " if i < 2 else " 원본 (병합 없음)"), fontsize=8, color="#333333",
                   ha="right" if i < 2 else "left", va="center")
        ax[i].set_yticks(range(len(rows))); ax[i].set_yticklabels([r[0] for r in rows] if i == 0 else [], fontsize=9)
        ax[i].set_title(lab, loc="left", fontsize=11); ax[i].set_ylim(len(rows) - 0.5, -1.1); ax[i].grid(axis="y", visible=False)
    fig.suptitle("최종 비교: 가우시안 43.75%%, 테스트 %d장면 (큰 점 = 평균, 작은 점 = 시드)" % len(sc), x=0.01, y=1.03, ha="left", fontsize=12)
    savefig(fig, "fig6_final.png")


def fig_2x2():
    res, sc = load130()
    pairs = [("REINFORCE", "reinforce", "reinforce_loc"), ("PPO", "ppo", "ppo_loc"), ("GRPO", "grpo", "lgrpo")]
    if not all(k in POL and all(n in res[s] for s in sc for n in POL[k]) for _, a_, b_ in pairs for k in (a_, b_)):
        print("fig8 skipped: 2x2 runs not evaluated on the 130 scenes yet"); return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); w = 0.36
    for lab, i in MET:
        for j, (_nm, a_, b_) in enumerate(pairs):
            for off, key in [(-w / 2, a_), (w / 2, b_)]:
                seeds = np.array([np.mean([res[s][n][i] for s in sc]) for n in POL[key]])
                c = "#9aa3ad" if key == a_ else COL[b_]        # dot plot: no zero baseline is implied
                ax[i].scatter([j + off] * len(seeds), seeds, color=c, s=14, alpha=0.6, zorder=3)
                ax[i].scatter([j + off], [seeds.mean()], color=c, s=90, marker="D" if key == b_ else "o",
                              edgecolor="white", linewidth=1.2, zorder=4)
            ma = np.mean([np.mean([res[s][n][i] for s in sc]) for n in POL[a_]])
            mb = np.mean([np.mean([res[s][n][i] for s in sc]) for n in POL[b_]])
            ax[i].annotate("", xy=(j + w / 2, mb), xytext=(j - w / 2, ma),
                           arrowprops=dict(arrowstyle="->", color="#4a5566", lw=1.2), zorder=2)
        ax[i].set_xticks(range(3)); ax[i].set_xticklabels([p[0] for p in pairs]); ax[i].set_title(lab, loc="left", fontsize=11)
        lo = min(np.mean([res[s][n][i] for s in sc]) for _, a_, b_ in pairs for k in (a_, b_) for n in POL[k])
        hi = max(np.mean([res[s][n][i] for s in sc]) for _, a_, b_ in pairs for k in (a_, b_) for n in POL[k])
        pad = (hi - lo) * 0.25; ax[i].set_ylim(lo - pad, hi + pad); ax[i].grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color="#9aa3ad", ms=9), Line2D([], [], marker="D", ls="", color="#0072B2", ms=8)],
               ["장면 보상 (장면 PSNR 하나)", "블록 보상 (블록마다 자기 자리의 오차)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("추정량 × 보상 단위 (테스트 %d장면, 큰 점 = 시드 평균, 작은 점 = 시드, 화살표 = 보상만 바꾼 변화)" % len(sc), x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig8_2x2.png")


def fig_dtu():
    """fig8's layout on DTU (eval_dtu.py): RE10K-trained policies, no retraining; dashed = colvar rule, dotted = per-scene opt."""
    f = os.path.join(R, "eval_dtu.json")
    if not os.path.exists(f): return
    res = json.load(open(f)); sc = sorted(res)
    pairs = [("REINFORCE", "reinforce", "reinforce_loc"), ("PPO", "ppo", "ppo_loc"), ("GRPO", "grpo", "lgrpo")]
    mean = lambda key, i: np.mean([np.mean([res[s][n][i] for n in POL.get(key, [key])]) for s in sc])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); w = 0.36
    for lab, i in MET:
        vals = []
        for j, (_nm, a_, b_) in enumerate(pairs):
            for off, key in [(-w / 2, a_), (w / 2, b_)]:
                seeds = np.array([np.mean([res[s][n][i] for s in sc]) for n in POL[key]]); vals += list(seeds)
                c = "#9aa3ad" if key == a_ else COL[b_]
                ax[i].scatter([j + off] * len(seeds), seeds, color=c, s=14, alpha=0.6, zorder=3)
                ax[i].scatter([j + off], [seeds.mean()], color=c, s=90, marker="D" if key == b_ else "o",
                              edgecolor="white", linewidth=1.2, zorder=4)
            ax[i].annotate("", xy=(j + w / 2, mean(b_, i)), xytext=(j - w / 2, mean(a_, i)),
                           arrowprops=dict(arrowstyle="->", color="#4a5566", lw=1.2), zorder=2)
        for key, ls in [("colvar", "--"), ("opt_ctx", ":")]:
            v = mean(key, i); vals.append(v)
            ax[i].axhline(v, color="#D55E00" if key == "colvar" else "#333", ls=ls, lw=1.1, zorder=1)
        lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.15
        ax[i].set_ylim(lo - pad, hi + pad); ax[i].set_xlim(-0.55, 2.55)
        ax[i].set_xticks(range(3)); ax[i].set_xticklabels([p[0] for p in pairs]); ax[i].set_title(lab, loc="left", fontsize=11)
        ax[i].grid(axis="x", visible=False)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", ls="", color="#9aa3ad", ms=9), Line2D([], [], marker="D", ls="", color="#0072B2", ms=8),
                Line2D([], [], ls="--", color="#D55E00", lw=1.1), Line2D([], [], ls=":", color="#333", lw=1.1)],
               ["장면 보상", "블록 보상", "colvar 규칙 (학습 없음)", "장면별 최적화 (렌더 150회)"],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("다른 데이터셋: RE10K에서 학습한 정책을 재학습 없이 DTU에 적용 (scan %d개 × 4 = %d예제, 가우시안 43.75%%)"
                 % (len({s.rsplit('_', 2)[0] for s in sc}), len(sc)), x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig13_dtu.png")


def fig_budget():
    f = os.path.join(R, "eval_budget.json")
    if not os.path.exists(f): return
    eb = json.load(open(f)); r130, sc = load130()
    ms = ["0.50", "0.75", "0.90"]
    src = {m: ({s: r130[s] for s in sc} if m == "0.75" else {s: eb[s][m] for s in eb if m in eb[s]}) for m in ms}
    keys = [k for k in ["reinforce", "ppo", "grpo", "reinforce_loc", "ppo_loc", "lgrpo", "depth"] if k == "depth" or k in POL]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for lab, i in MET:
        for key in keys:
            ys = []
            for m in ms:
                S = src[m]; scs = sorted(S); ks = POL.get(key, [key])
                if not all(k in S[s] for s in scs for k in ks): ys.append(np.nan); continue
                ys.append(np.mean([np.mean([S[s][k][i] for k in ks]) - S[s]["colvar"][i] for s in scs]))
            ax[i].plot([float(m) for m in ms], ys, "-o", color=COL[key], lw=2 if key == "lgrpo" else 1.3, ms=4,
                       ls="--" if key.endswith("loc") else "-", label=NAME.get(key, "거리 규칙"))
        ax[i].axhline(0, color=COL["colvar"], ls=":", lw=1.2)
        ax[i].set_xticks([0.5, 0.75, 0.9]); ax[i].set_xticklabels(["m=0.5\n(가우시안 62.5%)", "m=0.75 (학습)\n(43.75%)", "m=0.9\n(32.5%)"])
        ax[i].set_title(lab + " − colvar", loc="left", fontsize=11)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("예산 이전: m=0.75로 학습한 정책을 다시 학습하지 않고 다른 예산에서 평가 (colvar 규칙 대비 차이, 130장면)",
                 x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig9_budget.png")


def gpu_figs():
    """fig3/fig4 (renders) and the realised merge fraction of the hacked vs fixed policy (fig2, third panel)"""
    import torch, common as C, merge as M, grpo as Gp
    torch.manual_seed(0); Gp.Policy.KAPPA = 2.0
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    def pol(path):
        p = Gp.Policy().cuda(); p.load_state_dict(torch.load(path, map_location="cuda")); p.eval(); return p
    P = {"블록 보상 GRPO": pol(os.path.join(R, POL["lgrpo"][0] + ".pt"))}
    # selection rule (fixed in advance): RL gain over colvar on the 130 scenes, mean over seeds
    res, sc = load130()
    gain = {s: np.mean([res[s][n][0] for n in POL["lgrpo"]]) - res[s]["colvar"][0] for s in sc}
    order = sorted(gain, key=gain.get)
    pick = {"상위 10%": order[int(round(0.9 * (len(order) - 1)))], "중앙값": order[len(order) // 2], "최저": order[0]}
    want = {v: k for k, v in pick.items()}
    qual, masks = {}, {}
    for ex in C.iterate(cfg):
        b = C.to_batch(ex); s_ = b["scene"][0]
        if s_ not in want: continue
        ctx, tgt = b["context"], b["target"]
        t1 = {k: (v[:, :1] if torch.is_tensor(v) and v.dim() >= 2 else v) for k, v in tgt.items()}
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
            f, orig, mer = M.block_features(g, ctx["image"]); Nb = f.shape[0]; nm = int(round(0.75 * Nb))
            mk = {"무작위": torch.zeros(Nb, dtype=torch.bool, device="cuda"), "colvar 규칙": torch.zeros(Nb, dtype=torch.bool, device="cuda")}
            mk["무작위"][torch.randperm(Nb, device="cuda")[:nm]] = True; mk["colvar 규칙"][f[:, 0].argsort()[:nm]] = True
            maps = Gp.block_maps(g, ctx)
            for k, p in P.items():
                mk[k] = Gp.topk_mask(p(maps), 0.75)
            gt = t1["image"][0]
            row = {"정답 사진": (gt[0].permute(1, 2, 0).cpu().numpy(), None),
                   "원본 (131k)": (C.render(dec, g, t1)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy(), C.metrics(C.render(dec, g, t1), gt))}
            for k in ["무작위", "colvar 규칙"] + list(P):
                pr = C.render(dec, M.assemble(orig, mer, mk[k]), t1)
                row[k] = (pr[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy(), C.metrics(pr, gt))
            qual[want[s_]] = (s_, row, gain[s_])
            masks[want[s_]] = (ctx["image"][0, 0].permute(1, 2, 0).cpu().numpy(),
                               {k: mk[k][:128 * 128].reshape(128, 128).cpu().numpy() for k in ["colvar 규칙", "블록 보상 GRPO"]})
        if len(qual) == len(want): break
    cols = ["정답 사진", "원본 (131k)", "무작위", "colvar 규칙"] + list(P); keys = ["상위 10%", "중앙값", "최저"]
    fig, ax = plt.subplots(3, len(cols), figsize=(2.5 * len(cols), 8.2))
    for i, k in enumerate(keys):
        s_, row, gn = qual[k]
        for j, c in enumerate(cols):
            im, m = row[c]; ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
            for sp in ax[i, j].spines.values(): sp.set_visible(False)
            if i == 0: ax[i, j].set_title(c + ("" if c in ("정답 사진", "원본 (131k)") else "\n(가우시안 43.75%)"), fontsize=10)
            if m is not None: ax[i, j].set_xlabel("%.2f dB / %.3f / %.3f" % m, fontsize=8)
        ax[i, 0].set_ylabel("%s\nRL−규칙 %+.2f dB" % (k, gn), fontsize=9)
    fig.suptitle("렌더 비교 (PSNR / SSIM / LPIPS, 첫 target 뷰). 장면 선정: RL의 규칙 대비 이득 상위 10%·중앙값·최저 (130장면 중)",
                 x=0.01, y=1.02, ha="left", fontsize=11)
    savefig(fig, "fig3_qual.png")
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    for i, k in enumerate(keys):
        img, mm = masks[k]; ax[i, 0].imshow(img); ax[i, 0].set_ylabel(k, fontsize=10)
        for j, c in enumerate(["colvar 규칙", "블록 보상 GRPO"]):
            keep = ~mm[c]; ov = img.copy() * 0.35 + 0.65 * 0.92; up = np.kron(keep, np.ones((2, 2))).astype(bool); ov[up] = img[up]
            ax[i, j + 1].imshow(ov)
            if i == 0: ax[i, j + 1].set_title(c + "\n(선명한 곳 = 병합하지 않고 남긴 25%)", fontsize=10)
        if i == 0: ax[i, 0].set_title("입력 사진 (context 뷰 1)", fontsize=10)
        for a_ in ax[i]: a_.set_xticks([]); a_.set_yticks([]); a_.grid(False); [sp.set_visible(False) for sp in a_.spines.values()]
    fig.suptitle("정책이 어디를 남기는가 (fig3과 같은 장면)", x=0.01, y=1.04, ha="left", fontsize=12)
    savefig(fig, "fig4_mask.png")
    json.dump({k: {"scene": qual[k][0], "gain_vs_colvar": qual[k][2]} for k in keys},
              open(os.path.join(OUT, "fig3_scenes.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # realised merge fraction when sampling as in training: hacked (raw logits) vs fixed (standardised) policy
    cfg_tr = C.load_cfg(sampler="bounded", extra=["dataset.view_sampler.warm_up_steps=0",
                                                  "dataset.view_sampler.initial_min_distance_between_context_views=45",
                                                  "dataset.view_sampler.initial_max_distance_between_context_views=192"])
    Gp.Policy.KAPPA = None; hk = pol(os.path.join(R, "invalid_budgetleak", "lgrpo_m0.75_s0.pt")); fx = pol(os.path.join(R, "lgrpo_m0.75_s0_fix.pt"))
    fh, ff = [], []
    for n, ex in enumerate(C.iterate(cfg_tr, "train")):
        if n >= 20: break
        b = C.to_batch(ex)
        with torch.no_grad():
            g = enc(b["context"], 0, deterministic=False); maps = Gp.block_maps(g, b["context"])
            Gp.Policy.KAPPA = None; l = hk(maps); fh.append(torch.sigmoid(l + Gp.shift_for(l, 0.75)).mean().item())
            Gp.Policy.KAPPA = 2.0; l = fx(maps); ff.append(torch.sigmoid(l + Gp.shift_for(l, 0.75)).mean().item())
    fr = dict(n=len(fh), hacked_mean=float(np.mean(fh)), hacked_min=float(np.min(fh)), hacked_max=float(np.max(fh)), fixed_mean=float(np.mean(ff)))
    json.dump(fr, open(os.path.join(OUT, "fig2_fraction.json"), "w"), indent=1)
    return fr


def fig_tradeoff():
    """PSNR vs LPIPS of every method (130 scenes): seed means with 95% CI bars, arrows = scene -> block reward."""
    from scipy import stats
    res, sc = load130()
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    pts = {}
    for key in ["reinforce", "ppo", "grpo", "reinforce_loc", "ppo_loc", "lgrpo", "lgrpo_lp", "ppo_loclp"]:
        if key not in POL or not all(n in res[s] for s in sc for n in POL[key]): continue
        f = np.array([np.mean([res[s][n] for s in sc], 0) for n in POL[key]])
        m = f.mean(0); h = stats.t.ppf(0.975, len(f) - 1) * f.std(0, ddof=1) / np.sqrt(len(f))
        ax.errorbar(m[2], m[0], xerr=h[2], yerr=h[0], fmt="D" if key in ("reinforce_loc", "ppo_loc", "lgrpo") else
                    ("s" if key.endswith("lp") else "o"), color=COL[key], ms=8, mec="white", mew=1.2, elinewidth=1.0, ecolor=COL[key] + "80", capsize=0, zorder=4)
        pts[key] = m
    for key in ["random", "colvar", "depth", "opt_ctx"]:
        m = np.mean([res[s][key] for s in sc], 0)
        if m[0] < 21.6: continue                       # random is far outside (21.58 / 0.361): mentioned in the title
        ax.scatter(m[2], m[0], marker="x", color=COL[key], s=60, zorder=4); pts[key] = m
    for a_, b_ in [("reinforce", "reinforce_loc"), ("ppo", "ppo_loc"), ("grpo", "lgrpo"), ("lgrpo", "lgrpo_lp"), ("ppo_loc", "ppo_loclp")]:
        if a_ in pts and b_ in pts:
            ax.annotate("", xy=(pts[b_][2], pts[b_][0]), xytext=(pts[a_][2], pts[a_][0]),
                        arrowprops=dict(arrowstyle="->", color="#9aa3ad", lw=1.1, shrinkA=7, shrinkB=7), zorder=2)
    lab = dict(NAME, colvar="colvar 규칙", depth="거리 규칙", opt_ctx="장면별 최적화 (렌더 150회)")
    off = {"reinforce": (8, -16), "ppo": (6, -16), "grpo": (-8, 8), "reinforce_loc": (8, -14), "ppo_loc": (6, 4),
           "lgrpo": (-8, 8), "lgrpo_lp": (-6, 10), "ppo_loclp": (-8, -16), "colvar": (6, 4), "depth": (6, 4), "opt_ctx": (-8, 6)}
    for k, m in pts.items():
        dx, dy = off.get(k, (6, 4))
        ax.annotate(lab[k], (m[2], m[0]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color="#2b3440",
                    ha="right" if dx < 0 else "left")
    ax.set_xlabel("LPIPS ↓ (왼쪽일수록 좋음)"); ax.set_ylabel("PSNR (dB, 높을수록 좋음)")
    ax.text(0.99, 0.02, "◆ 블록 보상 (MSE)   ■ 블록 보상 (MSE+LPIPS)   ● 장면 보상   × 규칙·최적화\n화살표 = 보상만 바꾼 변화, 막대 = 시드 95% 신뢰구간"
            "\n(무작위 21.58 dB / 0.361은 범위 밖)", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#4a5566",
            bbox=dict(facecolor="white", edgecolor="none", pad=3))
    ax.set_title("PSNR과 지각 품질(LPIPS)의 trade-off (테스트 %d장면, 가우시안 43.75%%)" % len(sc), loc="left", fontsize=11)
    savefig(fig, "fig10_tradeoff.png")


def fig_block_bias():
    """block_bias.py: one-block flips, change of the 9x9-window error (what the block reward reads) vs change of the
    total image error (what the scene objective sees)."""
    f = os.path.join(R, "block_bias.json")
    if not os.path.exists(f): return
    d = json.load(open(f)); S = d["summary"]
    dT = np.array([x["dT"] for s in d["per_scene"] for x in s["flips"]]); dL = np.array([x["dL"] for s in d["per_scene"] for x in s["flips"]])
    loc = np.array([x["abs_inside"] / x["abs_total"] for s in d["per_scene"] for x in s["flips"] if x["abs_total"] > 0])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    lim = np.percentile(np.abs(np.r_[dT, dL]), 99.5) * 1.1; th = lim * 1e-3
    ax[0].plot([-lim, lim], [-lim, lim], color="#9aa3ad", lw=1, ls="--", zorder=1)
    ax[0].scatter(dL, dT, s=7, color="#0072B2", alpha=0.35, linewidths=0, zorder=2)
    ax[0].set_xscale("symlog", linthresh=th); ax[0].set_yscale("symlog", linthresh=th)
    ax[0].set_xlim(-lim, lim); ax[0].set_ylim(-lim, lim)
    from matplotlib.ticker import FuncFormatter, SymmetricalLogLocator
    fmt = FuncFormatter(lambda v, _: "0" if v == 0 else ("-" if v < 0 else "") + "1e%d" % round(np.log10(abs(v))))
    for axis in (ax[0].xaxis, ax[0].yaxis):
        axis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=th)); axis.set_major_formatter(fmt)
    ax[0].set_xlabel("블록 보상이 읽는 변화 (블록의 9×9 창 안 오차)"); ax[0].set_ylabel("실제 변화 (이미지 전체 오차)")
    ax[0].set_title("블록 하나를 뒤집었을 때 (%d회): 부호 일치 %.1f%%, 상관 %.2f" % (S["n_flips"], 100 * S["sign_agree"], S["corr"]),
                    loc="left", fontsize=10.5)
    ax[1].hist(loc, bins=np.linspace(0, 1, 21), color="#0072B2", edgecolor="white")
    ax[1].set_yscale("log"); ax[1].set_xlabel("오차 변화 중 9×9 창 안에 든 비율"); ax[1].set_ylabel("블록 수 (로그)")
    ax[1].set_title("국소성: 중앙값 %.2f, 평균 %.3f" % (S["locality_median"], S["locality_mean"]), loc="left", fontsize=10.5)
    fig.suptitle("블록 보상의 편향 측정 (학습 장면 %d개, 정책이 샘플한 계획에서 블록 하나씩 뒤집어 렌더, 점선 = 완전 일치)" % S["n_scenes"],
                 x=0.01, y=1.03, ha="left", fontsize=11.5)
    savefig(fig, "fig11_block_bias.png")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no_gpu", action="store_true"); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    fig_curves(); fig_hparam(); fig_final(); fig_2x2(); fig_budget(); fig_tradeoff(); fig_block_bias(); fig_ppo_hparam(); fig_dtu()
    fr = None
    if not a.no_gpu:
        fr = gpu_figs()
    else:
        for d in (OUT,):
            if os.path.exists(os.path.join(d, "fig2_fraction.json")):
                fr = json.load(open(os.path.join(d, "fig2_fraction.json"))); break
    fig_hack(fr)
    print("figures in", OUT, "| merge fraction:", fr)


if __name__ == "__main__":
    main()
