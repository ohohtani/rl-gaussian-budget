# -*- coding: utf-8 -*-
"""What did the policies learn?  On the 40 test scenes (m=0.75, exact top-k), fraction of blocks KEPT (not merged)
per tercile of (a) colour spread, (b) depth (distance from the context camera, per view), (c) relative depth spread
(top 10% = depth edges).  Uniform keeping would give 0.25 everywhere.
    python analyze_masks.py   -> runs/mask_analysis.json + printed table + figs/fig7_keep.png
"""
import json, os
import numpy as np, torch
import common as C, merge as M, grpo as Gp

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "runs")
POL = {"GRPO (장면 보상)": "grpo_m0.75_s0_fix_plain", "블록 보상 GRPO": "lgrpo_m0.75_s0_fix",
       "PPO": "ppo_m0.75_s0_alg", "PPO + 블록 보상": "ppo_m0.75_s0_loc",
       "REINFORCE": "reinforce_m0.75_s0_alg", "REINFORCE + 블록 보상": "reinforce_m0.75_s0_loc"}


def main():
    import sys
    if "--plot_only" in sys.argv:
        out = json.load(open(os.path.join(R, "mask_analysis.json"), encoding="utf-8"))
        return plot(out, os.path.join(HERE, "figs", "fig7_keep.png"))
    torch.manual_seed(0); Gp.Policy.KAPPA = 2.0
    cfg = C.load_cfg(); enc, dec = C.load_model(cfg)
    pols = {}
    for k, n in POL.items():
        p = Gp.Policy().cuda(); p.load_state_dict(torch.load(os.path.join(R, n + ".pt"), map_location="cuda")); p.eval(); pols[k] = p
    names = ["colvar 규칙"] + list(pols)
    acc = {n: {"colour": [], "depth": [], "edge": []} for n in names}
    for i, ex in enumerate(C.iterate(cfg)):
        if i >= 40: break
        b = C.to_batch(ex); ctx = b["context"]
        with torch.no_grad():
            g = enc(ctx, 0, deterministic=False)
            f, orig, mer = M.block_features(g, ctx["image"])
            v = ctx["image"].shape[1]
            mu = g.means[0].reshape(v, 256, 256, 3); cam = ctx["extrinsics"][0][:, :3, 3]
            dpix = (mu - cam[:, None, None]).norm(dim=-1).reshape(v, 128, 2, 128, 2)   # distance from the block's own camera
            d = dpix.mean((2, 4)).reshape(-1)                                       # block order = merge.blockify
            rel_spread = (dpix.std((2, 4)) / dpix.mean((2, 4)).clamp_min(1e-6)).reshape(-1)   # camera-relative depth spread
            dq = torch.cat([torch.bucketize(d[j * 16384:(j + 1) * 16384], d[j * 16384:(j + 1) * 16384].quantile(torch.tensor([1 / 3, 2 / 3], device="cuda"))) for j in range(v)])
            cq = torch.bucketize(f[:, 0], f[:, 0].quantile(torch.tensor([1 / 3, 2 / 3], device="cuda")))
            edge = rel_spread > rel_spread.quantile(0.9)   # camera-relative (an earlier version used the distance from the world origin)
            maps = Gp.block_maps(g, ctx)
            scores = {"colvar 규칙": -f[:, 0]}
            for k, p in pols.items(): scores[k] = p(maps)
            for n, s in scores.items():
                keep = ~Gp.topk_mask(s, 0.75)                                  # kept = not merged
                acc[n]["colour"].append([keep[cq == t].float().mean().item() for t in range(3)])
                acc[n]["depth"].append([keep[dq == t].float().mean().item() for t in range(3)])
                acc[n]["edge"].append([keep[edge].float().mean().item(), keep[~edge].float().mean().item()])
        print(i, flush=True)
    out = {n: {k: np.mean(v, 0).tolist() for k, v in a.items()} for n, a in acc.items()}
    json.dump(out, open(os.path.join(R, "mask_analysis.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nkept fraction (uniform = 0.25), 40 test scenes")
    print("%-18s %-26s %-26s %s" % ("", "colour spread lo/mid/hi", "depth near/mid/far", "depth-edge top10% / rest"))
    for n, a in out.items():
        print("%-18s %-26s %-26s %s" % (n, " / ".join("%.3f" % x for x in a["colour"]), " / ".join("%.3f" % x for x in a["depth"]),
                                        " / ".join("%.3f" % x for x in a["edge"])))
    plot(out, os.path.join(HERE, "figs", "fig7_keep.png"))


def plot(out, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
    COL = {"colvar 규칙": "#D55E00", "GRPO (장면 보상)": "#56B4E9", "블록 보상 GRPO": "#0072B2",
           "PPO": "#E69F00", "PPO + 블록 보상": "#9E6A00", "REINFORCE": "#CC79A7", "REINFORCE + 블록 보상": "#8B3A73"}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [("colour", ["단색", "중간", "무늬 많음"], "색 변화량별"), ("depth", ["가까움", "중간", "멂"], "거리별 (뷰마다 3등분)"),
              ("edge", ["깊이 경계\n(상위 10%)", "나머지"], "깊이 경계 여부")]
    w = 0.8 / len(out)
    for i, (k, labs, t) in enumerate(panels):
        for j, (n, a) in enumerate(out.items()):
            x = np.arange(len(labs)) + (j - (len(out) - 1) / 2) * w
            ax[i].bar(x, a[k], width=w * 0.92, color=COL[n], label=n)
        ax[i].axhline(0.25, color="#555", ls=":", lw=1); ax[i].set_xticks(range(len(labs))); ax[i].set_xticklabels(labs)
        ax[i].set_title(t, loc="left"); ax[i].set_ylim(0, 0.8)
    ax[0].set_ylabel("남긴(합치지 않은) 블록 비율")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("정책이 어떤 블록을 남기나 (테스트 장면 40개, 점선 = 무작위로 남길 때 25%, 학습 정책은 시드 0)", x=0.01, y=1.04, ha="left", fontsize=12)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    main()
