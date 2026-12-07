# -*- coding: utf-8 -*-
"""Why a single scene reward is a weak learning signal (report 3.2): measured on TRAINING scenes, never test scenes.
For each of the first n training scenes (same bounded sampler as grpo.py, m=0.75), sample G=8 Bernoulli masks from a
policy and render each one, as one training step does.  Reports, per policy:
  within-group std of the scene PSNR   = how much the scene reward can tell the 8 samples apart
  between-scene std of the group mean  = scene difficulty, which an all-scene (EMA) baseline must absorb
  blocks that differ between 2 samples = how many decisions share that one reward difference
    python reward_snr.py [--n 10] [--policy runs/lgrpo_m0.75_s0_fix.pt]   -> runs/reward_snr.json
"""
import argparse, json, os
import numpy as np, torch
import common as C, merge as M, grpo as Gp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--m", type=float, default=0.75)
    ap.add_argument("--policy", default=os.path.join("runs", "lgrpo_m0.75_s0_fix.pt"))
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); Gp.Policy.KAPPA = 2.0
    cfg = C.load_cfg(sampler="bounded", extra=["dataset.view_sampler.warm_up_steps=0",
                                           "dataset.view_sampler.initial_min_distance_between_context_views=45",
                                           "dataset.view_sampler.initial_max_distance_between_context_views=192"])
    enc, dec = C.load_model(cfg)
    pols = {"untrained (seed 0 init)": Gp.Policy().cuda().eval()}
    tr = Gp.Policy().cuda(); tr.load_state_dict(torch.load(a.policy, map_location="cuda")); pols["trained (" + os.path.basename(a.policy) + ")"] = tr.eval()
    out = {k: [] for k in pols}
    for i, ex in enumerate(C.iterate(cfg, "train")):
        if i >= a.n: break
        b = C.to_batch(ex); tgt = b["target"]; gt = tgt["image"][0]
        with torch.no_grad():
            g = enc(b["context"], 0, deterministic=False)
            _, orig, mer = M.block_features(g, b["context"]["image"])
            maps = Gp.block_maps(g, b["context"])
            for k, pol in pols.items():
                l = pol(maps); p = torch.sigmoid(l + Gp.shift_for(l, a.m))
                masks = torch.rand(a.G, l.numel(), device="cuda") < p
                r = torch.stack([Gp.psnr(C.render(dec, M.assemble(orig, mer, mk), tgt), gt) for mk in masks])
                diff = (masks[0] != masks[1]).sum().item()
                out[k].append(dict(scene=b["scene"][0], psnr=r.tolist(), within_std=r.std().item(), differ_blocks=diff,
                                   n_blocks=l.numel()))
        print(i, b["scene"][0], {k: "%.3f" % v[-1]["within_std"] for k, v in out.items()}, flush=True)
    summ = {}
    for k, v in out.items():
        summ[k] = dict(within_group_std_median=float(np.median([x["within_std"] for x in v])),
                       within_group_std_mean=float(np.mean([x["within_std"] for x in v])),
                       between_scene_std=float(np.std([np.mean(x["psnr"]) for x in v], ddof=1)),
                       differ_blocks_mean=float(np.mean([x["differ_blocks"] for x in v])), n_blocks=v[0]["n_blocks"])
        print("%-40s within-group std median %.3f dB | between-scene std %.2f dB | blocks differing between 2 samples %.0f / %d"
              % (k, summ[k]["within_group_std_median"], summ[k]["between_scene_std"], summ[k]["differ_blocks_mean"], summ[k]["n_blocks"]))
    json.dump(dict(args=vars(a), summary=summ, per_scene=out), open(os.path.join(C.HERE, "runs", "reward_snr.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
