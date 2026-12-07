# -*- coding: utf-8 -*-
"""Write runs/eval_ids.json: the exact evaluation sets every table must cover, read from the data itself.
  re10k130 : the RE10K test scenes of MVSplat's evaluation index that are in the downloaded test chunks, in loader order
  old40    : the first 40 of them = the scenes grpo.evaluate uses during training (n_eval=40), i.e. the development set
  dtu60    : the DTU examples (15 scans x 4) of MVSplat's DTU evaluation index, as converted by convert_dtu_local.py
The index files' SHA-256 are recorded with the lists.  --check compares the data on disk with an existing file.
    python make_eval_ids.py [--check]
"""
import argparse, json, os, sys
import common as C
from integrity import RUNS, save_json, sha256


def ids(cfg):
    return [ex["scene"] for ex in C.iterate(cfg)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    re10k = ids(C.load_cfg())
    from eval_dtu import load_cfg_dtu
    dtu = ids(load_cfg_dtu())
    new = {"re10k130": re10k, "old40": re10k[:40], "dtu60": dtu,
           "sources": {f: sha256(os.path.join(C.MVS, "assets", f))
                       for f in ("evaluation_index_re10k.json", "evaluation_index_dtu_nctx2.json")}}
    assert len(re10k) == 130 and len(set(re10k)) == 130, len(re10k)
    assert len(dtu) == 60 and len({e.rsplit("_", 2)[0] for e in dtu}) == 15, len(dtu)
    # the development set must be the set every training run evaluated on
    dev = set(json.load(open(os.path.join(RUNS, "lgrpo_m0.75_s0_fix.json")))["test"])
    assert dev == set(new["old40"]), "first 40 scenes differ from the in-training evaluation set"
    p = os.path.join(RUNS, "eval_ids.json")
    if a.check:
        old = json.load(open(p))
        same = all(old[k] == new[k] for k in new)
        print("eval_ids.json matches the data on disk" if same else "eval_ids.json DIFFERS from the data on disk")
        sys.exit(0 if same else 1)
    save_json(new, p); print("wrote", p, {k: len(v) for k, v in new.items()})


if __name__ == "__main__":
    main()
