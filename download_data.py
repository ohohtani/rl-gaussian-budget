# -*- coding: utf-8 -*-
"""Download everything this project needs that is not in the repository (standard library only).
    python download_data.py                 # MVSplat checkpoint + RE10K test chunks 0-9 + train chunks 0-29 (~4 GB)
    python download_data.py --test_only     # checkpoint + test chunks only (enough for evaluation, ~1 GB)
Sources (public Hugging Face mirrors):
  checkpoints/re10k.ckpt   <- huggingface.co/dylanebert/mvsplat           (MVSplat authors' RE10K checkpoint)
  data/re10k/{train,test}  <- huggingface.co/datasets/lhmd/re10k_torch    (RE10K in MVSplat's .torch chunk format)
Files that already exist are skipped, so the script can be re-run after an interruption (a file is first written to
<name>.part and renamed when complete).  Every file is then checked against data_sha256.txt, the SHA-256 of the files
the reported results were computed from; a mismatch stops with an error (delete that file and run again).
    python download_data.py --verify_only   # only check the files already on disk
"""
import argparse, hashlib, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = "https://huggingface.co/dylanebert/mvsplat/resolve/main/re10k.ckpt"
BASE = "https://huggingface.co/datasets/lhmd/re10k_torch/resolve/main"


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("download", os.path.relpath(path, HERE), flush=True)
    tmp = path + ".part"
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, tmp); os.replace(tmp, path); return
        except Exception as e:                      # retry transient network errors
            print("  retry", attempt + 1, e, file=sys.stderr)
    raise RuntimeError("could not download " + url)


def verify(paths):
    want = {}
    for ln in open(os.path.join(HERE, "data_sha256.txt"), encoding="utf-8"):
        if ln.strip() and not ln.startswith("#"):
            h, p = ln.split(None, 1); want[p.strip()] = h
    bad, unknown = [], []
    for p in paths:
        rel = os.path.relpath(p, HERE).replace(os.sep, "/")
        if rel not in want:
            unknown.append(rel); continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        if h.hexdigest() != want[rel]:
            bad.append(rel)
    if bad:
        raise SystemExit("SHA-256 mismatch (delete these files and run again): " + " ".join(bad))
    if unknown:                       # not one of the files the results were computed from: cannot be verified
        raise SystemExit("no reference SHA-256 in data_sha256.txt for: " + " ".join(unknown))
    print("verified %d files against data_sha256.txt" % (len(paths) - len(unknown)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test_only", action="store_true")
    ap.add_argument("--n_test", type=int, default=10); ap.add_argument("--n_train", type=int, default=30)
    ap.add_argument("--verify_only", action="store_true", help="do not download, only check the files on disk")
    a = ap.parse_args()
    todo = [(CKPT, os.path.join(HERE, "checkpoints", "re10k.ckpt"))]
    for split, n in [("test", a.n_test)] + ([] if a.test_only else [("train", a.n_train)]):
        d = os.path.join(HERE, "data", "re10k", split)
        todo.append(("%s/%s/index.json" % (BASE, split), os.path.join(d, "index.json")))
        todo += [("%s/%s/%06d.torch" % (BASE, split, i), os.path.join(d, "%06d.torch" % i)) for i in range(n)]
    if not a.verify_only:
        for url, path in todo:
            get(url, path)
    verify([p for _, p in todo])
    print("done")


if __name__ == "__main__":
    main()
