# -*- coding: utf-8 -*-
"""Build MVSplat's DTU test set (cross-dataset evaluation) from the official DTU files, without the MVSNet archive.
MVSplat's own converter (mvsplat/src/scripts/convert_dtu.py) reads the MVSNet 'dtu_training' release:
640x512 images and Cameras/train/*_cam.txt.  Those are derived from the official DTU calibration as follows, and
this script repeats that derivation from what is on disk here:
  images   : Rectified rect_XXX_3_r5000.png (1600x1200, light 3) -> resize to 800x600 -> centre crop 640x512
  cameras  : Calibration/cal18/pos_XXX.txt (3x4 projection for 1600x1200) -> K, R, t; K follows the resize and crop;
             world units: millimetres / 200 (MVSplat's scale_factor), so near 2.125 / far 4.525 as in config dtu.yaml
  format   : the chunk format of convert_dtu.py (normalised fx, fy, cx, cy, 0, 0, w2c 3x4; images as PNG bytes),
             with its normalisation fx/(2 cx), cx = cy = 0.5 (--exact_k: true 640x512 normalisation instead).
             Check: unmerged MVSplat (re10k.ckpt) gives 13.99 / 0.478 / 0.384 on 15 scans; paper 13.94 / 0.473 / 0.385
Scans: the 16 test scans of MVSplat's DTU evaluation index; scans not found are skipped and listed (scan1 was not on
the machine used for the report, so the report has 15 scans = 60 examples; --skip 1 reproduces that set from a full copy).
    python convert_dtu_local.py --rect <Rectified> --calib <Calibration/cal18> [--skip 1]     -> data/dtu/test/
"""
import argparse, io, json, os
import cv2, numpy as np, torch
from PIL import Image

SCANS = [1, 8, 21, 30, 31, 34, 38, 40, 41, 45, 55, 63, 82, 103, 110, 114]
SCALE = 1.0 / 200


def camera(pos_file):
    P = np.loadtxt(pos_file)
    K, R, c, *_ = cv2.decomposeProjectionMatrix(P)
    K = K / K[2, 2]; c = (c[:3] / c[3]).reshape(3)
    K[:2] *= 0.5                          # 1600x1200 -> 800x600
    K[0, 2] -= 80; K[1, 2] -= 44          # centre crop 640x512
    w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = -R @ c * SCALE
    return K, w2c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rect", required=True, help="folder holding one folder per scan: scanN, scanN_train or scanN/input")
    ap.add_argument("--calib", required=True, help="the official Calibration/cal18 folder (pos_001.txt ... pos_049.txt)")
    ap.add_argument("--exact_k", action="store_true",
                    help="normalise K by the true 640x512 size; default = convert_dtu.py's convention (fx/(2cx), cx=cy=0.5)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dtu"))
    ap.add_argument("--skip", type=int, nargs="*", default=[], help="scan numbers to leave out (the report: --skip 1)")
    a = ap.parse_args()
    cams = [camera(os.path.join(a.calib, "pos_%03d.txt" % (i + 1))) for i in range(49)]
    W, H = 640, 512
    rows = []
    for K, w2c in cams:
        if a.exact_k:
            k4 = [K[0, 0] / W, K[1, 1] / H, K[0, 2] / W, K[1, 2] / H]
        else:                             # convert_dtu.py: w = 2 cx, h = 2 cy, principal point forced to the centre
            k4 = [K[0, 0] / (2 * K[0, 2]), K[1, 1] / (2 * K[1, 2]), 0.5, 0.5]
        rows.append(k4 + [0.0, 0.0] + w2c[:3].reshape(-1).tolist())
    cameras = torch.tensor(np.array(rows), dtype=torch.float32)
    chunk, index, missing = [], {}, []
    for s in [s for s in SCANS if s not in a.skip]:
        cand = [os.path.join(a.rect, "scan%d" % s, "input"), os.path.join(a.rect, "scan%d_train" % s), os.path.join(a.rect, "scan%d" % s)]
        d = next((c for c in cand if os.path.exists(os.path.join(c, "rect_001_3_r5000.png"))), None)
        if d is None:
            missing.append(s); continue
        imgs = []
        for i in range(49):
            im = Image.open(os.path.join(d, "rect_%03d_3_r5000.png" % (i + 1))).convert("RGB")
            assert im.size == (1600, 1200), im.size
            im = im.resize((800, 600), Image.BILINEAR).crop((80, 44, 720, 556))
            buf = io.BytesIO(); im.save(buf, format="PNG")
            imgs.append(torch.tensor(np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()))
        key = "scan%d_train" % s
        chunk.append(dict(key=key, url="", timestamps=torch.arange(49), cameras=cameras.clone(), images=imgs))
        index[key] = "000000.torch"
        print(key, flush=True)
    os.makedirs(os.path.join(a.out, "test"), exist_ok=True)
    torch.save(chunk, os.path.join(a.out, "test", "000000.torch"))
    json.dump(index, open(os.path.join(a.out, "test", "index.json"), "w"), indent=1)
    print("scans:", len(chunk), "| missing:", missing)


if __name__ == "__main__":
    main()
