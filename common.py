# -*- coding: utf-8 -*-
"""Shared helpers: load the pretrained MVSplat (RE10K) model and the RE10K chunks through the MVSplat authors' own
config/dataset code (cloned into ./mvsplat by setup_*), render, and compute PSNR / SSIM / LPIPS with their metrics."""
import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MVS = os.path.join(HERE, "mvsplat")
DATA = os.path.join(HERE, "data", "re10k").replace("\\", "/")
sys.path.insert(0, MVS)

from hydra import compose, initialize_config_dir  # noqa: E402
from src.config import load_typed_root_config  # noqa: E402
from src.global_cfg import set_cfg  # noqa: E402
from src.dataset import get_dataset  # noqa: E402
from src.model.encoder import get_encoder  # noqa: E402
from src.model.decoder import get_decoder  # noqa: E402
from src.model import types as _types  # noqa: E402
Gaussians = _types.Gaussians  # re-exported: merge.py, headroom2.py, test_core.py use C.Gaussians
from src.evaluation.metrics import compute_psnr, compute_ssim, compute_lpips  # noqa: E402


def load_cfg(extra=(), sampler="evaluation"):
    """MVSplat's re10k experiment config.  sampler='evaluation': the official evaluation index (fixed context/target
    views per test scene); sampler='bounded': MVSplat's training view sampler."""
    idx = os.path.join(MVS, "assets", "evaluation_index_re10k.json").replace("\\", "/")
    vs = (["dataset/view_sampler=evaluation", "dataset.view_sampler.index_path=" + idx] if sampler == "evaluation"
          else ["dataset/view_sampler=" + sampler])
    ov = ["+experiment=re10k", "mode=test"] + vs + ["dataset.roots=[" + DATA + "]",
          "test.compute_scores=true", "wandb.mode=disabled"] + list(extra)
    with initialize_config_dir(config_dir=os.path.join(MVS, "config"), version_base=None):
        cd = compose("main", overrides=ov)
    set_cfg(cd)
    return load_typed_root_config(cd)


def load_model(cfg, dev="cuda"):
    """frozen MVSplat encoder + decoder from checkpoints/re10k.ckpt"""
    enc, _ = get_encoder(cfg.model.encoder)
    dec = get_decoder(cfg.model.decoder, cfg.dataset)
    sd = torch.load(os.path.join(HERE, "checkpoints", "re10k.ckpt"), map_location="cpu", weights_only=False)["state_dict"]
    enc.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
    dec.load_state_dict({k[8:]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=False)   # decoder has no weights
    return enc.to(dev).eval(), dec.to(dev).eval()


def to_batch(ex, dev="cuda"):
    out = {}
    for part in ("context", "target"):
        out[part] = {k: (v[None].to(dev) if torch.is_tensor(v) else v) for k, v in ex[part].items()}
    out["scene"] = [ex["scene"]]
    return out


def iterate(cfg, stage="test"):
    """examples in MVSplat's order: test = evaluation index order; train = shuffled with torch's RNG"""
    for ex in get_dataset(cfg.dataset, stage, None):
        yield ex


def render(dec, g, tgt, shape=(256, 256)):
    """(views, 3, H, W) renders of Gaussians g in the target cameras"""
    return dec.forward(g, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], shape).color[0]


def metrics(pred, gt):
    """(PSNR, SSIM, LPIPS) averaged over the target views, with MVSplat's metric code"""
    pred = pred.clamp(0, 1)
    return (compute_psnr(gt, pred).mean().item(), compute_ssim(gt, pred).mean().item(),
            compute_lpips(gt, pred).mean().item())
