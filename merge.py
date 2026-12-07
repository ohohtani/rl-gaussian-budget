# -*- coding: utf-8 -*-
"""The merge operator.  MVSplat gives one Gaussian per pixel; for every 2x2 pixel block of every context view we either
keep its 4 Gaussians or merge them into 1: the block's top-left Gaussian with its covariance x4 (std x2), so that it
covers the 2x2 footprint.  (Moment matching was tried first and smeared depth edges: all-merged 16.6 dB vs 21.9 dB.)

Budget m = fraction of blocks merged.  Gaussians left = 4*Nb*(1 - 0.75*m): m=0.75 -> 44%, m=1 -> 25%.
Block order everywhere (merge masks, policy logits, features) = [view][row][col] of the 128x128 block grid.
"""
import torch
import common as C

H = W = 256


def blockify(x, v=2):
    """(v*H*W, ...) pixel-ordered [view][row][col] -> (v*H/2*W/2, 4, ...): the 4 pixels of each block"""
    s = x.shape[1:]
    x = x.reshape(v, H // 2, 2, W // 2, 2, *s).movedim(3, 2)          # v, h2, w2, 2, 2, ...
    return x.reshape(v * (H // 2) * (W // 2), 4, *s)


def merged_all(g):
    """per-block originals (4 Gaussians) and the merged Gaussian of every block"""
    mu = blockify(g.means[0]); cov = blockify(g.covariances[0]); sh = blockify(g.harmonics[0]); op = blockify(g.opacities[0])
    mu_m, cov_m, sh_m, op_m = mu[:, 0], cov[:, 0] * 4.0, sh[:, 0], op[:, 0]
    return (mu, cov, sh, op), (mu_m, cov_m, sh_m, op_m)


def assemble(orig, mer, merge_mask):
    """merge_mask (Nb,) bool, True = merge -> the Gaussians of the merged scene"""
    mu, cov, sh, op = orig; mu_m, cov_m, sh_m, op_m = mer
    k = ~merge_mask
    return C.Gaussians(torch.cat([mu[k].reshape(-1, 3), mu_m[merge_mask]])[None],
                       torch.cat([cov[k].reshape(-1, 3, 3), cov_m[merge_mask]])[None],
                       torch.cat([sh[k].reshape(-1, *sh.shape[2:]), sh_m[merge_mask]])[None],
                       torch.cat([op[k].reshape(-1), op_m[merge_mask]])[None])


def block_features(g, ctx_img):
    """(Nb, 1) colour spread of each block in the context image (the 'colvar' rule merges the lowest first),
    plus the originals and merged Gaussians of merged_all"""
    orig, mer = merged_all(g)
    col = blockify(ctx_img[0].permute(0, 2, 3, 1).reshape(-1, 3))       # Nb,4,3
    return col.var(1).sum(-1).sqrt()[:, None], orig, mer
