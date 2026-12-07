#!/usr/bin/env bash
# Linux setup: venv, PyTorch, MVSplat and its modified rasterizer at pinned commits (needs git, nvcc, a C++ compiler).
#   bash setup_linux.sh                    # torch 2.13.0 CUDA wheel cu130
#   TORCH_CUDA=cu126 bash setup_linux.sh   # pick the wheel whose CUDA major matches `nvcc --version` (2.13.0: cu126, cu130)
set -e
cd "$(dirname "$0")"
TORCH_CUDA=${TORCH_CUDA:-cu130}
if [ ! -d mvsplat ]; then
  git clone https://github.com/donydchen/mvsplat.git mvsplat
  git -C mvsplat checkout 01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01
fi
if [ ! -d diff-gaussian-rasterization-modified ]; then
  git clone --recursive https://github.com/dcharatan/diff-gaussian-rasterization-modified.git
  git -C diff-gaussian-rasterization-modified checkout 1250c420ebb945f0dce9945086e22faab9157c92
  git -C diff-gaussian-rasterization-modified submodule update --init --recursive
fi
if command -v uv >/dev/null 2>&1; then
  [ -d .venv ] || uv venv --python 3.12 .venv
  PIP="uv pip install --python .venv/bin/python"
else
  [ -d .venv ] || python3.12 -m venv .venv
  .venv/bin/python -m pip install -U pip
  PIP=".venv/bin/python -m pip install"
fi
# the versions that produced the results (Windows, cu130); Linux wheels of 2.13.0 exist for cu126 and cu130
$PIP torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/$TORCH_CUDA
$PIP -r requirements.txt
$PIP --no-build-isolation ./diff-gaussian-rasterization-modified
.venv/bin/python -c "import torch, diff_gaussian_rasterization; print('OK', torch.__version__, torch.cuda.is_available())"
