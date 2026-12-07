@echo off
rem Windows setup: Python 3.12 venv (uv), PyTorch CUDA 13.0, MVSplat and its modified rasterizer at pinned commits.
rem Needs: uv, git, Visual Studio 2022 Build Tools (C++), CUDA Toolkit 13.x (nvcc).
rem Usage: setup_windows.bat            (run from any folder; everything is installed next to this file)
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "DISTUTILS_USE_SDK=1"
set "TORCH_DONT_CHECK_COMPILER_ABI=1"
rem C++ compiler: use the current "x64 Native Tools" prompt if this is one, otherwise find Visual Studio with vswhere
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VCVARS="
if not defined VCINSTALLDIR if exist "%VSWHERE%" for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCINSTALLDIR if not defined VCVARS (echo Visual Studio C++ build tools not found: install VS 2022 Build Tools with the C++ workload & exit /b 1)
if not defined VCINSTALLDIR call "%VCVARS%" >nul || (echo vcvars64.bat failed & exit /b 1)

if not exist mvsplat (
  git clone https://github.com/donydchen/mvsplat.git mvsplat || exit /b 1
  git -C mvsplat checkout 01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01 || exit /b 1
)
if not exist diff-gaussian-rasterization-modified (
  git clone --recursive https://github.com/dcharatan/diff-gaussian-rasterization-modified.git || exit /b 1
  git -C diff-gaussian-rasterization-modified checkout 1250c420ebb945f0dce9945086e22faab9157c92 || exit /b 1
  git -C diff-gaussian-rasterization-modified submodule update --init --recursive || exit /b 1
)
if not exist .venv uv venv --python 3.12 .venv || exit /b 1
uv pip install --python .venv\Scripts\python.exe torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130 || exit /b 1
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || exit /b 1
uv pip install --python .venv\Scripts\python.exe --no-build-isolation .\diff-gaussian-rasterization-modified || exit /b 1
.venv\Scripts\python.exe -c "import torch, diff_gaussian_rasterization; print('OK', torch.__version__, torch.cuda.is_available())"
