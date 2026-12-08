#!/usr/bin/env bash
# Standalone official i3dgs environment. CPU setup only; never invokes sbatch.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
export CUDA_VISIBLE_DEVICES=""
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$PROJECT/.cache/pip"
export HF_HOME="$PROJECT/.cache/huggingface"
export TORCH_HOME="$PROJECT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/part2/torch_extensions"
export TORCH_CUDA_ARCH_LIST=8.6
export CUDA_ARCHITECTURES=86
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-2}"
mkdir -p "$PROJECT/envs" "$PROJECT/logs" "$TORCH_EXTENSIONS_DIR"
CONDA_EXE="${CONDA_EXE:-/hpc2hdd/home/hyan904/miniconda3/bin/conda}"
PYTHON="$PROJECT/envs/part2/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  if [[ ! -x "$CONDA_EXE" ]]; then
    echo 'Set CONDA_EXE to a working conda executable; an independent Python 3.12 environment is required.' >&2
    exit 2
  fi
  "$CONDA_EXE" create --prefix "$PROJECT/envs/part2" --override-channels -c conda-forge -y python=3.12 pip
fi
if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
  "$CONDA_EXE" install --prefix "$PROJECT/envs/part2" --override-channels -c conda-forge -y python=3.12 pip
fi
export CUDA_HOME="${PART2_CUDA_HOME:-/hpc2ssd/softwares/cuda/cuda-11.8}"
export PATH="$CUDA_HOME/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH=""
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,12), "i3dgs requires its independent Python 3.12 environment"'
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 11.8' || { echo 'Pinned setup requires CUDA 11.8 compiler. Do not compile with the Part 1 CUDA 12.4 environment.' >&2; exit 2; }
"$PYTHON" -m pip install --upgrade 'pip<26' setuptools wheel hatchling hatch-vcs ninja
"$PYTHON" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
"$PYTHON" -m pip install --no-deps 'https://download.pytorch.org/whl/cu118/xformers-0.0.31-cp39-abi3-manylinux_2_28_x86_64.whl#sha256=79a208babff2715d9304f4ec5c33441b70a4052ef8aa75ee34fb5e7d4d7a39a5'
"$PYTHON" -m pip install numpy==1.26.4 Pillow==11.1.0 meshio==5.3.5 tqdm==4.67.1 opencv-python==4.11.0.86 lpips==0.1.4 addict==2.4.0 kornia==0.8.0 joblib==1.5.0 timm==1.0.15 huggingface-hub==0.36.0 safetensors==0.5.3 cupy-cuda11x==13.4.1
"$PYTHON" scripts/part2_assets.py sources
# DA3's unconstrained xformers dependency otherwise upgrades Torch. Freeze the
# tested official Torch line for the entire dependency solve and fail on conflict.
cat > logs/part2_install_constraints.txt <<'EOF'
torch==2.7.1
torchvision==0.22.1
numpy==1.26.4
xformers==0.0.31
EOF
"$PYTHON" -m pip install --no-build-isolation -c logs/part2_install_constraints.txt vendor/part2-da3 vendor/part2-graphdecoviewer vendor/part2-fused-ssim vendor/i3dgs/submodules/diff-gaussian-rasterization vendor/i3dgs/submodules/simple-knn
"$PYTHON" -m pip check
"$PYTHON" -m xformers.info > logs/part2_xformers_build.txt
"$PYTHON" -m pip freeze > logs/part2_requirements_resolved.txt
"$PYTHON" scripts/part2_assets.py environment-receipt
echo 'CPU environment prepared. Pinned weights and allocated A40 GPU smoke validation remain separate gates.'
