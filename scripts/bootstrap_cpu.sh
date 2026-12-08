#!/usr/bin/env bash
# CPU-only environment and extension compilation. No GPU reservation required.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
export CUDA_HOME=/hpc2ssd/softwares/cuda/cuda-12.4
export PATH="$CUDA_HOME/bin:/usr/bin:$PATH"
export LD_LIBRARY_PATH=""
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$PROJECT/.cache/pip"
export HF_HOME="$PROJECT/.cache/huggingface"
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions"
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$MAX_JOBS"
mkdir -p "$PROJECT/envs" "$PROJECT/logs" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_EXTENSIONS_DIR"
PYTHON="$PROJECT/envs/part1/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  /hpc2hdd/home/hyan904/.conda/envs/hyan/bin/python -m venv "$PROJECT/envs/part1"
fi
"$PYTHON" -m pip install --upgrade 'pip<26' setuptools wheel
"$PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://pypi.tuna.tsinghua.edu.cn/simple
"$PYTHON" -m pip install -r configs/requirements-part1.txt
"$PYTHON" scripts/fetch_vendor.py
"$PYTHON" -m pip install --no-build-isolation vendor/gaussian-splatting/submodules/diff-gaussian-rasterization
"$PYTHON" -m pip install --no-build-isolation vendor/gaussian-splatting/submodules/simple-knn
"$PYTHON" -m pip freeze > logs/requirements-resolved.txt
"$PYTHON" - <<'PY'
import json,sys,torch,torchvision,pycolmap
from pathlib import Path
import diff_gaussian_rasterization,simple_knn
sys.path.insert(0,str(Path.cwd()))
from p4.common import atomic_json
atomic_json(Path('logs/environment_ready.json'), {
 'status':'cpu_imports_and_cuda_extensions_ready', 'python':sys.version,
 'torch':torch.__version__, 'torchvision':torchvision.__version__,
 'cuda_runtime':torch.version.cuda,'pycolmap':pycolmap.__version__,
 'gpu_execution_validated':False})
print('Environment ready; GPU smoke remains required.',flush=True)
PY
