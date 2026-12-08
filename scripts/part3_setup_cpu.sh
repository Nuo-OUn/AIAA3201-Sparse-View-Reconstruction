#!/usr/bin/env bash
# Isolated CPU preparation; never allocates a GPU or modifies envs/part1.
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$PROJECT/.cache/pip"
export HF_HOME="$PROJECT/.cache/huggingface"
export CUDA_VISIBLE_DEVICES=""
mkdir -p envs logs
if [[ ! -x envs/geoquery/bin/python ]]; then
  envs/part1/bin/python -m venv envs/geoquery
fi
PYTHON="$PROJECT/envs/geoquery/bin/python"
"$PYTHON" -m pip install 'pip<26' setuptools wheel
"$PYTHON" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://pypi.tuna.tsinghua.edu.cn/simple
"$PYTHON" -m pip install -r configs/requirements-part3.txt
"$PYTHON" scripts/part3_assets.py --fetch-vendor "$@"
"$PYTHON" -m pip freeze > logs/requirements-part3-resolved.txt
"$PYTHON" - <<'PY'
import sys
from pathlib import Path
import torch, torchvision, cupy, diffusers, transformers, peft
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(Path('vendor/geoquery/src').resolve()))
import model, geometry_utils, geoquery_unet
from p4.common import atomic_json
atomic_json(Path('logs/part3_environment_ready.json'), {
  'status':'cpu_imports_ready', 'python':sys.version, 'torch':torch.__version__,
  'torchvision':torchvision.__version__, 'cupy':cupy.__version__,
  'diffusers':diffusers.__version__, 'cuda_runtime':torch.version.cuda, 'gpu_execution_validated':False})
PY
