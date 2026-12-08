#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?CPU allocation required}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PIP_NO_INDEX=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions/geoquery_native_8439c4f_v1"
export TMPDIR="$PROJECT/.cache/tmp/geoquery_native_8439c4f_v1"
mkdir -p "$TMPDIR"
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
export PATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1/bin:$PROJECT/envs/geoquery/bin:$PATH"
exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_install.py
