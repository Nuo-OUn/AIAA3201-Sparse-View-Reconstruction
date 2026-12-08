#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?CPU allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions/geoquery_native_8439c4f_v1"
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
"$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_finalize.py
exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_depth_contract.py
