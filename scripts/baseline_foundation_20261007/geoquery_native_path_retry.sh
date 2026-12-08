#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions/geoquery_native_8439c4f_v1"
export HF_HUB_CACHE="$PROJECT/.cache/huggingface_geoquery_native_probe/hub"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
export PATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1/bin:$PROJECT/envs/geoquery/bin:$PATH"
if [[ "${1:-}" == "cpu" ]]; then
  exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_path_check.py
fi
exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_probe.py native --output native_probe_path_fixed_v2
