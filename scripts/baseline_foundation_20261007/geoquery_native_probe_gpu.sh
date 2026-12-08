#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
timeout --signal=TERM --kill-after=15s 75s bash scripts/part2_run.sh -B scripts/baseline_foundation_20261007/geoquery_native_probe.py depth
source scripts/runtime.sh
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions/geoquery_native_8439c4f_v1"
export HF_HUB_CACHE="$PROJECT/.cache/huggingface_geoquery_native_probe/hub"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
exec timeout --signal=TERM --kill-after=15s 510s "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_probe.py native
