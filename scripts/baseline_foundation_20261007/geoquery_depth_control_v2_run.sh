#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
bash scripts/part2_run.sh -B scripts/baseline_foundation_20261007/geoquery_depth_control_v2.py --mode depth
source scripts/runtime.sh
export CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_depth_control_v2.py --mode generate
