#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
exec "$PROJECT/envs/geoquery/bin/python" -B "$PROJECT/scripts/baseline_foundation_20261007/geoquery_repeat.py" "$@"
