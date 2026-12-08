#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
if [[ "${1:-}" == "generate" ]]; then
  shift
  exec "$PROJECT/envs/geoquery/bin/python" -m p4.part3 generate "$@"
fi
exec "$PYTHON" -m p4.part3 "$@"
