#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec "$PYTHON" -B -u scripts/baseline_foundation_20261007/gs_room_outlier_scope_20261011.py gpu
