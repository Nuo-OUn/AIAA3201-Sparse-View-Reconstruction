#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "${1:-}" in
  cpu) exec "$PYTHON" -B -u scripts/baseline_foundation_20261007/gs_room_outlier_geometry_20261010.py cpu ;;
  gpu) exec "$PYTHON" -B -u scripts/baseline_foundation_20261007/gs_room_outlier_render_20261010.py ;;
  *) exit 2 ;;
esac
