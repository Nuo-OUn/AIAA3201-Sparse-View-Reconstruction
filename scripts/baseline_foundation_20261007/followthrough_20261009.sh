#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Compute allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
case "$1" in
  gs_prepare)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_followthrough_20261009.py prepare ;;
  gs_short)
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_followthrough_20261009.py short ;;
  *) exit 2 ;;
esac
