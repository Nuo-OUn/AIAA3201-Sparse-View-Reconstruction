#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Compute allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
case "$1" in
  storage)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/followthrough_storage_20261009.py ;;
  rotation)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_rotation_review_20261009.py ;;
  rng)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_initial_rng_review_20261009.py ;;
  full_prepare)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_full_followthrough_20261009.py prepare ;;
  full_train)
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_full_followthrough_20261009.py train --approved-over30min ;;
  full_eval)
    exec "$PYTHON" -B scripts/baseline_foundation_20261007/gs_room_full_followthrough_20261009.py evaluate ;;
  *) exit 2 ;;
esac
