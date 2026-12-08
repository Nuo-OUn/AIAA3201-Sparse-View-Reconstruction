#!/usr/bin/env bash
# CPU supervises; GPUs do not query or submit to Slurm.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Slurm allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
CONTROLLER=scripts/baseline_foundation_20261007/gs_room_debug_cpu_recovery_20261010.py
RUNNER=scripts/baseline_foundation_20261007/gs_room_debug_followthrough_20261010.py
"$PYTHON" -B "$CONTROLLER" verify
case "${1:-}" in
  controller)
    test "$#" -eq 2; test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B "$CONTROLLER" controller --index "$2" ;;
  gpu-segment)
    test "$#" -eq 3
    exec "$PYTHON" -B "$RUNNER" segment --index "$2" --max-seconds "$3" ;;
  gpu-evaluate)
    test "$#" -eq 1
    exec "$PYTHON" -B "$RUNNER" evaluate ;;
  *) echo 'Unsupported mode' >&2; exit 2 ;;
esac
