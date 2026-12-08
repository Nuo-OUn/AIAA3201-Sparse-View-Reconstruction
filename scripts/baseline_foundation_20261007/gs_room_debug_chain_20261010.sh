#!/usr/bin/env bash
# Bounded free-debug jobs. No GPU remains allocated while waiting for a child.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Compute allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
RUNNER=scripts/baseline_foundation_20261007/gs_room_debug_followthrough_20261010.py
SUBMITTER=scripts/baseline_foundation_20261007/submit_gs_room_debug_20261010.py
"$PYTHON" -B "$SUBMITTER" verify-deployment
case "${1:-}" in
  prepare)
    test -z "${SLURM_JOB_GPUS:-}"
    exec "$PYTHON" -B "$RUNNER" prepare \
      --archive-root "$PROJECT/archives/gs_room_debug_20261010/checkpoints" \
      --authorization-evidence "$PROJECT/runs/baseline_foundation_20261007/followthrough_20261009/debug_switch_approval_20261010.json" ;;
  probe)
    exec "$PYTHON" -B "$RUNNER" probe ;;
  segment)
    test "$#" -eq 3
    "$PYTHON" -B "$RUNNER" segment --index "$2" --max-seconds "$3"
    exec "$PYTHON" -B "$SUBMITTER" advance --index "$2" ;;
  evaluate)
    exec "$PYTHON" -B "$RUNNER" evaluate ;;
  *) echo 'Unsupported execution mode' >&2; exit 2 ;;
esac
