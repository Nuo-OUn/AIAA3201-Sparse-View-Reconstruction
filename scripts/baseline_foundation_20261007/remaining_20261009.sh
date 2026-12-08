#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Compute allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
case "$1" in
  prepare)
    test -z "${SLURM_JOB_GPUS:-}"
    "$PROJECT/envs/part1/bin/python" -B scripts/baseline_foundation_20261007/remaining_i3dgs_20261009.py prepare
    "$PROJECT/envs/part1/bin/python" -B scripts/baseline_foundation_20261007/remaining_gs_repeats_20261009.py prepare
    ;;
  gpu)
    # Each subprocess selects its already installed, pinned runtime.
    bash scripts/part2_run.sh -B scripts/baseline_foundation_20261007/remaining_i3dgs_20261009.py gpu
    "$PROJECT/envs/part1/bin/python" -B scripts/baseline_foundation_20261007/remaining_gs_repeats_20261009.py gpu
    ;;
  *) exit 2 ;;
esac
