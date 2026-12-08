#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?Compute allocation required}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
case "$1" in
  cpu)
    test -z "${SLURM_JOB_GPUS:-}"
    "$PROJECT/envs/part1/bin/python" -B scripts/baseline_foundation_20261007/remaining_colmap_20261009.py
    "$PROJECT/envs/part1/bin/python" -B scripts/baseline_foundation_20261007/remaining_geoquery_20261009.py prepare
    ;;
  gpu)
    exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/remaining_geoquery_20261009.py gpu
    ;;
  *) exit 2 ;;
esac
