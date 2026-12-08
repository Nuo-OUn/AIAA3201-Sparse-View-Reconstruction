#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?An allocated CPU Slurm job is required}"
if [[ -n "${SLURM_JOB_GPUS:-}" || -n "${SLURM_STEP_GPUS:-}" ]]; then
  echo "CPU compilation must not reserve GPUs" >&2
  exit 2
fi
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
export TORCH_EXTENSIONS_DIR="$PROJECT/.cache/torch_extensions/geoquery_gsplat153_torch26_cu124"
export PATH="$PROJECT/envs/part1/bin:$PATH"
OUT="$PROJECT/runs/baseline_foundation_20261007/geoquery_gsplat"
LOG="$OUT/cpu_build_${SLURM_JOB_ID}.log"
set -o noclobber
exec "$PYTHON" -u -B "$PROJECT/scripts/baseline_foundation_20261007/geoquery_gsplat_setup.py" --mode compile > "$LOG" 2>&1
