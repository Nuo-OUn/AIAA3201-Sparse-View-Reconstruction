#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
exec timeout --signal=TERM --kill-after=10s 840 "$PYTHON" -B scripts/baseline_foundation_20261007/practical_integrity_retry_20261011.py "$1"
