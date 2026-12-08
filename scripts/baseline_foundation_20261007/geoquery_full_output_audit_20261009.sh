#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
: "${SLURM_JOB_ID:?CPU allocation required}"
export CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
exec "$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_full_output_audit_20261009.py
