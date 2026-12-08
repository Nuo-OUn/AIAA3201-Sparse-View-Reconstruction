#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT/envs/overlays/geoquery_native_8439c4f_v1:$PROJECT/envs/overlays/geoquery_gsplat153:$PROJECT"
"$PROJECT/envs/geoquery/bin/python" -B scripts/baseline_foundation_20261007/geoquery_native_probe.py prepare
unset PYTHONPATH
exec bash scripts/part2_run.sh -B scripts/baseline_foundation_20261007/geoquery_native_probe.py prepare-depth
