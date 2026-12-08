#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
if [[ "$1" == data || "$1" == vggt ]]; then
  PYTHON=/hpc2hdd/home/hyan904/.conda/envs/hyan/bin/python
fi
exec "$PYTHON" -u scripts/prepare_assets.py "$@"
