#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
exec "$PYTHON" -u "$@"
