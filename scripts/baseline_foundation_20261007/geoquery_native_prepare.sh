#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../runtime.sh"
"$PYTHON" -B scripts/baseline_foundation_20261007/geoquery_native_import.py
exec bash scripts/baseline_foundation_20261007/geoquery_native_install.sh
