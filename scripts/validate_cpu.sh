#!/usr/bin/env bash
set -euo pipefail
source scripts/runtime.sh
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -B -m unittest discover -s tests -v
"$PYTHON" - <<'PY'
from pathlib import Path
from p4.common import atomic_json
atomic_json(Path('logs/cpu_tests.json'), {'status': 'passed', 'environment': 'HPC_part1', 'suite': 'unittest_discover_tests'})
PY
