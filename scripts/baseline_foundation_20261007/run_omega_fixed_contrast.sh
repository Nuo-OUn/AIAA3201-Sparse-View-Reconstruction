#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
envs/part1/bin/python -B scripts/baseline_foundation_20261007/omega_sintel_doc416_observer.py --mode gpu --variant native512_repeat --time-limit-seconds 180
envs/part1/bin/python -B scripts/baseline_foundation_20261007/omega_sintel_doc416_observer.py --mode gpu --variant documented416 --time-limit-seconds 180
