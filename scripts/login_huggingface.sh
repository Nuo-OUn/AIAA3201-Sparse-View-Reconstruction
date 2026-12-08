#!/usr/bin/env bash
# Run interactively in the HPC IDE terminal. Never pass a token as an argument.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/runtime.sh
"$PYTHON" - <<'PY'
import getpass
import os
import sys

from huggingface_hub import get_hf_file_metadata, hf_hub_url, login
from huggingface_hub.constants import HF_TOKEN_PATH
from p4.common import ROOT, atomic_json

if not os.isatty(2):
    raise SystemExit('Run this script in an interactive terminal; do not pipe a token.')
print('First obtain access at https://huggingface.co/facebook/VGGT-Omega')
print('Paste a READ token below. Input is hidden and never written to project logs.')
token = getpass.getpass('Hugging Face READ token: ').strip()
if not token.startswith('hf_'):
    raise SystemExit('Invalid token format; no credential saved.')
try:
    # Confirm actual model permission before publishing a token that the CPU
    # controller treats as its download-ready signal.
    meta = get_hf_file_metadata(hf_hub_url(
        'facebook/VGGT-Omega', 'vggt_omega_1b_416_reproduce.pt'), token=token, timeout=20)
    login(token=token, add_to_git_credential=False)
    os.chmod(HF_TOKEN_PATH, 0o600)
except Exception as error:
    print('Login/access check failed: ' + type(error).__name__ +
          '. Check model approval and read-token permissions; response details suppressed.', file=sys.stderr)
    raise SystemExit(1) from None
finally:
    token = ''
atomic_json(ROOT / 'logs/omega_authorized_metadata.json', {
    'repo': 'facebook/VGGT-Omega', 'filename': 'vggt_omega_1b_416_reproduce.pt',
    'revision': meta.commit_hash, 'etag': meta.etag, 'bytes': meta.size,
})
print('Official 416 checkpoint access verified. HPC login saved; the active CPU controller can download it.')
PY
