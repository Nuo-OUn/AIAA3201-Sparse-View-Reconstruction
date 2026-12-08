"""Download the official Omega 416 checkpoint locally, without storing a token."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import logging
import os
from pathlib import Path
import shutil
import sys
import warnings

# Set before importing the Hub SDK. Explicit endpoint/token override user defaults.
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_DEBUG'] = '0'
logging.disable(logging.CRITICAL)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, sha256

ENDPOINT = 'https://huggingface.co'
REPO = 'facebook/VGGT-Omega'
FILENAME = 'vggt_omega_1b_416_reproduce.pt'
REVISION = '1041e80fc0e911235d3426b0a3d9a81075111a53'
EXPECTED_SHA = 'e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896'
EXPECTED_BYTES = 4576703488
DESTINATION = ROOT / 'weights' / 'vggt_omega'


def preflight() -> None:
    from huggingface_hub import HfApi

    info = HfApi(endpoint=ENDPOINT, token=False).model_info(
        REPO, revision=REVISION, files_metadata=True)
    entry = next(item for item in info.siblings if item.rfilename == FILENAME)
    if (info.sha != REVISION or entry.size != EXPECTED_BYTES or
            entry.lfs is None or entry.lfs.sha256 != EXPECTED_SHA):
        raise RuntimeError('Official checkpoint metadata did not match the pinned values')
    print('Official repository reachable; pinned checkpoint metadata matches.')
    print(f'Checkpoint: {FILENAME} ({EXPECTED_BYTES:,} bytes)')
    print(f'Destination: {DESTINATION}')


def download(token: str | None = None) -> None:
    from huggingface_hub import hf_hub_download, get_hf_file_metadata, hf_hub_url

    path = DESTINATION / FILENAME
    if path.exists():
        if path.stat().st_size != EXPECTED_BYTES or sha256(path) != EXPECTED_SHA:
            raise RuntimeError('Existing checkpoint differs; retained for inspection')
        print('Existing checkpoint matches the official SHA-256.')
    else:
        if shutil.disk_usage(ROOT).free < EXPECTED_BYTES + 256 * 1024**2:
            raise RuntimeError('Insufficient local free disk space')
        if token is None:
            if not sys.stdin.isatty():
                raise RuntimeError('Run in an interactive terminal for hidden token input')
            print('First obtain access at https://huggingface.co/facebook/VGGT-Omega')
            print('Create a READ token at https://huggingface.co/settings/tokens')
            print('Paste into the hidden prompt below, then press Enter. Do not send it in chat.')
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                token = getpass.getpass('Hugging Face READ token (hidden): ').strip()
        try:
            if not token.startswith('hf_') or len(token) < 10:
                raise ValueError('Invalid token format')
            metadata = get_hf_file_metadata(hf_hub_url(
                REPO, FILENAME, revision=REVISION, endpoint=ENDPOINT), token=token)
            if (metadata.commit_hash != REVISION or metadata.etag != EXPECTED_SHA or
                    metadata.size != EXPECTED_BYTES):
                raise RuntimeError('Authenticated checkpoint metadata mismatch')
            print('Model access granted; official checkpoint download starting.')
            downloaded = Path(hf_hub_download(
                REPO, FILENAME, revision=REVISION, endpoint=ENDPOINT,
                token=token, local_dir=str(DESTINATION)))
            if downloaded.resolve() != path.resolve():
                raise RuntimeError('Unexpected download destination')
        finally:
            token = ''
        print('Checking the complete file against the official SHA-256...')
        if path.stat().st_size != EXPECTED_BYTES or sha256(path) != EXPECTED_SHA:
            raise RuntimeError('Checkpoint checksum mismatch; file retained for inspection')

    metadata = {
        'repo': REPO, 'filename': FILENAME, 'revision': REVISION,
        'sha256': EXPECTED_SHA, 'bytes': EXPECTED_BYTES,
        'source': f'{ENDPOINT}/{REPO}/resolve/{REVISION}/{FILENAME}',
        'official_sha256_verified': True,
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(DESTINATION / 'verified.json', metadata)
    atomic_json(ROOT / 'logs' / 'local_omega_download.json', {
        'status': 'LOCAL_WEIGHTS_VERIFIED', 'path': str(path), **metadata})
    print('SUCCESS: local checkpoint downloaded and verified.')
    print('The token was not saved or sent to HPC. No GPU job was submitted.')
    print('Tell Codex: local Omega download complete. Codex can upload it to HPC.')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='Check official metadata without a token or downloading weights')
    parser.add_argument('--token-stdin', action='store_true',
                        help='Automation: read token from a private stdin pipe, never arguments')
    args = parser.parse_args()
    try:
        preflight()
        if not args.check:
            download(sys.stdin.readline().strip() if args.token_stdin else None)
        return 0
    except KeyboardInterrupt:
        print('\nInterrupted. Partial downloads are retained for resuming.')
        return 130
    except Exception as exc:
        # Never print request/exception details that might contain credentials.
        print(f'Not completed ({type(exc).__name__}). No GPU job was submitted.')
        message = (getattr(exc, 'server_message', '') or '').lower()
        if 'public gated' in message or 'fine-grained token' in message:
            print('Enable gated-model read access in the token permissions.')
        elif 'awaiting' in message or 'pending' in message:
            print('The model-access request is still awaiting approval.')
        elif ('not in the authorized list' in message or 'ask for access' in message
              or 'request access' in message):
            print('This account has not been granted access to VGGT-Omega.')
            print('Use the same account to request access at https://huggingface.co/facebook/VGGT-Omega')
        else:
            print('Check model approval, READ permission, network and local disk space.')
        print('No credential or server-response details are printed. Partial files are retained.')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
