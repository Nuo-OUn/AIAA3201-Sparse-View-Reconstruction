"""CPU-only, resumable downloads and split preparation; no credentials in logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, sha256

VGGT_URL = 'https://huggingface.co/facebook/VGGT-1B/resolve/d88e637d32a505f4a64de03f8588547b7f7d3ba6/model.pt'
VGGT_SHA = 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0'


def vggt():
    path = ROOT / 'weights/vggt/model.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix('.pt.part')
        # Public model only: mirror bytes are accepted solely under the pinned
        # official digest. Never send HF credentials to the mirror.
        urls = [VGGT_URL, VGGT_URL.replace('https://huggingface.co/', 'https://hf-mirror.com/')]
        for url in urls:
            result = subprocess.run(['curl', '--fail', '--location', '--retry', '2', '--retry-delay', '5',
                         '--connect-timeout', '15', '--max-time', '3000', '--continue-at', '-',
                         '--output', str(part), url], check=False)
            if result.returncode == 0:
                break
        else:
            raise RuntimeError('Public VGGT download failed; partial data retained for resume')
        if sha256(part) != VGGT_SHA:
            raise RuntimeError('VGGT checksum mismatch; preserve partial for diagnosis')
        part.replace(path)
    if sha256(path) != VGGT_SHA:
        raise RuntimeError('VGGT checksum mismatch')
    atomic_json(path.parent / 'verified.json', {'sha256': VGGT_SHA, 'bytes': path.stat().st_size,
                                              'source': VGGT_URL})


def omega():
    from huggingface_hub import hf_hub_download, get_token, get_hf_file_metadata, hf_hub_url
    path = ROOT / 'weights/vggt_omega/vggt_omega_1b_416_reproduce.pt'
    token = get_token()
    if not token:
        atomic_json(ROOT / 'logs/omega_access.json', {'status': 'BLOCKED', 'reason': 'HUGGING_FACE_LOGIN_REQUIRED'})
        return
    try:
        meta = get_hf_file_metadata(hf_hub_url('facebook/VGGT-Omega', path.name), token=token, timeout=20)
        if not meta.commit_hash or not meta.etag or len(meta.etag) != 64 or not meta.size:
            raise ValueError('Official checkpoint metadata must include revision, SHA-256 and byte count')
        revision = meta.commit_hash
        if not path.exists():
            local = Path(hf_hub_download('facebook/VGGT-Omega', path.name, revision=revision,
                                        token=token, local_dir=str(path.parent)))
        else:
            local = path
        if local.resolve() != path.resolve():
            raise RuntimeError('Unexpected Omega path')
        digest = sha256(path)
        if digest != meta.etag or path.stat().st_size != meta.size:
            raise ValueError('Official Omega checksum or byte count mismatch; file retained for diagnosis')
    except Exception as exc:
        # Exception strings may include request details; only log the class.
        atomic_json(ROOT / 'logs/omega_access.json', {'status': 'BLOCKED', 'reason': type(exc).__name__})
        return
    atomic_json(path.parent / 'verified.json', {'sha256': digest, 'bytes': path.stat().st_size,
                                              'repo': 'facebook/VGGT-Omega', 'filename': path.name,
                                              'revision': revision, 'official_sha256': meta.etag,
                                              'official_bytes': meta.size})
    atomic_json(ROOT / 'logs/omega_access.json', {'status': 'WEIGHTS_READY'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['data', 'vggt', 'omega', 'metrics'])
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.stage == 'data':
        from p4.data import main as data_main, DOWNLOAD_URL, ARCHIVE_BYTES
        archive = ROOT / 'data/downloads/Project4.zip'
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            part = archive.with_suffix('.zip.part')
            if not part.exists() or part.stat().st_size != ARCHIVE_BYTES:
                subprocess.run(['curl', '-4', '--fail', '--location', '--retry', '2', '--connect-timeout', '20',
                                '--max-time', '3000', '--continue-at', '-', '--output', str(part), DOWNLOAD_URL], check=True)
            if part.stat().st_size != ARCHIVE_BYTES:
                raise RuntimeError('Course archive byte count mismatch')
            part.replace(archive)
        data_main(['download', '--extract-to', 'data/raw'])
        data_main(['prepare'])
        atomic_json(ROOT / 'logs/data_ready.json', {'status': 'prepared_and_hashed'})
    elif args.stage == 'vggt':
        vggt()
    elif args.stage == 'omega':
        omega()
    else:
        import lpips
        model = lpips.LPIPS(net='alex').cpu().eval()
        atomic_json(ROOT / 'logs/metric_assets_ready.json', {'status': 'LPIPS_alex_pretrained_ready'})


if __name__ == '__main__':
    main()
