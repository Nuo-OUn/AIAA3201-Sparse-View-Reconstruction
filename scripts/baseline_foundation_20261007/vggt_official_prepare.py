"""Bounded CPU preparation for the locked, native VGGT Co3D evaluator.

Existing environments, official source and weights are never modified. The
dependency plan enumerates every wheel; pip cannot resolve or download extras.
The image plan permits only the 60 reviewed parkingmeter members, not full ZIPs.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/official_vggt_co3d'
CHECKOUT = BASE / 'checkout'
LIGHTGLUE = BASE / 'LightGlue'
OVERLAY = ROOT / 'envs/overlays/vggt_eval_4b8be14_cpu311'
COMMIT = '4b8be14b574b58c91ecd699122daf3d8004901d4'
LG_COMMIT = 'eb42fee2d71449efb0aa5c10549752b5d75384d8'
META = ROOT / 'runs/baseline_foundation_20261007/neural_official_plan/co3d_metadata'
RAW = ROOT / 'data/raw/official_validation/neural/co3dv2'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def source_check(path, commit):
    assert git(path, 'rev-parse', 'HEAD') == commit
    assert not git(path, 'status', '--porcelain', '--untracked-files=no')
    files = git(path, 'ls-files').splitlines()
    present = [p for p in files if (path / p).is_file()]
    return {'commit': commit, 'tracked_clean': True, 'origin': git(path, 'remote', 'get-url', 'origin'),
            'sparse_paths': git(path, 'sparse-checkout', 'list').splitlines(),
            'files': {p: sha(path / p) for p in present}}


def environment():
    if (BASE / 'environment.json').exists():
        raise FileExistsError('Environment receipt already exists; preserve it')
    source_check(CHECKOUT, COMMIT)
    if not LIGHTGLUE.exists():
        subprocess.run(['git', 'init', str(LIGHTGLUE)], check=True)
        git(LIGHTGLUE, 'remote', 'add', 'origin', 'https://github.com/cvg/LightGlue.git')
        git(LIGHTGLUE, 'config', 'remote.origin.promisor', 'true')
        git(LIGHTGLUE, 'config', 'remote.origin.partialclonefilter', 'blob:none')
        git(LIGHTGLUE, 'fetch', '--depth=1', '--filter=blob:none', 'origin', LG_COMMIT)
        git(LIGHTGLUE, 'sparse-checkout', 'init', '--cone')
        git(LIGHTGLUE, 'sparse-checkout', 'set', 'lightglue')
        git(LIGHTGLUE, 'checkout', '--detach', 'FETCH_HEAD')
    plan = json.loads((BASE / 'dependency_plan.json').read_text())
    assert plan['total_bytes'] == sum(p['bytes'] for p in plan['packages']) <= 20_000_000
    wheelhouse = BASE / 'wheelhouse'
    wheelhouse.mkdir(exist_ok=True)
    for p in plan['packages']:
        target = wheelhouse / p['filename']
        if not target.exists():
            with urllib.request.urlopen(p['url'], timeout=60) as response:
                payload = response.read(p['bytes'] + 1)
            if len(payload) != p['bytes'] or hashlib.sha256(payload).hexdigest() != p['sha256']:
                raise ValueError(f"Wheel identity changed: {p['name']}")
            with target.open('xb') as stream:
                stream.write(payload)
        assert target.stat().st_size == p['bytes'] and sha(target) == p['sha256']
    if OVERLAY.exists():
        raise FileExistsError('Refuse overwrite of existing dependency overlay')
    before = {p.metadata['Name']: p.version for p in importlib.metadata.distributions()}
    command = [sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', '--no-compile',
               '--target', str(OVERLAY), *[str(wheelhouse / p['filename']) for p in plan['packages']]]
    with (BASE / 'pip_install.log').open('x') as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    after = {p.metadata['Name']: p.version for p in importlib.metadata.distributions()}
    assert before == after
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str, (OVERLAY, LIGHTGLUE, CHECKOUT, CHECKOUT / 'evaluation')))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    checks = []
    for entry in ('test_co3d.py', 'preprocess_co3d.py'):
        cmd = [sys.executable, '-B', str(CHECKOUT / 'evaluation' / entry), '--help']
        result = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=60)
        (BASE / (entry + '.help.log')).write_text(result.stdout + result.stderr)
        checks.append({'entry': entry, 'command': cmd, 'exit': result.returncode})
    save(BASE / 'environment.json', {'status': 'PASS' if all(c['exit'] == 0 for c in checks) else 'FAIL',
         'original_environment_unchanged': before == after, 'base_packages': before,
         'overlay': str(OVERLAY), 'wheel_payload_bytes': plan['total_bytes'],
         'dependency_plan_sha256': sha(BASE / 'dependency_plan.json'), 'pip_command': command,
         'sources': {'vggt': source_check(CHECKOUT, COMMIT), 'lightglue': source_check(LIGHTGLUE, LG_COMMIT)},
         'native_import_and_cli_checks': checks, 'PYTHONPATH': env['PYTHONPATH'],
         'pyceres_imported_by_native_ff': False, 'note': 'Official README pins pycolmap 3.10.0 and pyceres 2.3; others are explicit compatibility pins. No BA/keypoint model is instantiated or downloaded.'})
    if not all(c['exit'] == 0 for c in checks):
        raise RuntimeError('Native CLI import failed; inspect retained help logs')


def strict_checkpoint():
    """Meta model + mmap assigns existing CPU storage, avoiding duplicate 5GB allocation."""
    started = time.monotonic()
    for p in (CHECKOUT / 'evaluation', CHECKOUT, LIGHTGLUE, OVERLAY):
        sys.path.insert(0, str(p))
    import torch
    from vggt.models.vggt import VGGT
    torch.set_num_threads(2)
    path = ROOT / 'weights/vggt/model.pt'
    # Standard empty-parameter construction: keep scalar/control tensors on CPU
    # because upstream linspace(...).item() cannot execute on the meta device.
    # This hook is ONLY for CPU key/shape compatibility, never for inference.
    register_parameter = torch.nn.Module.register_parameter
    def register_empty_parameter(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to('meta'), requires_grad=parameter.requires_grad)
        return register_parameter(module, name, parameter)
    try:
        torch.nn.Module.register_parameter = register_empty_parameter
        model = VGGT()
    finally:
        torch.nn.Module.register_parameter = register_parameter
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    result = model.load_state_dict(state, strict=True, assign=True)
    save(BASE / 'strict_checkpoint.json', {'status': 'PASS', 'checkpoint': str(path), 'bytes': path.stat().st_size,
         'sha256': sha(path), 'tensor_count': len(state), 'model_state_count': len(model.state_dict()),
         'missing_keys': result.missing_keys, 'unexpected_keys': result.unexpected_keys,
         'strict': True, 'assign': True, 'mmap': True, 'device': 'cpu',
         'cpu_fixture': 'Module.register_parameter temporarily places new parameters on meta; control tensors remain CPU. Hook restored before strict assignment. Native GPU entry does not use this fixture.',
         'scope': 'Exact checkpoint keys and tensor shapes loaded into unmodified native model; not GPU inference, finite-values or benchmark validation.',
         'native_tracker_default_pos_embed': True,
         'tracker_note': 'Upstream README recommends False for old tracking weights; no-BA feed-forward passes query_points=None and does not invoke TrackHead. Native evaluator remains unchanged.',
         'elapsed_seconds': time.monotonic() - started,
         'source': source_check(CHECKOUT, COMMIT)})


def images():
    from PIL import Image
    plan_path = META / 'parkingmeter_plan.json'
    plan = json.loads(plan_path.read_text())
    metadata = json.loads((META / 'parkingmeter_preflight.json').read_text())['rows'][1]
    assert plan['selected_image_count'] == 60
    assert plan['selected_range_download_bytes'] == 9891209
    assert not (BASE / 'image_download.json').exists()
    receipts = []
    for row in plan['selected_members']:
        name = PurePosixPath(row['name'])
        assert not name.is_absolute() and '..' not in name.parts and name.suffix == '.jpg'
        target = RAW / str(name)
        if target.exists():
            raise FileExistsError(f'Refuse replacement of {target}')
        start, end = row['header_offset'], row['exact_end']
        request = urllib.request.Request(metadata['url'], headers={
            'Range': f'bytes={start}-{end}', 'If-Match': metadata['etag']})
        with urllib.request.urlopen(request, timeout=60) as response:
            assert response.status == 206
            assert response.headers['Content-Range'] == f"bytes {start}-{end}/{metadata['size']}"
            assert response.headers['ETag'] == metadata['etag']
            blob = response.read(row['exact_range_bytes'] + 1)
        assert len(blob) == row['exact_range_bytes']
        header = struct.unpack('<4s5H3L2H', blob[:30])
        assert header[0] == b'PK\x03\x04' and not header[2] & 1
        assert header[3] == row['compression']
        assert 30 + header[-2] + header[-1] == row['header_bytes']
        assert blob[30:30 + header[-2]].decode('utf-8') == row['name']
        payload = blob[row['header_bytes']:]
        if row['compression'] == 8:
            payload = zlib.decompress(payload, -15)
        elif row['compression'] != 0:
            raise ValueError('Unexpected compression')
        assert len(payload) == row['bytes'] and zlib.crc32(payload) & 0xffffffff == row['crc32']
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(payload)
        with Image.open(target) as image:
            image.load()
            image_info = {'mode': image.mode, 'size': list(image.size)}
        receipts.append({'name': row['name'], 'sha256': sha(target), 'bytes': len(payload),
                         'range_bytes': len(blob), 'crc32': row['crc32'], **image_info})
        print('image', len(receipts), '/60', flush=True)
    save(BASE / 'image_download.json', {'status': 'PASS', 'authorization': 'Root-approved ordinary small fixed 60-image fetch; no full category archives authorized',
        'plan_sha256': sha(plan_path), 'archive_url': metadata['url'], 'archive_ETag': metadata['etag'],
        'actual_requested_bytes': sum(r['range_bytes'] for r in receipts), 'image_count': len(receipts),
        'files': receipts, 'gpu_seconds': 0, 'raw_root': str(RAW)})


def native_annotations():
    destination = BASE / 'native_annotations'
    destination.mkdir()
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str, (OVERLAY, LIGHTGLUE, CHECKOUT, CHECKOUT / 'evaluation')))
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    command = [sys.executable, '-B', str(CHECKOUT / 'evaluation/preprocess_co3d.py'),
               '--category', 'parkingmeter', '--co3d_v2_dir',
               str(ROOT / 'data/raw/official_validation/neural/co3dv2_metadata'),
               '--output_dir', str(destination)]
    with (BASE / 'native_annotations.log').open('x') as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = []
    for subset in ('train', 'test'):
        name = f'parkingmeter_{subset}.jgz'
        with gzip.open(destination / name, 'rt') as stream:
            actual = json.load(stream)
        with gzip.open(META / 'annotations' / name, 'rt') as stream:
            previous = json.load(stream)
        assert actual == previous
        rows.append({'name': name, 'sha256': sha(destination / name),
                     'exact_semantic_match_to_independently_checked_metadata': True,
                     'sequences': len(actual)})
    save(BASE / 'native_annotations.json', {'status': 'PASS', 'command': command,
         'source': source_check(CHECKOUT, COMMIT), 'files': rows, 'gpu_seconds': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=('environment', 'strict-checkpoint', 'images', 'native-annotations'))
    args = parser.parse_args()
    {'environment': environment, 'strict-checkpoint': strict_checkpoint,
     'images': images, 'native-annotations': native_annotations}[args.mode]()
