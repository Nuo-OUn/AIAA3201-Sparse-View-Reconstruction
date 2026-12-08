"""Approval-gated CPU preparation of the complete native VGGT quick benchmark.

Only annotation archives, ZIP directories and exact seed-selected RGB members
are fetched. Failed requests also consume their reserved byte allowance. No GPU,
training, dependency installation or existing-result replacement occurs here.
"""
import argparse
import ast
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import struct
import urllib.error
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/baseline_foundation_20261007/official_vggt_co3d_full'
PRIOR = ROOT/'runs/baseline_foundation_20261007/neural_official_plan'
RAW = ROOT/'data/raw/official_validation/neural/co3dv2_full_quick'
CACHE = ROOT/'data/raw/official_validation/neural/co3dv2_full_quick_archives'
SOURCE = PRIOR/'sources/vggt-evaluation/evaluation'
CAP = 4_000_000_000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # urllib's default redirect handler drains the entire intermediate body.
        # Refuse before that read: every payload read must have a reservation.
        raise urllib.error.HTTPError(req.full_url, code, 'Redirect prohibited by bounded transfer', headers, fp)


def open_bounded(request, timeout):
    return urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def native_categories():
    tree = ast.parse((SOURCE/'test_co3d.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    assignment = next(n for n in main.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SEEN_CATEGORIES' for t in n.targets))
    categories = ast.literal_eval(assignment.value)
    assert len(categories) == 41 and len(set(categories)) == 41
    return categories


def plan():
    metadata = read(PRIOR/'co3d_metadata/full41_annotation_head.json')
    categories = native_categories()
    assert categories == metadata['categories'] and metadata['missing_size_count'] == 0
    assert sum(r['bytes'] for r in metadata['rows']) == 1_050_881_849
    sources = [Path(__file__), SOURCE/'preprocess_co3d.py', SOURCE/'test_co3d.py',
               PRIOR/'sources/co3d_links.json', PRIOR/'co3d_metadata/full41_annotation_head.json']
    save(BASE/'download_plan.json', {
        'status': 'READY_NOT_AUTHORIZED', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'native_commit': '4b8be14b574b58c91ecd699122daf3d8004901d4',
        'categories': categories, 'annotation_archives': metadata['rows'],
        'annotation_known_bytes': 1_050_881_849, 'total_network_hard_cap_bytes': CAP,
        'remaining_cost': 'Directories of up to235 RGB archives plus exact selected RGB are unknown until parsing. Never download whole RGB archive. Stop before cap; never drop a category/frame to fit it.',
        'source_sha256': {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in sources},
        'selection': 'Native category order; min_quality0.5; continuous Python Random(0) and NumPy RandomState(0); max10 sequences/category, 10frames/eligible sequence, min50frames; noBA.',
        'maximum_sequences': 410, 'maximum_frames': 4100,
        'resource': 'CPU only; no existing dependencies changed; GPU launch separate after input audit and remaining budget review.',
        'author_reference_percent': {'AUC30': 89.98, 'AUC15': 83.89, 'AUC5': 67.45, 'AUC3': 56.65},
        'approval_required': 'A dated human approval bound to this plan SHA and4GB network cap.',
        'resume': 'Verified requests and extracted members reused; interrupted/unverified requests charged but never silently reused.'})
    print(json.dumps({'status': 'PLAN_READY_NO_DOWNLOAD', 'known_annotation_bytes': 1_050_881_849,
                      'network_hard_cap_bytes': CAP, 'plan_sha256': sha((BASE/'download_plan.json').read_bytes())}))


class Transfer:
    def __init__(self, cap):
        self.cap = cap
        self.log = BASE/'network_reservations.jsonl'
        self.spent = sum(json.loads(line)['reserved_bytes'] for line in self.log.read_text().splitlines()) if self.log.exists() else 0

    def get(self, url, start, end, size, etag, name):
        if not etag or not 0 <= start <= end < size:
            raise ValueError('Invalid pinned request')
        path = CACHE/name
        receipt = path.with_suffix(path.suffix+'.json')
        identity = dict(url=url, start=start, end=end, size=size, etag=etag)
        count = end-start+1
        if path.exists() != receipt.exists():
            raise FileExistsError('Keep orphaned cache for explicit recovery; no request made')
        if path.exists() and receipt.exists():
            old = read(receipt)
            data = path.read_bytes()
            if old['request'] != identity or old['sha256'] != sha(data) or len(data) != count or old['bytes'] != count:
                raise ValueError('Cached request identity/hash changed')
            return data
        if self.spent+count > self.cap:
            raise RuntimeError(f'DOWNLOAD_CAP_STOP: reserved={self.spent}; next={count}; cap={self.cap}')
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open('a') as stream:
            stream.write(json.dumps({'reserved_bytes': count, **identity})+'\n')
        self.spent += count
        req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'If-Match': etag})
        with open_bounded(req, timeout=90) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}' or response.headers.get('ETag') != etag:
                raise ValueError('Pinned bounded Range/ETag not honored; payload not read')
            if response.headers.get('Content-Length') != str(count) or response.headers.get('Content-Encoding', 'identity') != 'identity':
                raise ValueError('Exact unencoded Content-Length required; payload not read')
            data = response.read(count)
        if len(data) != count:
            raise ValueError('Truncated response')
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or receipt.exists():
            raise FileExistsError('Keep orphaned cache for explicit recovery')
        with path.open('xb') as stream:
            stream.write(data)
        save(receipt, {'request': identity, 'sha256': sha(data), 'bytes': len(data)})
        return data


def materialize(path, data):
    if path.exists():
        if sha(path.read_bytes()) != sha(data):
            raise ValueError('Existing extracted file differs: '+str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)


def directory_entries(directory, count):
    length = len(directory)
    if count <= 65535:
        trailer = struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, count, count, length, 0, 0)
    else:
        trailer = struct.pack('<4sQ2H2L4Q', b'PK\x06\x06', 44, 45, 45, 0, 0, count, count, length, 0)
        trailer += struct.pack('<4sLQL', b'PK\x06\x07', 0, length, 1)
        trailer += struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 65535, 65535, length, 0, 0)
    with zipfile.ZipFile(io.BytesIO(directory+trailer)) as archive:
        rows = archive.infolist()
    if len(rows) != count:
        raise ValueError('ZIP directory count mismatch')
    return rows


def archive_index(transfer, url):
    name = url.rsplit('/', 1)[-1]
    head_path = BASE/'archive_heads'/(name+'.json')
    if head_path.exists():
        meta = read(head_path)
    else:
        with open_bounded(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
            meta = {'size': int(response.headers['Content-Length']), 'etag': response.headers.get('ETag'), 'url': url}
        save(head_path, meta)
    if meta['url'] != url:
        raise ValueError('Archive head belongs to a different URL')
    size, etag = meta['size'], meta['etag']
    tail = transfer.get(url, max(0, size-131072), size-1, size, etag, name+'.tail')
    pos = tail.rfind(b'PK\x05\x06')
    if pos < 0:
        raise ValueError('EOCD missing')
    end = struct.unpack_from('<4s4H2LH', tail, pos)
    if end[1] or end[2]:
        raise ValueError('Multi-disk ZIP unsupported')
    count, length, offset = end[4:7]
    has_zip64_locator = pos >= 20 and tail[pos-20:pos-16] == b'PK\x06\x07'
    if has_zip64_locator or length == 0xffffffff or offset == 0xffffffff:
        locator = struct.unpack('<4sLQL', tail[pos-20:pos])
        if locator[0] != b'PK\x06\x07' or locator[1] != 0 or locator[3] not in (0, 1):
            raise ValueError('Invalid ZIP64 locator')
        raw = transfer.get(url, locator[2], locator[2]+55, size, etag, name+'.zip64')
        record = struct.unpack('<4sQ2H2L4Q', raw)
        if record[0] != b'PK\x06\x06' or record[4] or record[5]:
            raise ValueError('Invalid ZIP64 record')
        count, length, offset = record[-3:]
    raw = transfer.get(url, offset, offset+length-1, size, etag, name+'.directory')
    return meta, directory_entries(raw, count)


def fetch(approval):
    if os.name != 'posix':
        raise RuntimeError('Use primary HPC CPU workspace for approved full download')
    import fcntl
    BASE.mkdir(parents=True, exist_ok=True)
    # Covers plan checks, all reservations and all writes. A competing/restarted
    # fetch refuses immediately; a crashed process releases the OS lock.
    with (BASE/'fetch.lock').open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fetch_locked(approval)


def _fetch_locked(approval):
    plan = read(BASE/'download_plan.json')
    approved = read(approval)
    if not (approved.get('human_user_authorized') is True and approved.get('issued_at')
            and approved.get('plan_sha256') == sha((BASE/'download_plan.json').read_bytes())
            and approved.get('max_network_bytes') == CAP):
        raise PermissionError('Exact dated human download approval required')
    for name, digest in plan['source_sha256'].items():
        if sha((ROOT/name).read_bytes()) != digest:
            raise ValueError('Frozen source changed: '+name)
    transfer = Transfer(CAP)
    for row in plan['annotation_archives']:
        data = transfer.get(row['url'], 0, row['bytes']-1, row['bytes'], row['etag'], row['category']+'_000.zip')
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for suffix in ['frame_annotations.jgz', 'sequence_annotations.jgz', 'set_lists/set_lists_fewview_dev.json']:
                name = row['category']+'/'+suffix
                materialize(RAW/name, archive.read(name))  # zipfile validates CRC
    # The exact author function is executed unchanged; surrounding CLI imports
    # are unnecessary for this pure CPU preprocessing operation.
    source = SOURCE/'preprocess_co3d.py'
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'process_poses')
    scope = {'osp': os.path, 'json': json, 'gzip': gzip}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
    annotations = BASE/'annotations'
    annotations.mkdir(exist_ok=True)
    for category in plan['categories']:
        marker = annotations/(category+'.complete.json')
        if marker.exists():
            for name, digest in read(marker).items():
                if sha((annotations/name).read_bytes()) != digest:
                    raise ValueError('Processed annotation changed')
        else:
            if any((annotations/(category+'_'+s+'.jgz')).exists() for s in ['train','test']):
                raise FileExistsError('Keep interrupted preprocessing outputs for review')
            scope['process_poses'](str(RAW), category, str(annotations), .5)
            save(marker, {category+'_'+s+'.jgz': sha((annotations/(category+'_'+s+'.jgz')).read_bytes()) for s in ['train','test']})
    import numpy as np
    python_rng, numpy_rng = random.Random(0), np.random.RandomState(0)
    selected, skipped = [], []
    for category in plan['categories']:
        with gzip.open(annotations/(category+'_test.jgz'), 'rt') as stream:
            annotation = json.load(stream)
        names = sorted(annotation)
        if len(names) >= 10:
            names = python_rng.sample(names, 10)
        for name in sorted(names):
            frames = annotation[name]
            if len(frames) < 50 or any(r['T'][0]+r['T'][1]+r['T'][2] > 1e5 for r in frames):
                skipped.append({'category': category, 'sequence': name, 'reason': 'exact native eligibility guard'})
                continue
            indices = numpy_rng.choice(len(frames), 10, replace=False).tolist()
            selected.append({'category': category, 'sequence': name, 'frame_indices': indices,
                             'filenames': [frames[i]['filepath'] for i in indices]})
    selection = {'selected': selected, 'native_skipped': skipped, 'categories': plan['categories'],
                 'sequence_count': len(selected), 'frame_count': 10*len(selected), 'pair_count': 45*len(selected)}
    if (BASE/'selection.json').exists():
        if read(BASE/'selection.json') != selection:
            raise ValueError('Resume selection differs')
    else:
        save(BASE/'selection.json', selection)
    links = read(PRIOR/'sources/co3d_links.json')['full']
    files = []
    for category in plan['categories']:
        wanted = {f for row in selected if row['category'] == category for f in row['filenames']}
        for url in links[category][1:]:
            if not wanted:
                break
            meta, members = archive_index(transfer, url)
            for member in members:
                if member.filename not in wanted:
                    continue
                name = member.filename
                if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or member.flag_bits & 1:
                    raise ValueError('Invalid selected member path/flags')
                tag = sha((url+'|'+name).encode())
                pos = member.header_offset
                header = transfer.get(url, pos, pos+29, meta['size'], meta['etag'], tag+'.header')
                fields = struct.unpack('<4s5H3L2H', header)
                if fields[0] != b'PK\x03\x04' or fields[3] != member.compress_type:
                    raise ValueError('Local ZIP header mismatch')
                overhead = 30+fields[-2]+fields[-1]
                payload = transfer.get(url, pos+30, pos+overhead+member.compress_size-1, meta['size'], meta['etag'], tag+'.payload')
                if payload[:fields[-2]].decode('utf8' if fields[2]&0x800 else 'cp437') != name:
                    raise ValueError('Local/central filename mismatch')
                compressed = payload[overhead-30:]
                data = zlib.decompress(compressed, -15) if member.compress_type == 8 else compressed if member.compress_type == 0 else None
                if data is None or len(data) != member.file_size or zlib.crc32(data)&0xffffffff != member.CRC:
                    raise ValueError('Selected RGB size/CRC mismatch')
                from PIL import Image
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    if image.mode != 'RGB':
                        raise ValueError('Unexpected selected image mode')
                materialize(RAW/name, data)
                files.append({'name': name, 'sha256': sha(data), 'bytes': len(data), 'source_url': url, 'etag': meta['etag'], 'crc32': member.CRC})
                wanted.remove(name)
        if wanted:
            raise ValueError('Missing selected frames; never skip category to fit resource budget')
    save(BASE/'complete.json', {'status': 'ALL_SELECTED_INPUTS_VERIFIED', **selection, 'files': files,
         'network_reserved_bytes': transfer.spent, 'raw_root': str(RAW), 'annotations': str(annotations),
         'plan_sha256': sha((BASE/'download_plan.json').read_bytes()),
         'validation_needed_before_GPU': 'Independent native RNG/frame replay and input hash guard; native preprocessing equivalence already local-tested on parkingmeter. No official scores inferred.'})
    print(json.dumps({'status': 'ALL_SELECTED_INPUTS_VERIFIED', 'frames': len(files), 'network_reserved_bytes': transfer.spent}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plan','fetch'], required=True)
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    plan() if args.mode == 'plan' else fetch(args.approval)
