"""Prepare/download bounded native GeoQuery assets; no installation or GPU work.

Download requires the user's explicit approval of the generated plan hash.
Old environments, official sources, checkpoints and project protocol are untouched.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
CAP = 300_000_000
ZIP_SIZE = 1108213417
ROOM_URL = 'https://drive.usercontent.google.com/download?id=1y12oIdR2pVCunSJJGMctrI79CFWcYY5v&export=download&confirm=t'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, indent=2)


def image_rows(inventory):
    rows = [r for r in inventory['room_files'] if '/images_4/' in r['name']]
    if len(rows) != 311 or len({r['name'] for r in rows}) != 311:
        raise ValueError('Require all original room311 images exactly once')
    for row in rows:
        p = PurePosixPath(row['name'])
        if p.parts[:3] != ('mipnerf360', 'room', 'images_4') or len(p.parts) != 4:
            raise ValueError('Unexpected source member path')
        if row['method'] not in (0, 8) or not 0 < row['bytes'] < 5_000_000:
            raise ValueError('Unexpected image compression/size')
    return sorted(rows, key=lambda r: r['header_offset'])


def decode_member(blob, offset, row):
    pos = row['header_offset'] - offset
    header = blob[pos:pos + 30]
    if len(header) != 30:
        raise ValueError('Incomplete ZIP member header')
    signature, _, flags, method, _, _, crc, compressed, size, nlen, xlen = struct.unpack('<IHHHHHIIIHH', header)
    if signature != 0x04034b50 or flags & 1 or method != row['method']:
        raise ValueError('Invalid or encrypted ZIP member')
    name = blob[pos + 30:pos + 30 + nlen].decode('utf8' if flags & 0x800 else 'cp437')
    if name != row['name']:
        raise ValueError('ZIP member identity mismatch')
    if not flags & 8 and (crc, compressed, size) != (row['crc32'], row['compressed_bytes'], row['bytes']):
        raise ValueError('ZIP local/central metadata mismatch')
    start = pos + 30 + nlen + xlen
    raw = blob[start:start + row['compressed_bytes']]
    if len(raw) != row['compressed_bytes']:
        raise ValueError('Truncated ZIP payload')
    if method == 8:
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(raw, row['bytes'] + 1)
        if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            raise ValueError('Invalid or oversized deflate payload')
    else:
        data = raw
    if len(data) != row['bytes'] or zlib.crc32(data) != row['crc32']:
        raise ValueError('Image source CRC/size mismatch')
    return data


def plan():
    dependencies = read(OUT/'dependency_metadata_plan_v4.json')
    if dependencies['status'] != 'METADATA_CANDIDATE_READY' or dependencies['problems'] or dependencies['remaining_queue']:
        raise ValueError('Resolve metadata constraints first')
    images = image_rows(read(OUT/'reconfusion_room_inventory.json'))
    # The final local header has bounded16-bit filename/extra fields. Reading
    # this fixed cushion avoids311 separate network requests, never the fullZIP.
    start = images[0]['header_offset']
    last = images[-1]
    end = last['header_offset'] + 30 + 65535 + 65535 + last['compressed_bytes'] - 1
    if end >= ZIP_SIZE or end - start > 90_000_000:
        raise ValueError('Unexpected/noncontiguous room range')
    metadata_reserved = sum(read(OUT/f'dependency_metadata_plan_v{i}.json')['metadata_requests_reserved_including_failures'] for i in range(1,5))
    metadata_reserved += read(OUT/'reconfusion_room_inventory.json')['cumulative_small_metadata_requests'] + 160000
    repos = [
        {'repository': 'rmbrualla/pycolmap', 'commit': 'cc7ea4b7301720ac29287dbe450952511b32125e', 'max_bytes': 1_000_000},
        {'repository': 'rahul-goel/fused-ssim', 'commit': '1272e21a282342e89537159e4bad508b19b34157', 'max_bytes': 5_000_000},
    ]
    for repo in repos:
        repo['url'] = 'https://codeload.github.com/' + repo['repository'] + '/zip/' + repo['commit']
    maximum = metadata_reserved + end-start+1 + dependencies['candidate_download_bytes'] + sum(r['max_bytes'] for r in repos)
    if maximum > CAP:
        raise ValueError('Plan exceeds hard download cap')
    result = {'status': 'AWAITING_DOWNLOAD_APPROVAL', 'max_network_bytes': CAP,
              'failed_requests_included': True, 'prior_metadata_reserved_bytes': metadata_reserved,
              'maximum_planned_requests_bytes': maximum, 'package_payload_bytes': dependencies['candidate_download_bytes'],
              'room_image_payload_bytes': sum(r['compressed_bytes'] for r in images),
              'source_sha256': {p.name: digest(p.read_bytes()) for p in
                  (OUT/'dependency_metadata_plan_v4.json', OUT/'reconfusion_room_inventory.json')},
              'room_range': {'start': start, 'end': end, 'bytes': end-start+1, 'url': ROOM_URL},
              'source_repositories': repos, 'packages': dependencies['packages'],
              'new_package_cache': '.cache/packages/geoquery_native_pinned',
              'new_source_cache': '.cache/sources/geoquery_native_pinned',
              'new_scene': 'data/raw/official_validation/geoquery_room',
              'download_cpu_minutes_planning': [5, 20], 'gpu_seconds': 0,
              'existing_environments_modified': False, 'full_training_authorized_by_plan': False,
              'claim': 'Asset preparation only; native import/build/runtime, reference depth and full recipe still require validation.'}
    save(OUT/'native_assets_download_plan.json', result)
    print(json.dumps({k: result[k] for k in ('status','max_network_bytes','maximum_planned_requests_bytes','package_payload_bytes','room_image_payload_bytes')}))


def validate_approval(approval, plan_path):
    if approval.get('human_user_authorized') is not True or approval.get('plan_sha256') != digest(plan_path.read_bytes()):
        raise ValueError('Human approval must bind the exact prepared download plan')
    if approval.get('max_network_bytes') != CAP or approval.get('failed_requests_included') is not True:
        raise ValueError('Missing cumulative source-request cap')


def download():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('Use a CPU allocation for downloads')
    plan_path = OUT/'native_assets_download_plan.json'
    spec = read(plan_path)
    validate_approval(read(OUT/'native_assets_download_approval.json'), plan_path)
    for name, sha in spec['source_sha256'].items():
        if digest((OUT/name).read_bytes()) != sha:
            raise ValueError('Prepared source metadata changed')
    claim = OUT/'native_assets_download_claim.json'
    save(claim, {'job': os.environ['SLURM_JOB_ID'], 'plan_sha256': digest(plan_path.read_bytes())})
    ledger = {'reserved_including_failures': spec['prior_metadata_reserved_bytes'], 'cap': CAP, 'requests': []}
    records = OUT/'native_assets_requests'
    records.mkdir(exist_ok=False)
    def fetch(url, amount, range_spec=None):
        if ledger['reserved_including_failures'] + amount > CAP:
            raise RuntimeError('Cumulative source-request cap reached')
        ledger['reserved_including_failures'] += amount
        row = {'url': url, 'max_bytes_reserved': amount, 'range': range_spec}
        ledger['requests'].append(row)
        save(records/f'{len(ledger["requests"]):04d}_reserved.json', {'request': row, 'cumulative_reserved': ledger['reserved_including_failures']})
        headers = {} if range_spec is None else {'Range': f'bytes={range_spec[0]}-{range_spec[1]}'}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
            if range_spec is not None and (response.status != 206 or response.headers.get('Content-Range') != f'bytes {range_spec[0]}-{range_spec[1]}/{ZIP_SIZE}'):
                raise ValueError('Server must honor exact partial archive request')
            chunks, received = [], 0
            while received < amount:
                block = response.read(min(1 << 20, amount - received))
                if not block:
                    break
                chunks.append(block); received += len(block)
            if range_spec is not None and received != amount:
                raise ValueError('Incomplete source range')
        data = b''.join(chunks)
        row.update(received_bytes=len(data), sha256=digest(data))
        save(records/f'{len(ledger["requests"]):04d}_received.json', row)
        return data
    result = {'status': 'FAILED_NO_AUTOMATIC_RETRY', 'gpu_seconds': 0, 'files': []}
    try:
        for package in spec['packages']:
            target = ROOT/spec['new_package_cache']/package['filename']
            if target.exists():
                data = target.read_bytes()
            else:
                data = fetch(package['url'], package['bytes'])
            if len(data) != package['bytes'] or digest(data) != package['sha256']:
                raise ValueError('Package size/SHA mismatch: ' + package['name'])
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with target.open('xb') as f:f.write(data)
            result['files'].append({'path': str(target.relative_to(ROOT)), 'sha256': digest(data)})
        for source in spec['source_repositories']:
            target = ROOT/spec['new_source_cache']/(source['repository'].replace('/','_')+'_'+source['commit']+'.zip')
            data = fetch(source['url'], source['max_bytes'])
            prefix = source['repository'].split('/')[1]+'-'+source['commit']+'/'
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if any(not name.startswith(prefix) or '..' in PurePosixPath(name).parts for name in archive.namelist()) or archive.testzip():
                    raise ValueError('Invalid pinned source archive')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:stream.write(data)
            result['files'].append({'path': str(target.relative_to(ROOT)), 'sha256': digest(data)})
        byte_range = spec['room_range']
        blob = fetch(byte_range['url'], byte_range['bytes'], (byte_range['start'], byte_range['end']))
        scene = ROOT/spec['new_scene']
        scene.mkdir(parents=True, exist_ok=False)
        for row in image_rows(read(OUT/'reconfusion_room_inventory.json')):
            data = decode_member(blob, byte_range['start'], row)
            target = scene/'images_4'/PurePosixPath(row['name']).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:stream.write(data)
            result['files'].append({'path': str(target.relative_to(ROOT)), 'sha256': digest(data), 'source': row['name']})
        result['status'] = 'ASSETS_DOWNLOADED_NOT_INSTALLED_OR_TRAINED'
    finally:
        result['network_ledger'] = ledger
        save(OUT/'native_assets_download_receipt.json', result)
        print(json.dumps({'status': result['status'], 'files': len(result['files']), 'reserved_bytes': ledger['reserved_including_failures']}))


def test():
    tested = []
    for compression in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', compression=compression) as archive:
            archive.writestr('mipnerf360/room/images_4/test.JPG', b'known_source_bytes'*50)
        with zipfile.ZipFile(buffer) as archive:
            info = archive.infolist()[0]
        row = {'name': info.filename, 'header_offset': info.header_offset, 'bytes': info.file_size,
               'compressed_bytes': info.compress_size, 'crc32': info.CRC, 'method': compression}
        assert decode_member(buffer.getvalue(),0,row) == b'known_source_bytes'*50
        tested.append('native ZIP stored/deflated source decode '+str(compression))
        for key, value in [('name','wrong'),('crc32',0),('bytes',2),('method',99)]:
            changed = {**row,key:value}
            try:decode_member(buffer.getvalue(),0,changed)
            except ValueError:tested.append('reject '+key+' '+str(compression))
            else:raise AssertionError(key)
    try:validate_approval({'human_user_authorized':False},OUT/'native_assets_download_plan.json')
    except ValueError:tested.append('no action without actual human approval')
    else:raise AssertionError('approval')
    print(json.dumps({'status':'PASS','count':len(tested),'tests':tested,'gpu_seconds':0}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['plan','download','test'],required=True)
    {'plan':plan,'download':download,'test':test}[p.parse_args().mode]()
