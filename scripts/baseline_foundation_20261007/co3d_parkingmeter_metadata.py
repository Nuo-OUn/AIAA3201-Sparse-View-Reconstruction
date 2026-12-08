"""CPU-only Co3D parkingmeter annotations and ZIP directory cost planning.

No RGB, mask or depth payload is fetched. Exact native seed-0 debug selection is
computed from the full annotation metadata, with independent selection replay.
"""
import ast
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import random
import struct
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/neural_official_plan'
OUT = BASE / 'co3d_metadata'
RAW = ROOT / 'data/raw/official_validation/neural/co3dv2_metadata'
SRC = BASE / 'sources/vggt-evaluation/evaluation'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def fetch(url, start, end, total, etag):
    request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'If-Match': etag})
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{total}':
            raise ValueError('Exact bounded metadata range not honored')
        payload = response.read(end - start + 2)
    if len(payload) != end - start + 1:
        raise ValueError('Metadata range length differs')
    return payload


def main():
    import numpy as np
    if (OUT / 'parkingmeter_plan.json').exists():
        raise FileExistsError('Retain previous plan')
    preflight = json.loads((OUT / 'parkingmeter_preflight.json').read_text())
    annotation_meta, archive_meta = preflight['rows']
    if annotation_meta['size'] != 2107133 or archive_meta['directory_bytes'] != 5809923:
        raise ValueError('Reviewed metadata transfer size changed')
    blob = fetch(annotation_meta['url'], 0, annotation_meta['size'] - 1,
                 annotation_meta['size'], annotation_meta['etag'])
    annotation_zip = RAW / 'parkingmeter_000.zip'
    annotation_zip.parent.mkdir(parents=True, exist_ok=True)
    with annotation_zip.open('xb') as stream:
        stream.write(blob)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        inventory = [{'name': p.filename, 'bytes': p.file_size, 'compressed_bytes': p.compress_size, 'crc32': p.CRC} for p in archive.infolist()]
        required = ['parkingmeter/frame_annotations.jgz', 'parkingmeter/sequence_annotations.jgz',
                    'parkingmeter/set_lists/set_lists_fewview_dev.json']
        extracted = []
        for name in required:
            info = archive.getinfo(name)
            if info.file_size > 16 * 1024 * 1024 or '..' in PurePosixPath(name).parts:
                raise ValueError('Unexpected metadata member')
            payload = archive.read(info)
            path = RAW / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(payload)
            extracted.append({'name': name, 'bytes': len(payload), 'sha256': sha(payload), 'crc32': info.CRC})
    start = archive_meta['directory_offset']
    directory = fetch(archive_meta['url'], start, start + archive_meta['directory_bytes'] - 1,
                      archive_meta['size'], archive_meta['etag'])
    end = struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, archive_meta['count'], archive_meta['count'], len(directory), 0, 0)
    with zipfile.ZipFile(io.BytesIO(directory + end)) as archive:
        infos = archive.infolist()
    rows = [{'name': p.filename, 'bytes': p.file_size, 'compressed_bytes': p.compress_size,
             'header_offset': p.header_offset, 'crc32': p.CRC, 'compression': p.compress_type} for p in infos]
    if len(rows) != archive_meta['count'] or any('..' in PurePosixPath(r['name']).parts or PurePosixPath(r['name']).is_absolute() for r in rows):
        raise ValueError('Invalid archive directory')
    write(OUT / 'parkingmeter_001.index.json', {'source': archive_meta, 'directory_sha256': sha(directory), 'members': rows})
    with (OUT / 'parkingmeter_001.central_directory.bin').open('xb') as stream:
        stream.write(directory)
    annotations = OUT / 'annotations'
    annotations.mkdir()
    source = SRC / 'preprocess_co3d.py'
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'process_poses')
    namespace = {'osp': os.path, 'json': json, 'gzip': gzip}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    namespace['process_poses'](str(RAW), 'parkingmeter', str(annotations), .5)
    with gzip.open(annotations / 'parkingmeter_test.jgz', 'rt') as stream:
        native = json.load(stream)
    with gzip.open(RAW / 'parkingmeter/frame_annotations.jgz', 'rt') as stream:
        original_frames = json.load(stream)
    with gzip.open(RAW / 'parkingmeter/sequence_annotations.jgz', 'rt') as stream:
        original_sequences = json.load(stream)
    subsets = json.loads((RAW / 'parkingmeter/set_lists/set_lists_fewview_dev.json').read_text())
    quality = {r['sequence_name']: r['viewpoint_quality_score'] for r in original_sequences}
    frame_map = {(r['sequence_name'], r['frame_number']): r for r in original_frames}
    independent = {}
    for sequence, number, filename in subsets['test']:
        if quality[sequence] <= .5:
            continue
        frame = frame_map[(sequence, number)]
        independent.setdefault(sequence, []).append({'filepath': filename, **{k: frame['viewpoint'][k] for k in ('R', 'T', 'focal_length', 'principal_point')}})
    if native != independent:
        raise ValueError('Independent preprocessing does not match exact native function')
    random.seed(0)
    np.random.seed(0)
    sequence_names = sorted(native)
    if len(sequence_names) >= 10:
        sequence_names = random.sample(sequence_names, 10)
    sequence_names.sort()
    selected = []
    skipped = []
    for name in sequence_names:
        frames = native[name]
        if len(frames) < 50 or any(sum(r['T']) > 1e5 for r in frames):
            skipped.append({'name': name, 'frames': len(frames), 'reason': 'native min_num_images or translation guard'})
            continue
        ids = np.random.choice(len(frames), 10, replace=False)
        selected.append({'sequence': name, 'frame_indices': ids.tolist(), 'eligible_frames': len(frames), 'filenames': [frames[i]['filepath'] for i in ids]})
    python_rng, numpy_rng = random.Random(0), np.random.RandomState(0)
    independent_sequences = sorted(independent)
    if len(independent_sequences) >= 10:
        independent_sequences = sorted(python_rng.sample(independent_sequences, 10))
    replay = []
    for name in independent_sequences:
        frames = independent[name]
        if len(frames) < 50 or any(sum(r['T']) > 1e5 for r in frames):
            continue
        ids = numpy_rng.choice(len(frames), 10, replace=False)
        replay.append((name, ids.tolist(), [frames[i]['filepath'] for i in ids]))
    if replay != [(r['sequence'], r['frame_indices'], r['filenames']) for r in selected]:
        raise ValueError('Independent RNG replay differs')
    lookup = {r['name']: r for r in rows}
    exact_members = []
    for group in selected:
        for name in group['filenames']:
            row = lookup[name]
            position = row['header_offset']
            header = fetch(archive_meta['url'], position, position + 29, archive_meta['size'], archive_meta['etag'])
            fields = struct.unpack('<4s5H3L2H', header)
            if fields[0] != b'PK\x03\x04' or fields[2] & 1 or fields[3] != row['compression']:
                raise ValueError('Invalid local header')
            overhead = 30 + fields[-2] + fields[-1]
            exact_members.append({**row, 'header_bytes': overhead, 'exact_range_bytes': overhead + row['compressed_bytes'],
                                  'exact_end': position + overhead + row['compressed_bytes'] - 1})
    result = {'status': 'EXACT_DEBUG_SELECTION_COSTED_NO_IMAGES_DOWNLOADED', 'utc': datetime.now(timezone.utc).isoformat(),
              'official_eval_commit': '4b8be14b574b58c91ecd699122daf3d8004901d4',
              'source_sha256': {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (Path(__file__), source, SRC / 'test_co3d.py')},
              'metadata_downloaded_bytes_this_script': len(blob) + len(directory) + 30 * len(exact_members),
              'metadata_preflight_bytes': sum(r['metadata_bytes'] for r in preflight['rows']),
              'annotation_archive_sha256': sha(blob), 'annotation_members': inventory, 'required_metadata': extracted,
              'native_process_poses_ast_only': True, 'independent_preprocessing_exact': True, 'independent_rng_replay_exact': True,
              'eligible_test_sequences_before_fast_sampling': len(native), 'selected_sequences_before_eligibility_guards': sequence_names,
              'selected': selected, 'skipped': skipped, 'selected_image_count': len(exact_members),
              'selected_range_download_bytes': sum(r['exact_range_bytes'] for r in exact_members),
              'selected_uncompressed_bytes': sum(r['bytes'] for r in exact_members), 'selected_members': exact_members,
              'protocol': '--debug --fast_eval --seed 0 --min_num_images 50 --num_frames 10; no --use_ba; preserve full annotations and all selected sequence directories',
              'full_41_category_reuse_note': 'This debug parkingmeter selection starts both RNGs at seed0. Full quick benchmark reaches parkingmeter after26 categories, with continuous RNG state; need all metadata to determine that distinct selection.',
              'image_payload_download_authorized': False, 'gpu_submitted': False}
    write(OUT / 'parkingmeter_plan.json', result)
    print(json.dumps({k: v for k, v in result.items() if k in ('status', 'metadata_downloaded_bytes_this_script', 'eligible_test_sequences_before_fast_sampling', 'selected_image_count', 'selected_range_download_bytes', 'selected_uncompressed_bytes')}))


if __name__ == '__main__':
    main()
