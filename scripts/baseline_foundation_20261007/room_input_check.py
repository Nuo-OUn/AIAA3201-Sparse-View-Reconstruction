"""CPU-only official room input checks after the approved subset download.

Uses the pinned native 3DGS binary reader, independently reads every JPEG, and
records the resolution relationship without rewriting intrinsics or images.
"""
import hashlib
import json
import math
from pathlib import Path
import runpy
import time
import zlib

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
RAW = ROOT / 'data/raw/official_validation/mipnerf360'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from PIL import Image
    started = time.monotonic()
    receipt_path = BASE / 'asset_inventory/room_download.json'
    receipt = json.loads(receipt_path.read_text())
    output = BASE / 'asset_inventory/room_cpu_native_checks.json'
    if output.exists():
        raise FileExistsError('Preserve previous checks')
    if receipt['status'] != 'VERIFIED' or len(receipt['files']) != 314:
        raise ValueError('Verified exact approved subset required')
    loader_path = ROOT / 'vendor/gaussian-splatting/scene/colmap_loader.py'
    native = runpy.run_path(str(loader_path))
    folder = RAW / 'room/sparse/0'
    cameras = native['read_intrinsics_binary'](str(folder / 'cameras.bin'))
    images = native['read_extrinsics_binary'](str(folder / 'images.bin'))
    image_by_name = {x.name: x for x in images.values()}
    if len(image_by_name) != 311 or len(images) != 311:
        raise ValueError('Expected 311 unique native image records')
    rows = []
    for row in receipt['files']:
        path = RAW / row['name']
        payload = path.read_bytes()
        if (len(payload) != row['bytes'] or zlib.crc32(payload) != row['crc32']
                or hashlib.sha256(payload).hexdigest() != row['sha256']):
            raise ValueError('Downloaded bytes differ: ' + row['name'])
        if not row['name'].startswith('room/images_2/'):
            continue
        with Image.open(path) as im:
            im.load()
            width, height = im.size
            mode = im.mode
        if mode != 'RGB' or width < 1 or height < 1:
            raise ValueError('Unexpected JPEG mode/dimensions')
        image = image_by_name[path.name]
        camera = cameras[image.camera_id]
        qnorm = math.sqrt(sum(float(x) ** 2 for x in image.qvec))
        values = [*image.qvec, *image.tvec, *camera.params]
        if not all(math.isfinite(float(x)) for x in values) or abs(qnorm - 1) > 1e-8:
            raise ValueError('Invalid native camera or quaternion')
        rows.append({'name': path.name, 'image_size': [width, height],
                     'camera_id': int(image.camera_id), 'camera_model': camera.model,
                     'native_camera_size': [int(camera.width), int(camera.height)],
                     'image_over_camera_scale': [width / camera.width, height / camera.height],
                     'quaternion_norm': qnorm, 'full_jpeg_decode': 'PASS',
                     'receipt_sha_crc_size': 'PASS'})
    if sorted(r['name'] for r in rows) != sorted(image_by_name):
        raise ValueError('Native camera/JPEG filename mapping differs')
    train = json.loads((BASE / 'official_gs_room/input_manifest.json').read_text())
    incremental = json.loads((BASE / 'i3dgs_official_room/input_manifest.json').read_text())
    if len(train['train_names']) != 272 or len(train['test_names']) != 39 or len(incremental['files']) != 314:
        raise ValueError('Bound protocol counts differ')
    result = {'status': 'PASS', 'scope': 'Input integrity, native binary decoding, exact names, RGB decode and declared split; not pose quality or trained benchmark reproduction',
              'criteria': {'size_crc_sha': 'exact', 'image_names': 'exact 311 unique matched names',
                           'image_mode': 'RGB', 'finite_native_pose_intrinsics': True,
                           'quaternion_norm_absolute_tolerance': 1e-8,
                           'official_split': '272 train / 39 test, sorted names index % 8'},
              'source_sha256': sha(Path(__file__)), 'native_reader_sha256': sha(loader_path),
              'download_receipt_sha256': sha(receipt_path), 'seconds': time.monotonic() - started,
              'image_count': len(rows), 'camera_count': len(cameras),
              'coordinate_note': 'Native COLMAP world-to-camera qvec/tvec retained. Report resolution ratios; no crop, resize, pose or intrinsic rewriting performed.',
              'images': rows}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'images'}))


if __name__ == '__main__':
    main()
