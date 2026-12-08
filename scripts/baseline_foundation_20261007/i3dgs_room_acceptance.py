"""Independent CPU evidence checks around the frozen native i3dgs room run.

prepare writes criteria before reading any outcome. check never changes the
official model, renders, metrics, source code, or protocol.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/i3dgs_official_room'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def prepare():
    criteria = {
        'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'One pinned native room run, file/protocol/computation coverage; not paper quality equivalence or all configurations',
        'structural_gates': ['native_summary status NATIVE_COMPLETE', 'exactly 311 input names/order/split',
            'zero test Gaussian updates', 'all 39 expected test RGB outputs present, no unexpected names',
            'native metrics.csv has one room row with finite PSNR/SSIM/LPIPS and time',
            'saved test exposure equals nearest retained train exposure mean',
            'all actual test images decode as RGB 1557x1038'],
        'float32_exposure_tolerance': '4 * float32 eps * max(1, maximum absolute matrix element); independent arithmetic rounding bound, not tuned to outcome',
        'score_threshold': None,
        'quality_reproduction': 'UNVERIFIED without an author room numeric/reference output and repeat/version evidence; dataset-average paper number is not a room acceptance target',
        'metrics_details': {'PSNR': 'per-image RGB MSE over all pixels, then arithmetic frame mean',
            'SSIM': 'fused_ssim(train=False)', 'LPIPS': 'lpips 0.1.4 VGG, [0,1] RGB, normalize=False',
            'pairing': 'same sorted filename, every eighth image', 'missing_render': 'official metrics substitutes black image; report coverage independently',
            'resize': 'cv2.INTER_AREA only if predicted decoded dimensions differ',
            'saved_image': 'Native room paths retain .JPG; uint8 clamp/truncate and JPEG quality100, not PNG',
            'aggregation_precision': 'native CSV rounds each aggregate to 4 decimals; retain metadata float metrics separately'},
        'limitations': ['native float evaluation and saved JPEG evaluation use different image values',
            'paper MixVPR differs from public code MegaLoc by official licensing substitution',
            'native test RGB participates in pose matching and photometric pose refinement; distinct from strict project protocol',
            'A40 walltime cannot be directly compared to paper RTX4090 normalized timing',
            'release lacks exact paper-run code/environment manifest and per-room published numbers'],
        'source_sha256': sha(Path(__file__)),
        'input_manifest_sha256': sha(OUT / 'input_manifest.json'),
    }
    write(OUT / 'acceptance_predeclared.json', criteria)
    print(json.dumps({'status': 'PREDECLARED', 'scope': criteria['scope']}))


def check():
    import numpy as np
    from PIL import Image
    criteria = read(OUT / 'acceptance_predeclared.json')
    if sha(Path(__file__)) != criteria['source_sha256'] or sha(OUT / 'input_manifest.json') != criteria['input_manifest_sha256']:
        raise ValueError('Frozen assessment script/input changed')
    manifest = read(OUT / 'input_manifest.json')
    native = read(OUT / 'native_summary.json')
    events = read(OUT / 'events.json')
    sidecar = read(OUT / 'exposure_sidecar.json')
    expected = [r['name'] for r in manifest['files'] if r.get('native_is_test')]
    model = OUT / 'model/MipNeRF360U/room'
    actual = sorted(p.name for p in (model / 'test_images').iterdir() if p.is_file())
    decoded = []
    for name in sorted(set(expected) & set(actual)):
        path = model / 'test_images' / name
        with Image.open(path) as im:
            im.load()
            decoded.append({'name': name, 'format': im.format, 'size': list(im.size), 'mode': im.mode, 'sha256': sha(path)})
    csv = OUT / 'model/metrics.csv'
    lines = [line.strip() for line in csv.read_text().splitlines() if line.strip()]
    values = None
    if len(lines) == 1:
        fields = lines[0].split(',')
        if len(fields) == 4:
            values = [float(x) for x in fields[:3]]
    exposure = []
    frames = sidecar['keyframes']
    for i, row in enumerate(frames):
        if not row['is_test']:
            continue
        before = next((r for r in reversed(frames[:i]) if not r['is_test']), None)
        after = next((r for r in frames[i + 1:] if not r['is_test']), None)
        neighbors = [r for r in (before, after) if r is not None]
        actual_matrix = np.array(row['colour_corr'], dtype=np.float64)
        if not neighbors:
            exposure.append({'name': row['name'], 'status': 'UNVERIFIED', 'reason': 'No train exposure neighbor'})
            continue
        predicted = sum(np.array(r['colour_corr'], dtype=np.float64) for r in neighbors) / len(neighbors)
        difference = float(np.max(np.abs(predicted - actual_matrix)))
        bound = 4 * np.finfo(np.float32).eps * max(1., float(np.max(np.abs(predicted))))
        exposure.append({'name': row['name'], 'neighbors': [r['name'] for r in neighbors],
                         'max_abs_difference': difference, 'arithmetic_bound': bound,
                         'status': 'PASS' if math.isfinite(difference) and difference <= bound else 'FAIL'})
    gates = {
        'native_complete': native['status'] == 'NATIVE_COMPLETE',
        'input_names_order_split': native['input_order_exact'] and native['native_test_split_exact'] and sum(e['kind'] == 'input_seen' for e in events) == 311,
        'no_test_gaussian_update': native['test_gaussian_updates'] == 0,
        'test_outputs_exact': actual == sorted(expected) and len(expected) == 39,
        'decoded_rgb_dimensions': len(decoded) == 39 and all(r['size'] == [1557, 1038] and r['mode'] == 'RGB' for r in decoded),
        'finite_csv': values is not None and all(math.isfinite(v) for v in values),
        'exposure_from_train_neighbors': len(exposure) == 39 and all(r['status'] == 'PASS' for r in exposure),
    }
    result = {'status': 'PASS' if all(gates.values()) else 'FAIL', 'scope': criteria['scope'], 'gates': gates,
              'quality_reproduction': 'UNVERIFIED', 'native_csv_metrics': dict(zip(('PSNR', 'SSIM', 'LPIPS_VGG_raw01'), values)) if values else None,
              'missing_test_images': sorted(set(expected) - set(actual)), 'unexpected_test_images': sorted(set(actual) - set(expected)),
              'metadata_metrics': {k: v for k, v in read(model / 'metadata.json').items() if k in ('PSNR', 'SSIM', 'LPIPS', 'time', 'num keyframes', 'R\u00b0', 't')},
              'decoded_images': decoded, 'exposure_checks': exposure,
              'events_counts': dict(Counter(e['kind'] for e in events)),
              'criteria_sha256': sha(OUT / 'acceptance_predeclared.json'), 'csv_sha256': sha(csv)}
    write(OUT / 'independent_acceptance.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('decoded_images', 'exposure_checks')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'check'), required=True)
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else check()
