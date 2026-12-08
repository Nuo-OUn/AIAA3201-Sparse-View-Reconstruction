"""Per-frame saved-image metric evidence using pinned native i3dgs primitives.

Runs in a separate process after the original metrics CLI. It does not render,
train, fit exposures, change image encoding, or skip unregistered test frames.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/i3dgs_official_room'
VENDOR = ROOT / 'vendor/i3dgs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def prepare():
    criteria = {'prepared_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Saved native JPEG per-frame metric trace; current i3dgs official metric primitives',
                'source_sha256': sha(Path(__file__)),
                'native_sources': {str(p.relative_to(ROOT)): sha(p) for p in (VENDOR / 'utils.py', VENDOR / 'scripts/train_eval_all.py')},
                'input_manifest_sha256': sha(OUT / 'input_manifest.json'),
                'same_output_criterion': 'Each per-frame finite; all 39 exact test filenames accounted for; independently recomputed mean formatted .4f must exactly equal original metrics.csv .4f string. Difference means unresolved numerical/configuration discrepancy, not baseline implementation FAIL.',
                'settings': {'range': '[0,1]', 'LPIPS': 'vgg normalize=False', 'SSIM': 'fused_ssim train=False',
                             'missing_render': 'zeros_like decoded reference', 'resize': 'cv2.INTER_AREA to reference only if dimensions differ',
                             'exposure': 'None fitted here; saved native images already include native harmonized correction'},
                'resources': 'A40 x1, expected below 2 GPU minutes after allocation; no download; no change to installed dependency versions'}
    write(OUT / 'per_frame_metrics_predeclared.json', criteria)
    print(json.dumps({'status': 'PREDECLARED', 'scope': criteria['scope']}))


def run():
    criteria = read(OUT / 'per_frame_metrics_predeclared.json')
    if criteria['source_sha256'] != sha(Path(__file__)) or criteria['input_manifest_sha256'] != sha(OUT / 'input_manifest.json'):
        raise ValueError('Frozen metric code/input manifest changed')
    for rel, digest in criteria['native_sources'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Native metric source changed')
    if (OUT / 'per_frame_metrics.json').exists():
        raise FileExistsError('Keep prior metric evidence')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU allocation required')
    sys.path.insert(0, str(VENDOR))
    import cv2
    import numpy as np
    import torch
    import lpips
    from fused_ssim import fused_ssim
    from utils import psnr
    if not torch.cuda.is_available():
        raise RuntimeError('Allocated CUDA required')
    backbone = ROOT / '.cache/torch/hub/checkpoints/vgg16-397923af.pth'
    if not backbone.is_file() or backbone.stat().st_size != 553433881:
        raise ValueError('Approved CPU VGG cache absent')
    import urllib.request
    def blocked(*args, **kwargs):
        raise RuntimeError('GPU downloads prohibited')
    urllib.request.urlopen = blocked
    torch.hub.download_url_to_file = blocked
    begin = time.monotonic()
    perceptual = lpips.LPIPS(net='vgg').cuda()
    rows = []
    inputs = read(OUT / 'input_manifest.json')
    targets = [r for r in inputs['files'] if r.get('native_is_test')]
    render_dir = OUT / 'model/MipNeRF360U/room/test_images'
    for target in targets:
        path = Path(target['local_path'])
        gt_image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        predicted_path = render_dir / target['name']
        raw = cv2.imread(str(predicted_path)) if predicted_path.exists() else None
        missing = raw is None
        image = np.zeros_like(gt_image) if missing else cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        resized = image.shape != gt_image.shape
        before = list(image.shape)
        if resized:
            image = cv2.resize(image, (gt_image.shape[1], gt_image.shape[0]), interpolation=cv2.INTER_AREA)
        image = torch.from_numpy(image).permute(2, 0, 1).cuda().float() / 255
        gt_image = torch.from_numpy(gt_image).permute(2, 0, 1).cuda().float() / 255
        mask = torch.ones_like(gt_image[0].bool()).expand_as(image)
        image *= mask
        values = {'PSNR': float(psnr(image[mask], gt_image[mask])),
                  'SSIM': float(fused_ssim(image[None], gt_image[None], train=False).item()),
                  'LPIPS_VGG_raw01': float(perceptual(image, gt_image).item())}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('Nonfinite per-frame metric')
        rows.append({'name': target['name'], 'reference_sha256': sha(path),
                     'prediction_sha256': None if missing else sha(predicted_path),
                     'missing_scored_black': missing, 'resized': resized,
                     'decoded_prediction_shape': before, 'metrics': values})
    torch.cuda.synchronize()
    if len(rows) != 39:
        raise ValueError('Expected all 39 frames')
    means = {key: sum(r['metrics'][key] for r in rows) / len(rows) for key in rows[0]['metrics']}
    native_csv = OUT / 'model/metrics.csv'
    fields = native_csv.read_text().strip().split(',')
    if len(fields) != 4:
        raise ValueError('Expected single-scene native metrics CSV')
    comparison = {key: {'per_frame_mean': means[key], 'native_csv': float(fields[i]),
                        'absolute_difference_to_rounded_csv': abs(means[key] - float(fields[i])),
                        'rounded_exact': f'{means[key]:.4f}' == fields[i].strip()}
                  for i, key in enumerate(('PSNR', 'SSIM', 'LPIPS_VGG_raw01'))}
    result = {'status': 'PASS' if all(r['rounded_exact'] for r in comparison.values()) else 'UNVERIFIED_NUMERICAL_DIFFERENCE',
              'scope': criteria['scope'], 'job_id': os.environ['SLURM_JOB_ID'],
              'seconds': time.monotonic() - begin, 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'tf32': {'matmul': torch.backends.cuda.matmul.allow_tf32, 'cudnn': torch.backends.cudnn.allow_tf32},
              'comparison': comparison, 'frames': rows, 'criteria_sha256': sha(OUT / 'per_frame_metrics_predeclared.json'),
              'native_csv_sha256': sha(native_csv), 'paper_quality_equivalence': 'UNVERIFIED'}
    write(OUT / 'per_frame_metrics.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'frames'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('prepare', 'run'), required=True)
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run()
