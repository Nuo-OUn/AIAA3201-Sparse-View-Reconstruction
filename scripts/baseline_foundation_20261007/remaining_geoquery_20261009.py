"""Complete the fixed-input backend/depth factorial, without training or tuning."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import sys
import time

from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OLD = ROOT / 'runs/baseline_foundation_20261007/geoquery_depth_control_v2'
OUT = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/geoquery_factorial'
VARIANTS = [('base', 'graphdeco', 'gs'), ('base_repeat', 'graphdeco', 'gs'),
            ('backend_only', 'gsplat', 'gs'), ('depth_only', 'graphdeco', 'da3'),
            ('backend_and_depth', 'gsplat', 'da3')]


def prepare():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    import numpy as np
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=False)
    c = read(OLD / 'criteria.json')
    hashes = c['source_and_input_sha256'].copy()
    for p, digest in hashes.items():
        if sha(ROOT / p) != digest:
            raise ValueError('Prior source/input changed: ' + p)
    for case in c['cases']:
        scene = case['scene']
        depthdir = OLD / 'depth_gpu_v1' / scene
        summary = read(depthdir / 'summary.json')
        if summary['status'] != 'PASS' or sha(depthdir / 'reference_depth.npy') != summary['depth_sha256']:
            raise ValueError('Prior independently checked TRAIN-only depth required')
        folder = ROOT / case['rendering']
        ref = folder / (case['reference']['prefix'] + '.png')
        paths = [ref, folder / (case['reference']['prefix'] + '_depth.npy'),
                 depthdir / 'reference_depth.npy', depthdir / 'summary.json',
                 *[ROOT / p for p in case['backend_RGB'].values()]]
        for p in paths:
            hashes[str(p.relative_to(ROOT))] = sha(p)
        size = Image.open(ref).size
        for p in paths:
            if p.suffix == '.npy':
                d = np.load(p)
                if d.shape != (size[1], size[0]) or not np.isfinite(d).all() or not (d >= 0).all() or not (d > 0).any():
                    raise ValueError('Depth geometry or validity changed')
    # Check original receipts before adding this wrapper; no re-extraction/download.
    for p, digest in hashes.items():
        if sha(ROOT / p) != digest:
            raise ValueError('Frozen source/input changed: ' + p)
    for p in [Path(__file__), OLD / 'criteria.json', ROOT / 'configs/part3.json']:
        if p.exists():
            hashes[str(p.relative_to(ROOT))] = sha(p)
    save(OUT / 'criteria.json', {
        'cases': c['cases'], 'source_and_input_sha256': hashes, 'variants': VARIANTS,
        'seed': 12026, 'same_reference_RGB_K_c2w_prompt': True,
        'acceptance': 'Correct frozen inputs/outputs, finite complete valid images. Report differences and factorial interaction relative to native repeat; no image quality acceptance threshold.',
        'depth_contract': 'Prior independent DA3 camera-z/ray/scale checks reused; GS estimated depth is a different source, not presumed equivalent.',
        'heldout_RGB': False, 'reference_poses': False, 'formal_protocol_changed': False,
        'expected_GPU_minutes': [1, 4], 'GPU_hard_seconds': 300,
        'claim': 'Three fixed first queries only, interface/factor isolation, no benchmark or full closed-loop equivalence.'})
    print('GeoQuery 3-scene 5-variant factorial CPU preparation PASS')


def gpu():
    import numpy as np
    from PIL import Image
    import torch
    from p4.part3 import config
    from p4.part3.views import load_geoquery, verify_assets
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Allocated A40 required')
    c = read(OUT / 'criteria.json')
    for p, digest in c['source_and_input_sha256'].items():
        if sha(ROOT / p) != digest:
            raise ValueError('Frozen source/input changed: ' + p)
    dest = OUT / 'gpu'
    dest.mkdir(exist_ok=False)
    import urllib.request
    def no_network(*a, **kw):
        raise RuntimeError('GPU run forbids downloads')
    urllib.request.urlopen = no_network
    torch.hub.download_url_to_file = no_network
    start = time.monotonic()
    cfg = config()
    root, digest = verify_assets()
    model = load_geoquery(cfg, root)
    rows = []
    for case in c['cases']:
        scene = case['scene']
        out = dest / scene
        out.mkdir()
        folder = ROOT / case['rendering']
        reference = Image.open(folder / (case['reference']['prefix'] + '.png')).convert('RGB')
        depths = {'gs': np.load(folder / (case['reference']['prefix'] + '_depth.npy')).astype(np.float32),
                  'da3': np.load(OLD / 'depth_gpu_v1' / scene / 'reference_depth.npy').astype(np.float32)}
        targets = {k: Image.open(ROOT / p).convert('RGB') for k, p in case['backend_RGB'].items()}
        k = np.asarray(case['view']['K'], np.float32)
        k[:2, 2] -= .5
        rp = np.linalg.inv(np.asarray(case['reference']['w2c'], float)).astype(np.float32)
        tp = np.linalg.inv(np.asarray(case['view']['w2c'], float)).astype(np.float32)
        images, transport = {}, {}
        for name, backend, depthname in VARIANTS:
            random.seed(12026); np.random.seed(12026); torch.manual_seed(12026); torch.cuda.manual_seed_all(12026)
            depth = depths[depthname]
            result, seconds = model.sample(target_image=targets[backend], reference_image=reference,
                reference_depth=depth.copy(), K=k.copy(), reference_pose=rp.copy(), target_pose=tp.copy(), prompt=cfg['geoquery']['prompt'])
            result.save(out / (name + '.png'))
            a = np.asarray(result)
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or not np.isfinite(a).all():
                raise ValueError('Invalid RGB result')
            images[name] = a.astype(np.int16)
            transport[name] = {'target_rgb_sha256': sha(ROOT / case['backend_RGB'][backend]),
                'reference_rgb_sha256': sha(folder / (case['reference']['prefix'] + '.png')),
                'depth_array_sha256': hashlib.sha256(depth.tobytes()).hexdigest(), 'K': k.tolist(),
                'reference_c2w': rp.tolist(), 'target_c2w': tp.tolist(), 'seed': 12026, 'prompt': cfg['geoquery']['prompt'],
                'native_sample_seconds': float(seconds), 'output_sha256': sha(out / (name + '.png'))}
        def stats(a):
            return {'mean_abs_uint8': float(np.abs(a).mean()), 'max_abs_uint8': int(np.abs(a).max()),
                    'changed_fraction': float(np.mean(a != 0))}
        row = {'scene': scene, 'status': 'PASS_FIXED_INPUT_FACTORIAL_INTERFACE', 'transport': transport,
            'differences_vs_base': {n: stats(a - images['base']) for n, a in images.items() if n != 'base'},
            'factor_interaction': stats(images['backend_and_depth'] - images['backend_only'] - images['depth_only'] + images['base']),
            'claim': 'Output sensitivity only. Nonzero interaction is permitted and is not a bug or quality score.'}
        save(out / 'summary.json', row)
        rows.append(row)
    save(dest / 'summary.json', {'status': 'PASS_FIXED_INPUT_FACTORIAL_INTERFACE', 'cases': rows,
        'wall_seconds': time.monotonic() - start, 'job_id': os.environ['SLURM_JOB_ID'], 'assets': digest,
        'official_reproduction': 'UNVERIFIED_NUMERICAL_EQUIVALENCE', 'no_training': True, 'no_heldout_RGB': True})
    print('GeoQuery factorial complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare', 'gpu'])
    {'prepare': prepare, 'gpu': gpu}[p.parse_args().mode]()
