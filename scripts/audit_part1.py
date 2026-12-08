"""Read-only, train-RGB-only diagnosis of completed Part 1 snapshots.

This is not a benchmark and never changes model, intrinsics or alignment.
Three fixed training views expose the effect of replacing pose and/or K with
the independent evaluator's reference. Outputs live outside formal runs.
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.evaluate import NativeEvaluator, load_verified_reference, prepare_evaluation, validate_snapshot
from p4.geometry import Sim3, invert_pose, read_colmap_text, transform_w2c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/diagnostic/implementation_audit_20261007')
    parser.add_argument('--runs-root', type=Path, default=ROOT / 'runs/part1')
    parser.add_argument('--scenes', nargs='+', default=['Waymo-405841', 'DL3DV-2', 'Re10k-1'])
    parser.add_argument('--methods', nargs='+', default=['colmap', 'vggt', 'vggt_omega'])
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'runs/diagnostic').resolve()):
        raise ValueError('Diagnostic output must be under runs/diagnostic')
    receipt = {'schema_version': 1, 'diagnostic': True, 'rgb_scope': 'three_fixed_training_views_only',
               'model_updates': False, 'test_rgb_accessed': False,
               'script_sha256': sha256(__file__), 'implementation_sha256': {
                   name: sha256(ROOT / name) for name in
                   ['p4/train.py', 'p4/evaluate.py', 'p4/geometry.py', 'p4/data.py']}}
    report = {'status': 'running', **receipt, 'cases': []}
    started = time.perf_counter()
    for scene in args.scenes:
        prepared = ROOT / 'data/prepared' / scene
        manifest = load_json(prepared / 'manifest.json')
        reference, _ = load_verified_reference(prepared, manifest)
        refs = {f['image_name']: f for f in reference['frames']}
        frames = {f['image_name']: f for f in manifest['frames']}
        for method in args.methods:
            base = args.runs_root / scene / method
            dataset, model_path = base / 'dataset', base / 'gs'
            out = args.output / scene / method
            out.mkdir(parents=True, exist_ok=True)
            if (out / 'summary.json').exists():
                raise ValueError('Choose a fresh audit output namespace; existing evidence is preserved')
            plan = prepare_evaluation(prepared, dataset, 'validation')
            alignment = Sim3(**plan['alignment']['estimated_to_reference'])
            model = read_colmap_text(dataset / 'sparse/0')
            images = {im.name: im for im in model.images.values()}
            names = sorted(images, key=lambda n: frames[n]['original_index'])
            selected = [names[i] for i in sorted(set([0, len(names)//2, len(names)-1]))]
            assert all(frames[n]['split'] == 'train' for n in selected)
            ply, metadata, config = validate_snapshot(model_path, dataset, 30000)
            evaluator = NativeEvaluator(ply, metadata, config)
            rows = []
            for frame_index, name in enumerate(selected):
                frame, ref, estimated = frames[name], refs[name], images[name]
                path = prepared / frame['processed_path']
                assert sha256(path) == frame['processed_sha256']
                rgb = np.asarray(Image.open(path).convert('RGB'))
                cam = model.cameras[estimated.camera_id]
                ref_k = np.asarray(ref['K_processed'], dtype=float).copy()
                ref_k[:2, 2] += .5
                ref_pose = transform_w2c(invert_pose(ref['c2w']), alignment.inverse())
                alternatives = {
                    'native_pose_native_K': (estimated.w2c, cam.K),
                    'native_pose_reference_K': (estimated.w2c, ref_k),
                    'reference_pose_native_K': (ref_pose, cam.K),
                    'reference_pose_reference_K': (ref_pose, ref_k),
                }
                if frame_index == 0:
                    Image.fromarray(rgb).save(out / 'training_target.png')
                for label, (pose, k) in alternatives.items():
                    pixels, metrics = evaluator.frame({'model_w2c': pose, 'K_colmap': k,
                        'width': cam.width, 'height': cam.height}, rgb)
                    rows.append({'image_name': name, 'mode': label, **metrics})
                    if frame_index == 0:
                        Image.fromarray(pixels).save(out / (label + '.png'))
            means = {mode: {key: float(np.mean([r[key] for r in rows if r['mode'] == mode]))
                           for key in ['psnr_db', 'ssim', 'lpips_alex']}
                     for mode in alternatives}
            result = {'status': 'complete', **receipt, 'scene': scene, 'method': method,
                      'dataset': str(dataset), 'ply_sha256': metadata['ply_sha256'],
                      'training_protocol_hash': metadata['protocol_hash'],
                      'selected_training_names': selected, 'alignment': plan['alignment'],
                      'rows': rows, 'means': means}
            atomic_json(out / 'summary.json', result)
            report['cases'].append({'scene': scene, 'method': method, 'means': means,
                                    'summary': str(out / 'summary.json')})
            atomic_json(args.output / 'summary.json', report)
            print(scene, method, means, flush=True)
            del evaluator
            gc.collect()
            import torch
            torch.cuda.empty_cache()
    report.update(status='complete', wall_seconds=time.perf_counter()-started)
    atomic_json(args.output / 'summary.json', report)


if __name__ == '__main__':
    main()
