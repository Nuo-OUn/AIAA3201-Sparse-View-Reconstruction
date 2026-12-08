"""Isolated official finetune diagnostic; do not change the project protocol."""
import argparse
from collections import Counter
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time

import i3dgs_foundation as frozen
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/i3dgs'
CASES = ('re10k_full_strict', 're10k_sparse_strict')
EPOCHS = (1, 10, 100)


def prepare():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU preparation allocation required')
    OUT.mkdir(parents=True, exist_ok=False)
    identities = frozen.source_identity()
    manifests = {}
    for case in CASES:
        old = frozen.HOME / case
        manifest = read(old / 'input_manifest.json')
        if manifest['test_hold'] != -1 or manifest['reference_poses_used']:
            raise ValueError('Strict train-only source required')
        dest = OUT / case
        (dest / 'input/images').mkdir(parents=True)
        for row in manifest['input']:
            source = old / 'input/images' / row['name']
            if row['native_is_test'] or sha(source) != row['sha256']:
                raise ValueError('Untrusted input membership')
            (dest / 'input/images' / row['name']).symlink_to(source.resolve())
        save(dest / 'input_manifest.json', manifest)
        manifests[case] = sha(dest / 'input_manifest.json')
    save(OUT / 'criteria.json', {
        'status': 'PREDECLARED_DIAGNOSTIC', 'sources': identities, 'wrapper_sha256': sha(Path(__file__)),
        'input_manifests': manifests, 'finetune_epochs': list(EPOCHS), 'native_seed': 0,
        'native_initial_iterations': 30, 'formal_protocol_changed': False,
        'controls': 'Same frozen strict TRAIN input and native options; add only official save_at_finetune_epoch1,10,100. No resume, heldout RGB, reference pose, or checkpoint selection by test score.',
        'acceptance': ['All input seen exactly once', 'No test RGB/pose input or test Gaussian updates',
                       'Actual finetune Gaussian updates =100 times actual retained train keyframes',
                       'Finite logged per-step loss and saved poses', 'All four native save events present'],
        'no_quality_or_convergence_threshold': True,
        'purpose': 'Determine whether native optional finetune supplies post-EOF optimization; not a formal replacement or proof of convergence.',
        'GPU_hard_seconds': 480, 'expected_GPU_minutes': [2, 6]})
    print('i3dgs diagnostic prepared; official100epoch path, strict RGB only')


def worker(case):
    c = read(OUT / 'criteria.json')
    if c['sources'] != frozen.source_identity() or c['wrapper_sha256'] != sha(Path(__file__)):
        raise ValueError('Frozen source changed')
    output = OUT / case
    manifest = read(output / 'input_manifest.json')
    if sha(output / 'input_manifest.json') != c['input_manifests'][case]:
        raise ValueError('Manifest changed')
    for row in manifest['input']:
        if sha(output / 'input/images' / row['name']) != row['sha256']:
            raise ValueError('Input changed')
    if (output / 'input/sparse').exists() or (output / 'started.json').exists():
        raise ValueError('No reference poses or overwriting previous execution')
    from p4.part2.assets import verify_assets, verify_environment, install_offline_routes
    from p4.part2.compatibility import install_bootstrap_shape_compatibility
    from scripts.part2_native import prepare_runtime
    assets = verify_assets()
    verify_environment()
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Allocated A40 required')
    os.chdir(prepare_runtime(output / 'runtime'))
    install_offline_routes()
    import urllib.request
    def no_network(*args, **kwargs):
        raise RuntimeError('GPU diagnostic forbids downloads')
    urllib.request.urlopen = no_network
    torch.hub.download_url_to_file = no_network
    install_bootstrap_shape_compatibility()
    from scene.scene_model import SceneModel
    optimization_code = SceneModel.optimization_step.__code__
    events, unused_exposure_check = frozen.install_trace(output, manifest, torch)
    losses = []
    def observe(frame, event, arg):
        if event == 'return' and frame.f_code is optimization_code and 'loss' in frame.f_locals:
            values = frame.f_locals
            value = float(values['loss'].detach().cpu())
            if not math.isfinite(value):
                raise ValueError('Nonfinite loss')
            losses.append({'step': len(losses), 'name': values['keyframe'].info['name'],
                           'finetuning': bool(values['finetuning']), 'loss': value})
    sys.argv = [str(frozen.VENDOR / 'train.py'), '-s', str(output / 'input'), '-m', str(output / 'model'),
                '--downsampling', '1', '--test_hold', '-1', '--viewer_mode', 'none', '--save_every', '-1',
                '--num_iterations', '30', '--da3_model_dir', str(ROOT / 'weights/i3dgs/da3-base'),
                '--save_at_finetune_epoch', *map(str, EPOCHS)]
    save(output / 'started.json', {'argv': sys.argv, 'criteria_sha256': sha(OUT / 'criteria.json'),
                                   'assets': assets, 'job_id': os.environ['SLURM_JOB_ID'], 'diagnostic_only': True})
    started = time.monotonic()
    failure = None
    try:
        sys.setprofile(observe)
        threading.setprofile(observe)
        runpy.run_path(sys.argv[0], run_name='__main__')
        torch.cuda.synchronize()
    except Exception as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
        save(output / 'events.json', events)
        save(output / 'losses.json', losses)
        seen = [e['name'] for e in events if e['kind'] == 'input_seen']
        saves = [e for e in events if e['kind'] == 'save_complete']
        steps = [e for e in events if e['kind'] == 'gaussian_step']
        finetune_steps = sum(e['finetuning'] for e in losses)
        retained = len(saves[0]['keyframes']) if saves else 0
        checks = {'input_seen_exactly_once': seen == [r['name'] for r in manifest['input']],
                  'no_test_gaussian_steps': not any(e['is_test'] for e in steps),
                  'all_losses_finite': bool(losses) and all(math.isfinite(e['loss']) for e in losses),
                  'expected_finetune_updates': retained > 0 and finetune_steps == 100 * retained,
                  'observed_gaussian_count_matches_logged_losses': len(steps) == len(losses),
                  'all_native_saves': len(saves) == 4,
                  'no_test_retained': bool(saves) and not any(k['is_test'] for s in saves for k in s['keyframes']),
                  'saved_pose_finite': bool(saves) and all(math.isfinite(v) for s in saves for k in s['keyframes'] for r in k['Rt'] for v in r)}
        save(output / 'summary.json', {
            'status': 'PASS_NATIVE_FINETUNE_INTERFACE' if failure is None and all(checks.values()) else 'FAIL',
            'case': case, 'failure': failure, 'checks': checks, 'input_frames': len(seen), 'retained_keyframes': retained,
            'initial_Gaussian_updates': len(steps) - finetune_steps, 'finetune_Gaussian_updates': finetune_steps,
            'total_Gaussian_updates': len(steps), 'per_frame_update_counts': dict(Counter(e['name'] for e in steps)),
            'saves': [{'path': s['path'], 'keyframe_names': [k['name'] for k in s['keyframes']]} for s in saves],
            'wall_seconds': time.monotonic() - started,
            'heldout_evaluation': 'NOT_PERFORMED; no test-driven selection',
            'claim': 'Native post-EOF update path and accounting only; no convergence or formal fairness claim.'})


def run():
    started = time.monotonic()
    for case in CASES:
        with (OUT / case / 'process.log').open('x') as stream:
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'worker', '--case', case],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           timeout=max(1, 450 - (time.monotonic() - started)))
    rows = [read(OUT / case / 'summary.json') for case in CASES]
    save(OUT / 'summary.json', {'status': 'PASS' if all(r['status'] == 'PASS_NATIVE_FINETUNE_INTERFACE' for r in rows) else 'FAIL',
                               'cases': rows, 'wall_seconds': time.monotonic() - started})
    print('i3dgs finetune diagnostics complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'worker', 'gpu'])
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    {'prepare': prepare, 'worker': lambda: worker(args.case), 'gpu': run}[args.mode]()
