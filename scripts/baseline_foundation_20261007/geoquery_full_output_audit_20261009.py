"""CPU acceptance of the preserved 60k native run, with no training or downloads."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import traceback

from geoquery_native_output_audit import read, save, sha, png_psnr_interval

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
GEO = BASE / 'closure_20261008/geoquery_native'
FULL = GEO / 'native_full_v1'
OUT = BASE / 'closure_20261009/geoquery_full_acceptance_v1'


def exact_members(directory, expected):
    actual = {p.name for p in directory.iterdir() if p.is_file()}
    if actual != set(expected):
        raise ValueError('Missing/extra outputs: ' + str(directory))


def finite_series(rows, expected_steps, name):
    if ([r['step'] for r in rows] != list(expected_steps)
            or not all(math.isfinite(r['value']) for r in rows)):
        raise ValueError('Missing, duplicate, reordered or nonfinite scalar: ' + name)


def audit():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation without GPU required')
    import numpy as np
    from PIL import Image
    import torch
    import yaml
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    torch.set_num_threads(2)
    started = time.monotonic()
    plan = read(FULL / 'execution_plan.json')
    criteria = read(GEO / 'native_probe_v1/criteria.json')
    result_path = FULL / 'execution/result.json'
    native = read(result_path)
    if (native['status'] != 'NATIVE_60K_EXECUTION_PASS_CPU_OUTPUT_AUDIT_PENDING'
            or native['returncode'] != 0 or native['job_id'] != '12954709'
            or native['execution_plan_sha256'] != sha(FULL / 'execution_plan.json')
            or native['command'] != plan['command']
            or plan['criteria_sha256'] != sha(GEO / 'native_probe_v1/criteria.json')):
        raise ValueError('Frozen execution/input binding mismatch')
    for rel, digest in plan['source_sha256'].items():
        if sha(ROOT / rel) != digest:
            raise ValueError('Author source changed: ' + rel)
    commit = subprocess.check_output(
        ['git', '-C', str(ROOT / 'vendor/geoquery'), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != plan['official_commit']:
        raise ValueError('Official version changed')
    subprocess.run(['git', '-C', str(ROOT / 'vendor/geoquery'), 'diff', '--exit-code', 'HEAD'],
                   check=True, capture_output=True)
    for row in read(FULL / 'cpu_readiness.json')['weights']:
        stat = (ROOT / row['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (row['bytes'], row['mtime_ns']):
            raise ValueError('Weight changed since CPU digest verification')
    for row in criteria['training_frames'] + read(GEO / 'native_probe_v1/depth_prediction/receipt.json')['frames']:
        if sha(ROOT / row['path']) != row['sha256']:
            raise ValueError('Training RGB or reference depth changed')
    d = FULL / 'execution/native_training'
    cfg = yaml.load((d / 'cfg.yml').read_text(), Loader=yaml.BaseLoader)
    expected_cfg = {'max_steps': '60000', 'n_views': '9', 'data_factor': '4',
                    'normalize_world_space': 'false', 'ckpt': 'null', 'lpips_net': 'alex',
                    'pose_opt': 'false', 'app_opt': 'false', 'use_bilateral_grid': 'false',
                    'batch_size': '1', 'init_type': 'sfm', 'low_res_only': 'true',
                    'window_size': '3', 'tb_every': '100'}
    if any(cfg[key] != value for key, value in expected_cfg.items()):
        raise ValueError('Native saved configuration mismatch')
    for key in ('fix_steps', 'eval_steps', 'save_steps'):
        if list(map(int, cfg[key])) != plan['native_defaults'][key]:
            raise ValueError('Native schedule mismatch: ' + key)
    parser = read(GEO / 'installation_finalize_v2/parser/room_native_parser.json')
    membership = next(x for x in parser['checks'] if x['train_views'] == 9)
    train_names, test_names = membership['train_names'], membership['test_names']
    if (train_names != plan['data']['training'] or test_names != plan['data']['test']
            or len(set(train_names)) != 9 or len(set(test_names)) != 39
            or set(train_names) & set(test_names)):
        raise ValueError('Native train/test membership changed')
    scene = Path(cfg['data_dir']) / 'images_4'

    def rgb(path):
        with Image.open(path) as im:
            if im.mode != 'RGB' or im.size != (779, 519):
                raise ValueError('Unexpected RGB geometry: ' + str(path))
            return np.asarray(im).copy()

    train_hashes = {}
    for name in train_names:
        digest = hashlib.sha256(rgb(scene / name).tobytes()).hexdigest()
        train_hashes.setdefault(digest, []).append(name)
    exact = {f'{index:04d}.png' for index in range(39)}
    checkpoint_indices = plan['predeclared_acceptance']['checkpoint_indices']
    exact_members(d / 'ckpts', {f'ckpt_{index}_rank0.pt' for index in checkpoint_indices})
    evaluation = []
    for index in checkpoint_indices:
        val = d / f'renders/val/{index}'
        for kind in ('GT', 'Pred', 'Alpha'):
            exact_members(val / kind, exact)
        rows = []
        for frame_index, name in enumerate(test_names):
            stem = f'{frame_index:04d}.png'
            gt_path, pred_path = (val / kind / stem for kind in ('GT', 'Pred'))
            gt, pred = rgb(gt_path), rgb(pred_path)
            if not np.array_equal(gt, rgb(scene / name)):
                raise ValueError('Independent reference pairing mismatch: ' + name)
            rows.append({'index': frame_index, 'test_name': name,
                         'gt_sha256': sha(gt_path), 'prediction_sha256': sha(pred_path),
                         **png_psnr_interval(pred, gt)})
        metrics = read(d / f'stats/val_step{index}.json')
        if not all(math.isfinite(metrics[key]) for key in ('psnr', 'ssim', 'lpips')):
            raise ValueError('Nonfinite evaluation')
        lower = float(np.mean([r['native_float_psnr_lower_db'] for r in rows]))
        upper = float(np.mean([r['native_float_psnr_upper_db'] for r in rows]))
        # Same quantization-derived criterion used before the short-run results;
        # do not use an arbitrary tolerance relative to a paper score.
        if not lower - 1e-4 <= metrics['psnr'] <= upper + 1e-4:
            raise ValueError('Float PSNR inconsistent with saved paired PNGs')
        evaluation.append({'step_index': index, 'frames': rows, 'native_float_metrics': metrics,
                           'independent_png_psnr_mean': float(np.mean([r['png_psnr_db'] for r in rows])),
                           'quantization_derived_float_psnr_interval': [lower, upper]})
    generation = []
    for step in plan['native_defaults']['fix_steps']:
        folder = d / f'renders/novel/{step - 1}'
        for kind in ('Pred', 'Fixed', 'Ref', 'Alpha'):
            exact_members(folder / kind, exact)
        rows = []
        for index in range(39):
            stem = f'{index:04d}.png'
            ref, fixed = folder / 'Ref' / stem, folder / 'Fixed' / stem
            digest = hashlib.sha256(rgb(ref).tobytes()).hexdigest()
            if digest not in train_hashes:
                raise ValueError('Generated reference is outside declared TRAIN9')
            pixels = rgb(fixed)
            rgb(folder / 'Pred' / stem)
            rows.append({'index': index, 'reference_train_names': train_hashes[digest],
                         'generated_sha256': sha(fixed), 'reference_sha256': sha(ref),
                         'generated_rgb_std': float(pixels.std())})
        generation.append({'step': step, 'frames': rows,
                           'followed_by_optimization': step < 60000})
    checkpoints = []
    if [r['step_index'] for r in native['checkpoints']] != checkpoint_indices:
        raise ValueError('Checkpoint result identities changed')
    for row in native['checkpoints']:
        path = ROOT / row['path']
        if sha(path) != row['sha256']:
            raise ValueError('Checkpoint changed after GPU execution')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if set(state) != {'step', 'splats'} or state['step'] != row['step_index']:
            raise ValueError('Unexpected checkpoint structure')
        if (len(state['splats']['means']) != row['gaussians']
                or not all(torch.isfinite(v).all().item() for v in state['splats'].values())):
            raise ValueError('Invalid saved model')
        checkpoints.append({**row, 'all_parameters_finite': True,
                            'tensor_shapes': {key: list(value.shape) for key, value in state['splats'].items()}})
    events = EventAccumulator(str(d / 'tb'), size_guidance={'scalars': 0}).Reload()
    losses = {}
    for tag in ('train/loss', 'train/l1loss', 'train/ssimloss', 'train/num_GS'):
        values = [{'step': e.step, 'value': e.value} for e in events.Scalars(tag)]
        finite_series(values, range(0, 60000, 100), tag)
        losses[tag] = values
    for key in ('psnr', 'ssim', 'lpips'):
        values = [{'step': e.step, 'value': e.value} for e in events.Scalars('val/' + key)]
        finite_series(values, checkpoint_indices, 'val/' + key)
        if any(v['value'] != ev['native_float_metrics'][key] for v, ev in zip(values, evaluation)):
            raise ValueError('TensorBoard/JSON evaluation disagreement')
    log = (FULL / 'execution/native.log').read_text()
    if ('Warning: No reference depth' in log or 'Traceback (most recent call last)' in log
            or log.count('Adding 39 fixed images to novel dataset...') != 30
            or '60000/60000' not in log):
        raise ValueError('Native loop incomplete or execution error')
    benchmark = (d / 'benchmark_results.txt').read_text()
    if benchmark != native['benchmark_text']:
        raise ValueError('Benchmark changed')
    save(OUT / 'loss_samples.json', losses)
    save(OUT / 'generation_frames.json', generation)
    save(OUT / 'evaluation_frames.json', evaluation)
    receipt = {
        'status': 'NATIVE_60K_OUTPUT_PAIRING_REFERENCE_LOSS_CHECKPOINT_PASS',
        'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'audit_job_id': os.environ['SLURM_JOB_ID'], 'native_job_id': native['job_id'],
        'official_commit': commit, 'source_sha256': plan['source_sha256'],
        'native_result_sha256': sha(result_path), 'execution_plan_sha256': sha(FULL / 'execution_plan.json'),
        'train_names': train_names, 'test_names': test_names,
        'loop_iterations': 60000, 'optimizer_calls_source_derived': 60000,
        'generation_rounds': len(generation), 'generated_images': sum(len(g['frames']) for g in generation),
        'generation_rounds_with_subsequent_optimization': sum(g['followed_by_optimization'] for g in generation),
        'evaluation': [{key: value for key, value in ev.items() if key != 'frames'} for ev in evaluation],
        'checkpoints': checkpoints, 'loss_samples_per_tag': {tag: len(rows) for tag, rows in losses.items()},
        'metric_protocol': {'psnr': 'torchmetrics data_range1, mean per-frame, float RGB',
                            'ssim': 'torchmetrics default data_range1, float RGB',
                            'lpips': 'Alex normalize=True, float RGB [0,1]', 'exposure_fit': False,
                            'SSIM_LPIPS_independent_full_rerun': False,
                            'png_is_not_float_metric': True},
        'checkpoint_timing': 'Native checkpoint saved before current update; inline evaluation after it.',
        'checkpoint_can_resume_full_state': False,
        'exact_real_vs_generated_sampling_counts': 'NOT_INSTRUMENTED; native sampling probability0.7/0.3 after first refinement',
        'project_strict_protocol_equivalence': False,
        'paper_numerical_reproduction': 'UNVERIFIED',
        'remaining_claim_limits': plan['remaining_claim_limits'],
        'criterion_basis': 'Frozen execution_plan.json acceptance plus the previously tested PNG quantization interval; no paper-score acceptance threshold.',
        'audit_wall_seconds': time.monotonic() - started,
        'artifact_sha256': {name: sha(OUT / name) for name in ('evaluation_frames.json', 'generation_frames.json', 'loss_samples.json')}
    }
    save(OUT / 'receipt.json', receipt)
    print(json.dumps({key: receipt[key] for key in ('status', 'generation_rounds', 'generated_images', 'evaluation', 'audit_wall_seconds')}))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    try:
        audit()
    except Exception as exc:
        save(OUT / 'failure.json', {'status': 'AUDIT_FAILED', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise
