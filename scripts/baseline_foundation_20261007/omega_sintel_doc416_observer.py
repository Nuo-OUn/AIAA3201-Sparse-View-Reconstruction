"""Additive, preregistered full-Sintel preprocessing-policy contrast; no submission.

CPU prepare freezes native512-repeat then documented-balanced416, reusing approved
data/checkpoint receipts. GPU children run the unchanged official evaluate.py via
runpy. The sole inference-policy override is model.load_and_preprocess_images for
documented416; read-only observers persist the original Predictor return and the
original metric callback outputs. No vendor files or previous results are edited.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time

import omega_sintel_native_v2 as prior

ROOT = prior.ROOT
VENDOR = prior.VENDOR
BASE = ROOT / 'runs/baseline_foundation_20261007/official_omega_sintel_doc416_observer'
MANIFEST = prior.BASE / 'prepared_manifest.json'
VARIANTS = ('native512_repeat', 'documented416')
NATIVE_KWARGS = dict(mode='max_size', image_resolution=512, patch_size=16)
POLICIES = {
    'native512_repeat': {'mode': 'max_size', 'image_resolution': 512, 'patch_size': 16,
                         'loader_overridden': False},
    'documented416': {'mode': 'balanced', 'image_resolution': 416, 'patch_size': 16,
                      'loader_overridden': True,
                      'original_loader_call_kwargs': {'image_resolution': 416}},
}
load, save, sha, stat = prior.load, prior.save, prior.sha, prior.stat


def modules():
    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(VENDOR / 'eval'))
    return importlib.import_module('model'), importlib.import_module('metrics')


def array_info(array):
    import numpy as np
    a = np.asarray(array)
    finite = np.isfinite(a)
    values = a[finite]
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'elements': int(a.size),
            'finite_elements': int(finite.sum()), 'all_finite': bool(finite.all()),
            'finite_min': float(values.min()) if values.size else None,
            'finite_max': float(values.max()) if values.size else None,
            'nonpositive_elements': int((a <= 0).sum()),
            'array_c_order_sha256': hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()}


def documented_loader(original):
    """Exactly the reproduction.md call, preserving both official default kwargs."""
    sig = inspect.signature(original)
    if sig.parameters['mode'].default != 'balanced' or sig.parameters['patch_size'].default != 16:
        raise ValueError('Pinned loader defaults changed')

    def override(image_paths, *args, **kwargs):
        if args or kwargs != NATIVE_KWARGS:
            raise ValueError('Override accepts only exact native max_size512/patch16 call')
        return original(image_paths, image_resolution=416)
    return override


def inputs(hash_prepared=False):
    source = prior.source_check()
    manifest = load(MANIFEST)
    if manifest['status'] != 'PREPARED_VERIFIED' or manifest['source'] != source:
        raise ValueError('Prepared manifest/source mismatch')
    if manifest['weight_sha256'] != prior.WEIGHT_SHA or stat(prior.WEIGHT) != manifest['weight_stat']:
        raise ValueError('Checkpoint no longer matches previously CPU-verified receipt')
    root = Path(manifest['prepared_root'])
    for name, row in manifest['prepared_files'].items():
        p = root / name
        if stat(p) != {k: row[k] for k in ('bytes', 'mtime_ns')}:
            raise ValueError('Prepared input stat changed: ' + name)
        if hash_prepared and sha(p) != row['sha256']:
            raise ValueError('Prepared input content changed: ' + name)
    if len(manifest['prepared_files']) != 353:
        raise ValueError('Unexpected prepared-file count')
    return manifest, source


class Observer:
    """Records returned values and returns original objects without transformation."""
    def __init__(self, folder, root, frame_map):
        self.folder, self.root, self.frame_map = Path(folder), Path(root), frame_map
        self.scenes = []
        self.active = None

    def prediction(self, original, predictor, image_paths):
        import numpy as np
        if self.active is not None:
            raise ValueError('Previous scene did not complete both metric callbacks')
        scene = Path(image_paths[0]).parent.parent.name
        if scene != list(self.frame_map)[len(self.scenes)]:
            raise ValueError('Unexpected scene order')
        expected = [str(self.root / scene / 'images' / f'{i:05d}.png') for i in self.frame_map[scene]]
        if image_paths != expected:
            raise ValueError('Unexpected RGB filenames/order')
        returned = original(predictor, image_paths)
        depth, poses, crop = returned
        row = {'scene': scene, 'frame_names': [Path(p).name for p in image_paths],
               'raw_depth': array_info(depth), 'raw_poses': array_info(poses),
               'source_crop': list(crop), 'returned_objects_unmodified': True}
        folder = self.folder / 'raw_predictions' / scene
        folder.mkdir(parents=True, exist_ok=False)
        for name, value in [('depth', depth), ('poses', poses)]:
            path = folder / (name + '.npy')
            with path.open('xb') as stream:
                np.save(stream, value, allow_pickle=False)
            row['raw_' + name]['artifact'] = str(path.relative_to(self.folder))
            row['raw_' + name]['file_sha256'] = sha(path)
        # Record a row immediately; partial runs retain evidence before metrics.
        save(folder / 'prediction.json', row)
        if (depth.ndim != 3 or depth.shape[0] != len(image_paths)
                or poses.shape != (len(image_paths), 4, 4)
                or not row['raw_depth']['all_finite'] or not row['raw_poses']['all_finite']):
            raise ValueError('Invalid raw prediction shape/finiteness: ' + scene)
        self.active = row
        self.scenes.append(row)
        return returned

    def depth(self, original, predicted, target):
        import numpy as np
        if self.active is None or 'depth_metrics' in self.active:
            raise ValueError('Unexpected depth callback')
        before = (array_info(predicted), array_info(target))
        returned = original(predicted, target)
        if before != (array_info(predicted), array_info(target)):
            raise ValueError('Official depth callback modified its input')
        masks = np.isfinite(target) & (target > 0.1) & (target < 100.0)
        counts = masks.sum(axis=(1, 2))
        self.active['depth_metrics'] = dict(returned)
        self.active['depth_metric_inputs'] = {'predicted': before[0], 'target': before[1]}
        self.active['depth_frame_audit'] = [
            {'scene': self.active['scene'], 'frame_name': name,
             'target_after_native_resize_crop_hw': list(target.shape[-2:]),
             'valid_target_depth_pixels': int(count), 'native_metric_would_skip': bool(count < 10)}
            for name, count in zip(self.active['frame_names'], counts)]
        return returned

    def pose(self, original, predicted, target):
        if self.active is None or 'depth_metrics' not in self.active:
            raise ValueError('Unexpected pose callback')
        before = (array_info(predicted), array_info(target))
        returned = original(predicted, target)
        if before != (array_info(predicted), array_info(target)):
            raise ValueError('Official pose callback modified its input')
        rotation, translation = returned
        names = self.active['frame_names']
        pairs = list(itertools.combinations(range(len(names)), 2))
        if rotation.shape != (len(pairs),) or translation.shape != (len(pairs),):
            raise ValueError('Official pair callback coverage mismatch')
        self.active['pose_error_arrays'] = {'rotation': array_info(rotation), 'translation': array_info(translation)}
        self.active['pose_pairs'] = [
            {'first_index': i, 'second_index': j, 'first_frame': names[i], 'second_frame': names[j],
             'rotation_degrees': float(rotation[k]), 'translation_degrees': float(translation[k])}
            for k, (i, j) in enumerate(pairs)]
        save(self.folder / 'raw_predictions' / self.active['scene'] / 'observed_metrics.json', self.active)
        self.active = None
        return returned


def cpu_prepare():
    import numpy as np
    import torch
    if (BASE / 'criteria.json').exists() or any((BASE / v).exists() for v in VARIANTS):
        raise FileExistsError('Never rewrite frozen criteria or existing GPU runs')
    BASE.mkdir(parents=True, exist_ok=True)
    manifest, source = inputs(hash_prepared=True)
    old = load(prior.BASE / 'full/summary.json')
    if old['execution_integrity'] != 'PASS' or old['prepared_manifest_sha256'] != sha(MANIFEST):
        raise ValueError('Need successful existing full native run on exact same prepared data')
    frame_map = load(VENDOR / 'eval/frames/sintel.json')
    root = Path(manifest['prepared_root'])
    model, metrics = modules()
    original = model.load_and_preprocess_images
    override = documented_loader(original)
    first_scene = next(iter(frame_map))
    paths = [str(root / first_scene / 'images' / f'{i:05d}.png') for i in frame_map[first_scene][:3]]
    direct = original(paths, image_resolution=416)
    via_override = override(paths, **NATIVE_KWARGS)
    native = original(paths, **NATIVE_KWARGS)
    if not torch.equal(direct, via_override) or direct.shape[0] != 3:
        raise AssertionError('Override must equal exact official documented call on three real images')
    rejected = []
    for wrong in [dict(mode='balanced', image_resolution=512, patch_size=16),
                  dict(mode='max_size', image_resolution=416, patch_size=16),
                  dict(mode='max_size', image_resolution=512, patch_size=14), {}]:
        try:
            override(paths, **wrong)
        except ValueError:
            rejected.append(wrong)
        else:
            raise AssertionError('Override accepted changed native call')
    # Exercise the same observers against actual official metrics on synthetic
    # returned arrays. This does not instantiate Predictor or load weights.
    observer = Observer(BASE / 'cpu_observer_fixture', root, {first_scene: frame_map[first_scene]})
    fixture_paths = [str(root / first_scene / 'images' / f'{i:05d}.png') for i in frame_map[first_scene]]
    fixture_depth = np.ones((10, 4, 4), dtype=np.float32)
    fixture_poses = np.tile(np.eye(4), (10, 1, 1))
    fixture_poses[:, 0, 3] = np.arange(10) * 0.1
    fixture_return = (fixture_depth, fixture_poses, (0.0, 0.0, 1.0, 1.0))
    if observer.prediction(lambda _self, _paths: fixture_return, None, fixture_paths) is not fixture_return:
        raise AssertionError('Prediction observer replaced return object')
    target = fixture_depth.copy()
    target[0] = 0  # Legitimate official-mask skip in a CPU-only synthetic fixture.
    depth_return = metrics.depth_metrics(fixture_depth, target)
    seen_depth = observer.depth(lambda _p, _t: depth_return, fixture_depth, target)
    pair_return = metrics.pose_errors(fixture_poses, fixture_poses)
    seen_pairs = observer.pose(lambda _p, _t: pair_return, fixture_poses, fixture_poses)
    if seen_depth is not depth_return or seen_pairs is not pair_return or observer.active is not None:
        raise AssertionError('Observers must return exact original metric objects')
    if sum(x['native_metric_would_skip'] for x in observer.scenes[0]['depth_frame_audit']) != 1:
        raise AssertionError('Observer target-mask audit failed')
    regression = {'status': 'PASS', 'created_utc': datetime.now(timezone.utc).isoformat(),
                  'gpu_seconds': 0, 'checkpoint_loaded': False, 'network_downloads': 0,
                  'prepared_files_rehashed': len(manifest['prepared_files']),
                  'checkpoint_sha256_reused_from': str(MANIFEST), 'checkpoint_stat_rechecked': True,
                  'three_image_paths': paths, 'direct_call_kwargs': {'image_resolution': 416},
                  'incoming_native_kwargs': NATIVE_KWARGS, 'bitwise_equal_direct_vs_override': True,
                  'documented_tensor': array_info(direct.numpy()), 'override_tensor': array_info(via_override.numpy()),
                  'native_tensor': array_info(native.numpy()), 'wrong_call_variants_rejected': rejected,
                  'observer_exact_return_object_identity': True, 'observer_synthetic_pairs': 45,
                  'observer_synthetic_skips': 1, 'observer_source_sha256': sha(__file__)}
    save(BASE / 'cpu_regression.json', regression)
    criteria = {'frozen_before_contrast_gpu': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'observer_source_sha256': sha(__file__), 'native_runner_sha256': sha(prior.__file__),
                'prepared_manifest_sha256': sha(MANIFEST), 'source': source,
                'cpu_regression_sha256': sha(BASE / 'cpu_regression.json'),
                'weight_sha256': manifest['weight_sha256'], 'weight_stat': manifest['weight_stat'],
                'run_order': list(VARIANTS), 'policies': POLICIES,
                'factor': 'Preprocessing policy; documented416 jointly changes native mode=max_size/resolution=512 to official default mode=balanced/resolution=416. Not a pure scalar-resolution ablation.',
                'native_evaluator': 'Unchanged pinned eval/evaluate.py executed with runpy.run_path(run_name=__main__).',
                'inference_override': 'documented416 only: eval model module load_and_preprocess_images; assert native kwargs, delegate original(image_paths, image_resolution=416). No loader override for native512_repeat.',
                'read_only_observers': ['Predictor.predict original return', 'metrics.depth_metrics original return and unchanged target mask counts', 'metrics.pose_errors original return with ordered pair names'],
                'full': {'scene_order': list(frame_map), 'scenes': 16, 'frames': 160, 'pose_pairs': 720,
                         'valid_depth_frames': 154, 'skipped_depth_frames': 6,
                         'expected_frame_names': {s: [f'{i:05d}.png' for i in ids] for s, ids in frame_map.items()},
                         'depth_frame_audit': manifest['depth_frame_audit']},
                'acceptance': ['Exact 16-scene order and selected 160 RGB names; all 720 ordered pose-pair records.',
                               'Raw returned depth and poses have expected shapes and all finite elements; retain arrays, ranges, hashes.',
                               'All official aggregate/per-scene metrics and all 720 pair errors finite and inside mathematical metric ranges.',
                               'Exactly the same native per-frame target-depth mask counts and shapes as frozen prepared manifest: 154 evaluated depth frames and six legitimate mountain_1 skips.',
                               'Native process success, immutable source/checkpoint/data identity, read-only observer object-return checks and CPU regression PASS.',
                               'Observed per-pair AUC and per-scene depth aggregation reproduce native output to numerical roundoff (1e-12).'],
                'paper_reference': load(prior.BASE / 'criteria.json')['paper_reference'],
                'paper_reference_url': load(prior.BASE / 'criteria.json')['paper_reference_url'],
                'prior_native_result_known_before_registration': {'path': str(prior.BASE / 'full/summary.json'),
                                                                  'sha256': sha(prior.BASE / 'full/summary.json'), 'metrics': old['metrics']},
                'paper_score_acceptance_threshold': None, 'score_based_configuration_selection_forbidden': True,
                'paper_reproduction_verdict': 'Report signed paper deltas for both fixed configurations. Documented416 input policy is implemented; score proximity is descriptive and cannot prove complete paper-protocol equivalence.',
                'repeat_policy': 'Exactly one full process per fixed configuration; no score-driven retries or tuning.',
                'randomness_policy': 'Preserve native evaluator randomness/backend defaults; no added seed or deterministic-mode setting.',
                'default_per_process_limit_seconds': 180, 'maximum_per_process_limit_seconds': 300,
                'estimate': {'native_measured_full_seconds': old['execution']['elapsed_seconds'],
                             'two_process_compute_and_evaluation_planning_seconds': [60, 180],
                             'raw_export_planning_seconds': [10, 60],
                             'queue_wait': 'Unknown; parent scheduler owner reports separately at submission.',
                             'uncertainty': '416 balanced has more tokens than native512 for these wide frames; two cold starts and raw-array export add overhead. Estimates are not scheduler guarantees.'},
                'scope': 'Standalone official-validation contrast, no GS training or main project data/protocol changes.'}
    save(BASE / 'criteria.json', criteria)
    print(json.dumps({'status': 'PREPARED', 'criteria_sha256': sha(BASE / 'criteria.json'),
                      'observer_source_sha256': sha(__file__), 'cpu_regression': 'PASS',
                      'documented_shape': list(direct.shape), 'native_shape': list(native.shape)}))


def frozen_check():
    manifest, source = inputs()
    criteria = load(BASE / 'criteria.json')
    if (criteria['observer_source_sha256'] != sha(__file__)
            or criteria['native_runner_sha256'] != sha(prior.__file__)
            or criteria['prepared_manifest_sha256'] != sha(MANIFEST)
            or criteria['source'] != source
            or criteria['cpu_regression_sha256'] != sha(BASE / 'cpu_regression.json')
            or criteria['run_order'] != list(VARIANTS) or criteria['policies'] != POLICIES
            or load(BASE / 'cpu_regression.json')['status'] != 'PASS'):
        raise ValueError('Frozen input/source/criteria identity changed')
    return manifest, criteria


def child(variant):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU observer requires Slurm allocation')
    manifest, criteria = frozen_check()
    folder = BASE / variant
    model, metrics = modules()
    frame_map = load(VENDOR / 'eval/frames/sintel.json')
    observer = Observer(folder, manifest['prepared_root'], frame_map)
    original_predict = model.Predictor.predict
    original_depth = metrics.depth_metrics
    original_pose = metrics.pose_errors
    original_loader = model.load_and_preprocess_images
    if variant == 'documented416':
        model.load_and_preprocess_images = documented_loader(original_loader)
    model.Predictor.predict = lambda self, paths: observer.prediction(original_predict, self, paths)
    metrics.depth_metrics = lambda predicted, target: observer.depth(original_depth, predicted, target)
    metrics.pose_errors = lambda predicted, target: observer.pose(original_pose, predicted, target)
    sys.argv = [str(VENDOR / 'eval/evaluate.py'), '--dataset', 'sintel', '--data-root', manifest['prepared_root'],
                '--checkpoint', str(prior.WEIGHT), '--output', str(folder / 'native_output.json')]
    save(folder / 'invocation.json', {'variant': variant, 'native_argv': sys.argv, 'policy': POLICIES[variant],
                                    'criteria_sha256': sha(BASE / 'criteria.json'),
                                    'observer_source_sha256': sha(__file__), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                                    'source_files_edited': False, 'prediction_transformations': False})
    try:
        runpy.run_path(str(VENDOR / 'eval/evaluate.py'), run_name='__main__')
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    finally:
        model.Predictor.predict = original_predict
        metrics.depth_metrics = original_depth
        metrics.pose_errors = original_pose
        model.load_and_preprocess_images = original_loader
        save(folder / 'observer.json', {'variant': variant, 'scenes': observer.scenes,
                                       'unfinished_scene': observer.active, 'criteria_sha256': sha(BASE / 'criteria.json')})
    if observer.active is not None:
        raise ValueError('Incomplete official metric callbacks')


def summarize(variant, execution):
    import numpy as np
    _, criteria = frozen_check()
    _, metrics = modules()
    folder = BASE / variant
    native = load(folder / 'native_output.json')
    observed = load(folder / 'observer.json')
    full = criteria['full']
    errors = []
    if (native.get('scenes'), native.get('frames'), native.get('pose_pairs')) != (16, 160, 720):
        errors.append('native coverage')
    if native.get('frame_map_sha256') != prior.FRAME_SHA or native.get('checkpoint') != prior.WEIGHT.name or native.get('dataset') != 'sintel':
        errors.append('native identity')
    if native.get('frame_names') != full['expected_frame_names'] or set(native.get('per_scene', {})) != set(full['scene_order']):
        errors.append('native scene/frame names')
    rows = observed['scenes']
    if [r['scene'] for r in rows] != full['scene_order'] or observed['unfinished_scene'] is not None:
        errors.append('observer scene coverage/order')
    expected_audit = {(r['scene'], r['frame_name']): r for r in full['depth_frame_audit']}
    rotation, translation, audit = [], [], []
    for row in rows:
        names = full['expected_frame_names'][row['scene']]
        if row['frame_names'] != names:
            errors.append('observer frame names: ' + row['scene'])
        for field in ['raw_depth', 'raw_poses']:
            info = row[field]
            if not info['all_finite'] or info['shape'][0] != 10 or sha(folder / info['artifact']) != info['file_sha256']:
                errors.append('raw prediction integrity: ' + row['scene'] + '/' + field)
        pairs = row.get('pose_pairs', [])
        expected_pairs = [(names[i], names[j]) for i, j in itertools.combinations(range(10), 2)]
        if [(p['first_frame'], p['second_frame']) for p in pairs] != expected_pairs:
            errors.append('pair coverage: ' + row['scene'])
        rotation.extend(p['rotation_degrees'] for p in pairs)
        translation.extend(p['translation_degrees'] for p in pairs)
        for d in row.get('depth_frame_audit', []):
            expected = expected_audit[(d['scene'], d['frame_name'])]
            if any(d[k] != expected[k] for k in ['target_after_native_resize_crop_hw', 'valid_target_depth_pixels', 'native_metric_would_skip']):
                errors.append('target-depth mask changed: ' + d['scene'] + '/' + d['frame_name'])
            audit.append(d)
        scene_native = native.get('per_scene', {}).get(row['scene'], {})
        for k, upper in [('delta125', 1), ('AbsRel', math.inf), ('rotation_mean', 180), ('translation_mean', 90)]:
            v = scene_native.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= upper:
                errors.append('scene metric range: ' + row['scene'] + '/' + k)
        for k in ['delta125', 'AbsRel']:
            if scene_native.get(k) != row.get('depth_metrics', {}).get(k):
                errors.append('depth callback/output mismatch: ' + row['scene'])
        if pairs:
            for k, vals in [('rotation_mean', [p['rotation_degrees'] for p in pairs]), ('translation_mean', [p['translation_degrees'] for p in pairs])]:
                if not np.isclose(scene_native.get(k, np.nan), np.mean(vals), rtol=0, atol=1e-12):
                    errors.append('pose callback/output mismatch: ' + row['scene'])
    if len(audit) != 160 or sum(d['native_metric_would_skip'] for d in audit) != 6:
        errors.append('depth coverage')
    for label, values, upper in [('rotation', rotation, 180), ('translation', translation, 90)]:
        if len(values) != 720 or any(not math.isfinite(v) or not 0 <= v <= upper for v in values):
            errors.append('pair errors: ' + label)
    for k, upper in [('AUC@3', 100), ('AUC@30', 100), ('delta125', 100), ('AbsRel', math.inf)]:
        v = native.get('metrics', {}).get(k)
        if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= upper:
            errors.append('aggregate range: ' + k)
    if not errors:
        recomputed = metrics.pose_metrics(np.array(rotation), np.array(translation))
        recomputed.update({k: float(np.mean([r['depth_metrics'][k] for r in rows])) * factor
                           for k, factor in [('delta125', 100), ('AbsRel', 1)]})
        if any(not np.isclose(native['metrics'][k], v, rtol=0, atol=1e-12) for k, v in recomputed.items()):
            errors.append('aggregate reconstruction')
        if native['metrics']['AUC@3'] > native['metrics']['AUC@30']:
            errors.append('AUC monotonicity')
    result = {'execution_integrity': 'FAIL' if errors else 'PASS', 'errors': errors, 'variant': variant,
              'policy': POLICIES[variant], 'execution': execution, 'metrics': native['metrics'],
              'criteria_sha256': sha(BASE / 'criteria.json'), 'prepared_manifest_sha256': sha(MANIFEST),
              'observer_sha256': sha(folder / 'observer.json'), 'native_output_sha256': sha(folder / 'native_output.json'),
              'scenes': len(rows), 'rgb_pose_frames': sum(len(r['frame_names']) for r in rows),
              'pose_pairs': len(rotation), 'depth_valid_frames': sum(not d['native_metric_would_skip'] for d in audit),
              'depth_skipped_frames': [d for d in audit if d['native_metric_would_skip']],
              'raw_prediction_finiteness': 'PASS' if all(r['raw_depth']['all_finite'] and r['raw_poses']['all_finite'] for r in rows) and len(rows) == 16 else 'FAIL',
              'paper_signed_deltas': {k: native['metrics'][k] - v for k, v in criteria['paper_reference'].items()},
              'signed_deltas_from_prior_native': {k: native['metrics'][k] - v for k, v in criteria['prior_native_result_known_before_registration']['metrics'].items()},
              'paper_reproduction_verdict': criteria['paper_reproduction_verdict'], 'main_project_protocol_changed': False}
    save(folder / 'summary.json', result)
    if errors:
        raise RuntimeError('Observer integrity checks failed; evidence retained: ' + str(errors))
    return result


def gpu(variant, limit):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU comparison requires allocated Slurm job')
    _, criteria = frozen_check()
    limit = limit or criteria['default_per_process_limit_seconds']
    if not 1 <= limit <= criteria['maximum_per_process_limit_seconds']:
        raise ValueError('Process limit outside preregistered bounds')
    if variant == 'documented416':
        control = load(BASE / 'native512_repeat/summary.json')
        if control['execution_integrity'] != 'PASS' or control['criteria_sha256'] != sha(BASE / 'criteria.json'):
            raise ValueError('Fixed run order requires successful native512 control first')
    folder = BASE / variant
    folder.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--mode', 'child', '--variant', variant]
    start = datetime.now(timezone.utc).isoformat()
    before = time.monotonic()
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with (folder / 'stdout.log').open('xb') as out, (folder / 'stderr.log').open('xb') as err:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=err, start_new_session=True)
        timed_out = False
        try:
            code = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                code = proc.wait()
    execution = {'command': command, 'started_utc': start, 'elapsed_seconds': time.monotonic() - before,
                 'returncode': code, 'timed_out': timed_out, 'time_limit_seconds': limit,
                 'slurm_job_id': os.environ['SLURM_JOB_ID'], 'criteria_sha256': sha(BASE / 'criteria.json'),
                 'observer_source_sha256': sha(__file__), 'source_files_edited': False}
    save(folder / 'execution.json', execution)
    if code or timed_out:
        raise RuntimeError('Native observer process failed; all available evidence retained')
    result = summarize(variant, execution)
    if variant == 'documented416':
        native = load(BASE / 'native512_repeat/summary.json')
        save(BASE / 'comparison.json', {'status': 'BOTH_FIXED_CONFIGURATIONS_COMPLETE',
             'criteria_sha256': sha(BASE / 'criteria.json'), 'metrics': {v: load(BASE / v / 'summary.json')['metrics'] for v in VARIANTS},
             'documented416_minus_native512_repeat': {k: result['metrics'][k] - v for k, v in native['metrics'].items()},
             'interpretation': criteria['paper_reproduction_verdict'], 'selected_by_score': False})
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'gpu', 'child'], required=True)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--time-limit-seconds', type=int)
    args = parser.parse_args()
    if args.mode == 'prepare':
        cpu_prepare()
    elif not args.variant:
        parser.error('--variant required for gpu/child')
    elif args.mode == 'gpu':
        gpu(args.variant, args.time_limit_seconds)
    else:
        child(args.variant)
