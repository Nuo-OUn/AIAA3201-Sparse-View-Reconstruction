"""Read-only native checkpoint checks and isolated validation-only rendering.

No training, source/model patch, formal publication, downloads, or Slurm submission.
audit runs locally from mirrored metadata/events; prepare runs on HPC CPU;
gpu consumes that frozen preparation on an allocated A40.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import sha256

SOURCE = ROOT / 'runs/baseline_foundation_20261007/remaining_20261009/i3dgs'
OUT = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009/i3dgs'
CASES = ('re10k_full_strict', 're10k_sparse_strict')
EPOCHS = (0, 1, 10, 100)
FILES = ('metadata.json', 'hierarchy.ply', 'sparse/0/cameras.bin', 'sparse/0/images.bin')
VALIDATION = ROOT / 'configs/evaluation_protocols/content_disjoint_validation_v1.json'
OFFICIAL_COMMIT = 'cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def checkpoint(case, epoch):
    model = SOURCE / case / 'model'
    return model / str(epoch) if epoch else model


def event_for_epoch(events, epoch):
    saves = [r for r in events if r['kind'] == 'save_complete']
    if len(saves) != len(EPOCHS):
        raise ValueError('Expected all 0/1/10/100 native save events')
    row = saves[EPOCHS.index(epoch)]
    expected_suffix = '/model' + ('/' + str(epoch) if epoch else '')
    if not row['path'].replace('\\', '/').endswith(expected_suffix):
        raise ValueError('Save path/epoch mismatch')
    return row


def inspect_checkpoint(metadata, event, expected_names):
    rows = metadata['keyframes']
    live = {r['name']: r for r in event['keyframes']}
    names = [r['info']['name'] for r in rows]
    if names != expected_names or set(names) != set(live) or len(names) != len(live):
        raise ValueError('Checkpoint/trace keyframe membership mismatch')
    result = []
    for row in rows:
        name = row['info']['name']
        pose = np.asarray(row['Rt'], dtype=np.float64)
        colour = np.asarray(live[name]['colour_corr'], dtype=np.float64)
        if row['info']['is_test'] or 'gt_Rt' in row['info'] or live[name]['is_test']:
            raise ValueError('Held-out/reference information in strict checkpoint')
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError('Invalid W2C')
        if colour.shape != (3, 4) or not np.isfinite(colour).all():
            raise ValueError('Invalid recorded exposure')
        delta = float(np.max(np.abs(pose - np.asarray(live[name]['Rt']))))
        orthogonality = float(np.max(np.abs(pose[:3, :3].T @ pose[:3, :3] - np.eye(3))))
        if delta != 0 or orthogonality > 5e-5 or np.linalg.det(pose[:3, :3]) <= 0:
            raise ValueError('Pose save mismatch/nonrigid rotation')
        focal = float(row.get('f', metadata['config']['f']))
        if not math.isfinite(focal) or focal <= 0:
            raise ValueError('Invalid focal')
        result.append({'name': name, 'pose_trace_max_abs': delta, 'rotation_orthogonality_max_abs': orthogonality,
                       'exposure_recorded_identity_max_abs': float(np.max(np.abs(colour - np.eye(3, 4)))),
                       'exposure_serialized': 'colour_corr' in row, 'focal': focal})
    return result


def audit():
    """Only reads local JSON; leaves all original evidence unchanged."""
    result = {'status': 'PASS_SCOPED_CHECKPOINT_TRACE_CHECK', 'diagnostic': True, 'cases': [],
              'implementation_claim': 'Loss/update, camera metadata and exposure provenance only; not quality/convergence proof.',
              'official_commit': OFFICIAL_COMMIT}
    for case in CASES:
        origin = SOURCE / case
        manifest, events, losses = (read(origin / f) for f in ('input_manifest.json', 'events.json', 'losses.json'))
        names = [r['name'] for r in manifest['input']]
        seen = [r['name'] for r in events if r['kind'] == 'input_seen']
        if seen != names or manifest['test_hold'] != -1 or manifest['reference_poses_used'] or manifest['project_heldout_rgb_used']:
            raise ValueError('Strict input provenance mismatch')
        first = event_for_epoch(events, 0)
        retained = [r['name'] for r in first['keyframes']]
        if not set(retained) <= set(names):
            raise ValueError('Unknown retained keyframe')
        row = {'case': case, 'input_frames': len(names), 'retained_frames': len(retained), 'epochs': [],
               'sources': {f: sha256(origin / f) for f in ('input_manifest.json', 'events.json', 'losses.json', 'summary.json')}}
        for epoch in EPOCHS:
            model = checkpoint(case, epoch)
            event = event_for_epoch(events, epoch)
            recorded = inspect_checkpoint(read(model / 'metadata.json'), event, retained)
            steps = [r for r in events[:event['index']] if r['kind'] == 'gaussian_step']
            expected = 30 + epoch * len(retained)
            if len(steps) != expected or any(s['is_test'] for s in steps):
                raise ValueError('Actual update count or held-out update violation')
            loss_slice = losses[:expected]
            if len(loss_slice) != expected or not all(math.isfinite(r['loss']) for r in loss_slice):
                raise ValueError('Missing/nonfinite loss')
            row['epochs'].append({'epoch': epoch, 'metadata_sha256': sha256(model / 'metadata.json'),
                'actual_Gaussian_updates': expected, 'cameras': recorded,
                'loss_last_up_to_30_mean': float(np.mean([r['loss'] for r in loss_slice[-30:]])),
                'sidecar_source_save_event_index': event['index'],
                'note': 'Loss means use changing random train views; no plateau/convergence decision.'})
        result['cases'].append(row)
    result['exposure_finding'] = 'Official JSON does not save colour_corr. Per-save trace retains train-only matrices; raw heldout renderer deliberately applies no per-image exposure and does not depend on restoration.'
    result['formal_publication'] = 'NOT_REQUESTED: diagnostic checkpoints are intentionally refused by p4.validation_results; do not falsify diagnostic=False.'
    save(OUT / 'cpu_audit.json', result)
    print(json.dumps({'status': result['status'], 'models': 8, 'cases': len(result['cases'])}))


def identities():
    vendor = ROOT / 'vendor/i3dgs'
    commit = subprocess.check_output(['git', '-C', str(vendor), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(vendor), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if commit != OFFICIAL_COMMIT or dirty:
        raise ValueError('Pinned native source changed')
    paths = ('vendor/i3dgs/scripts/train_eval_all.py', 'vendor/i3dgs/scene/keyframe.py',
             'vendor/i3dgs/scene/scene_model.py', 'vendor/i3dgs/scene/scene_model_renderer.py',
             'p4/part2/evaluation.py', 'p4/part2/pipeline.py', 'p4/evaluate.py', 'p4/geometry.py',
             'p4/evaluation_protocol.py', 'scripts/baseline_foundation_20261007/i3dgs_exposure.py')
    return {'commit': commit, 'files': {p: sha256(ROOT / p) for p in paths}, 'wrapper_sha256': sha256(Path(__file__))}


def prepare():
    """CPU only. Bind all snapshots and camera plans before opening heldout RGB."""
    if os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('Prepare on CPU; no GPU reservation needed')
    from p4.evaluation_protocol import verify_policy_sources
    from p4.part2.pipeline import metadata_cameras
    from p4.geometry import write_colmap_text
    from p4.evaluate import prepare_evaluation
    prepared = ROOT / 'data/prepared/Re10k-1'
    policy = verify_policy_sources('Re10k-1', prepared, VALIDATION)
    scope = policy['scenes']['Re10k-1']
    prepared_manifest = read(prepared / 'manifest.json')
    frame_map = {f['image_name']: f for f in prepared_manifest['frames']}
    approved_names = scope['validation_names']
    spec = importlib.util.spec_from_file_location('native_camera_io', ROOT / 'vendor/i3dgs/dataloaders/read_write_model.py')
    native_io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native_io)
    cpu = read(OUT / 'cpu_audit.json')
    if cpu['status'] != 'PASS_SCOPED_CHECKPOINT_TRACE_CHECK':
        raise ValueError('CPU trace checks incomplete')
    cases = []
    for case in CASES:
        origin = SOURCE / case
        audited = next(r for r in cpu['cases'] if r['case'] == case)
        for name, digest in audited['sources'].items():
            if sha256(origin / name) != digest:
                raise ValueError('Previously audited source trace changed')
        manifest, events = read(origin / 'input_manifest.json'), read(origin / 'events.json')
        attempted = [r['name'] for r in manifest['input']]
        if set(attempted) & set(approved_names):
            raise ValueError('Validation names leaked into training')
        protocol = {'frames': [{'name': name, 'size': frame_map[name]['processed_size']} for name in attempted]}
        for epoch in EPOCHS:
            source = checkpoint(case, epoch)
            folder = OUT / case / f'epoch_{epoch}'
            dataset = folder / 'camera_dataset'
            (dataset / 'images').mkdir(parents=True, exist_ok=False)
            for r in manifest['input']:
                image = origin / 'input/images' / r['name']
                if (sha256(image) != r['sha256'] or r['sha256'] != frame_map[r['name']]['processed_sha256']
                        or r['native_is_test'] or frame_map[r['name']]['split'] != 'train'):
                    raise ValueError('Train input changed')
                (dataset / 'images' / r['name']).symlink_to(image.resolve())
            metadata = read(source / 'metadata.json')
            if sha256(source / 'metadata.json') != next(r['metadata_sha256'] for r in audited['epochs'] if r['epoch'] == epoch):
                raise ValueError('Previously audited checkpoint metadata changed')
            camera_model = metadata_cameras(metadata, protocol)
            write_colmap_text(dataset / 'sparse/0', camera_model)
            save(dataset / 'manifest.json', {'input_names': attempted, 'source_manifest_sha256': sha256(prepared / 'manifest.json')})
            plan = prepare_evaluation(prepared, dataset, split='validation')
            lookup = {r['image_name']: r for r in plan['targets']}
            plan['targets'] = [lookup[n] for n in approved_names]
            if any(r['processed_sha256'] != scope['validation_processed_sha256'][r['image_name']] for r in plan['targets']):
                raise ValueError('Validation RGB binding changed')
            native_cams, native_images, _ = native_io.read_model(str(source / 'sparse/0'), ext='.bin')
            native_by_name = {r.name: r for r in native_images.values()}
            export = []
            for camera in camera_model.images.values():
                native = native_by_name[camera.name]
                pose = np.eye(4)
                pose[:3, :3] = native_io.qvec2rotmat(native.qvec)
                pose[:3, 3] = native.tvec
                native_camera = native_cams[native.camera_id]
                expected = camera_model.cameras[camera.camera_id]
                values = native_camera.params
                # Official native export uses integer centres; project adds +0.5 for COLMAP pixel boundaries.
                error = float(np.max(np.abs(pose - camera.w2c)))
                k_error = float(np.max(np.abs(np.asarray([values[0], values[0], values[1]+.5, values[2]+.5]) -
                                               np.asarray([expected.K[0, 0], expected.K[1, 1], expected.K[0, 2], expected.K[1, 2]]))))
                if error > 2e-6 or k_error > 1e-6 or native_camera.model != 'SIMPLE_PINHOLE':
                    raise ValueError('Native binary vs project metadata camera mismatch')
                export.append({'name': camera.name, 'pose_max_abs': error, 'K_after_half_pixel_max_abs': k_error})
            event = event_for_epoch(events, epoch)
            row = {'case': case, 'epoch': epoch, 'model': str(source),
                   'model_sha256': {name: sha256(source / name) for name in FILES},
                   'input_manifest_sha256': sha256(origin / 'input_manifest.json'),
                   'events_sha256': sha256(origin / 'events.json'), 'export_camera_checks': export,
                   'actual_Gaussian_updates': 30 + epoch * len(metadata['keyframes'])}
            save(folder / 'exposure_sidecar.json', {'source': 'Recorded immediate post-save native event, no image fitting',
                'model_metadata_sha256': row['model_sha256']['metadata.json'], 'save_event_index': event['index'], 'keyframes': event['keyframes']})
            save(folder / 'evaluation_plan.json', plan)
            row['plan_sha256'] = sha256(folder / 'evaluation_plan.json')
            row['sidecar_sha256'] = sha256(folder / 'exposure_sidecar.json')
            cases.append(row)
    criteria = {'status': 'PREDECLARED_VALIDATION_ONLY_DIAGNOSTIC', 'source_identity': identities(),
                'cpu_audit_sha256': sha256(OUT / 'cpu_audit.json'), 'validation_policy_sha256': sha256(VALIDATION),
                'cases': cases, 'expected_models': 8, 'expected_validation_renders': 88,
                'expected_GPU_minutes': [1, 4], 'GPU_hard_seconds': 480,
                'acceptance': {'exact_target_membership': approved_names, 'all_RGB_metrics_finite': True,
                    'loaded_pose_atol': 2e-6, 'restored_exposure_atol': 1e-7, 'independent_exposure_RGB_atol': 1e-6,
                    'input_and_model_immutable': True, 'no_quality_ranking_or_plateau_threshold': True},
                'interpretation': 'All epochs disclosed; 100 fixed beforehand, no best checkpoint selection. Report diagnostic validation only. Official metric protocol differs; current project raw exposure policy retained.',
                'training': False, 'test_RGB_opened': False, 'exposure_fit': False, 'formal_protocol_changed': False}
    save(OUT / 'criteria.json', criteria)
    print(json.dumps({'status': criteria['status'], 'models': len(cases), 'validation_images': 88}))


def gpu():
    import torch
    from PIL import Image
    from types import SimpleNamespace
    from scripts.part2_native import prepare_runtime
    from p4.part2.evaluation import I3DGSEvaluator, config
    from p4.evaluate import _atomic_png, aggregate_metrics
    from p4.evaluation_protocol import select_saved_rows
    from scripts.baseline_foundation_20261007.i3dgs_exposure import restore_keyframe_colour
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name():
        raise RuntimeError('Allocated A40 required')
    criteria = read(OUT / 'criteria.json')
    if criteria['source_identity'] != identities() or criteria['validation_policy_sha256'] != sha256(VALIDATION):
        raise ValueError('Frozen implementation/protocol changed')
    os.chdir(prepare_runtime(OUT / 'runtime'))
    import urllib.request
    def forbid_network(*args, **kwargs):
        raise RuntimeError('No network/download during evaluation')
    urllib.request.urlopen = forbid_network
    torch.hub.download_url_to_file = forbid_network
    started = time.monotonic()
    outputs, evaluator = [], None
    save(OUT / 'started.json', {'job_id': os.environ['SLURM_JOB_ID'], 'criteria_sha256': sha256(OUT / 'criteria.json'), 'training': False})
    for case in criteria['cases']:
        folder = OUT / case['case'] / f"epoch_{case['epoch']}"
        source = Path(case['model'])
        for name, digest in case['model_sha256'].items():
            if sha256(source / name) != digest:
                raise ValueError('Frozen checkpoint changed')
        if sha256(folder / 'evaluation_plan.json') != case['plan_sha256'] or sha256(folder / 'exposure_sidecar.json') != case['sidecar_sha256']:
            raise ValueError('Frozen camera/sidecar changed')
        if evaluator is None:
            evaluator = I3DGSEvaluator(source)
        else:
            from scene.scene_model import SceneModel
            del evaluator.scene
            torch.cuda.empty_cache()
            evaluator.scene = SceneModel.from_scene(str(source), SimpleNamespace(render_tau=config()['evaluation']['render_tau']))
        sidecar = read(folder / 'exposure_sidecar.json')
        exposure_checks = []
        # Every saved camera is checked; first/last camera also exercises actual native rendering.
        for index, recorded in enumerate(sidecar['keyframes']):
            keyframe = evaluator.scene.keyframes[index]
            if keyframe.info['name'] != recorded['name']:
                raise ValueError('Native reload changed order')
            pose_error = float((keyframe.get_Rt() - torch.tensor(recorded['Rt'], device='cuda')).abs().max())
            restored = torch.tensor(recorded['colour_corr'], device='cuda')
            before = float((keyframe.colour_corr - restored).abs().max())
            restore_keyframe_colour(keyframe, recorded, torch)
            after = float((keyframe.colour_corr - restored).abs().max())
            rgb_error = None
            if index in {0, len(sidecar['keyframes']) - 1}:
                with torch.no_grad():
                    raw = evaluator.scene.render_from_id(index, compensate_exposure=False)['render']
                    independent = (restored[:, :3] @ raw.reshape(3, -1) + restored[:, 3:4]).clamp(0, 1).reshape_as(raw)
                    actual = evaluator.scene.apply_compensation(keyframe, raw)
                    if not torch.isfinite(raw).all().item():
                        raise ValueError('Nonfinite loaded hierarchy render')
                    rgb_error = float((actual - independent).abs().max())
            if pose_error > 2e-6 or after > 1e-7 or (rgb_error is not None and rgb_error > 1e-6):
                raise ValueError('Reload/exposure contract failed')
            exposure_checks.append({'name': recorded['name'], 'pose_max_abs': pose_error,
                'reload_identity_vs_recorded_max_abs': before, 'restored_max_abs': after, 'independent_RGB_max_abs': rgb_error})
        save(folder / 'reload_checks.json', exposure_checks)
        plan, rows = read(folder / 'evaluation_plan.json'), []
        destination = folder / 'diagnostic_validation'
        for target in plan['targets']:
            path = ROOT / 'data/prepared/Re10k-1' / target['processed_path']
            if sha256(path) != target['processed_sha256']:
                raise ValueError('Approved validation RGB changed')
            with Image.open(path) as image:
                if image.mode != 'RGB' or image.size != (target['width'], target['height']):
                    raise ValueError('Validation dimensions/mode changed')
                rgb = np.asarray(image).copy()
            pixels, metrics = evaluator.frame(target, rgb)
            relative = 'renders/' + target['image_name']
            _atomic_png(destination / relative, pixels)
            rows.append({'image_name': target['image_name'], 'target_sha256': target['processed_sha256'],
                         'render_path': relative, 'render_sha256': sha256(destination / relative), **metrics})
        policy_checked = select_saved_rows('Re10k-1', rows, read(VALIDATION), 'validation')
        save(destination / 'per_frame.json', policy_checked)
        result = {'status': 'complete', 'diagnostic': True, 'formal_baseline': False, 'scene': 'Re10k-1',
            'split': 'validation', 'case': case['case'], 'epoch': case['epoch'], 'actual_Gaussian_updates': case['actual_Gaussian_updates'],
            'model_inputs': case, 'metrics': aggregate_metrics(rows, [r['image_name'] for r in plan['targets']]),
            'per_frame_sha256': sha256(destination / 'per_frame.json'), 'exposure': 'RAW_NO_HELDOUT_FIT',
            'alignment': plan['alignment'], 'pose_metrics': plan['pose_metrics'], 'training': False,
            'validation_policy_sha256': sha256(VALIDATION), 'test_RGB_opened': False,
            'metric_protocol': 'PSNR_float_RGB; standard_3DGS_SSIM_11_sigma1.5_zero_padding; LPIPS_AlexNet_v0.1_normalized_minus1_plus1',
            'publication': 'Scoped diagnostic only. Formal p4.validation_results deliberately rejects diagnostic=True.'}
        for name, digest in case['model_sha256'].items():
            if sha256(source / name) != digest:
                raise ValueError('Evaluation modified original model')
        save(destination / 'summary.json', result)
        outputs.append(result)
    save(OUT / 'gpu_summary.json', {'status': 'PASS_SCOPED_RELOAD_AND_VALIDATION', 'diagnostic': True,
        'models': outputs, 'wall_seconds': time.monotonic() - started,
        'interpretation': 'No baseline convergence/fairness claim and no automatic formal replacement. All fixed epochs retained.'})
    print('Completed8 checkpoint reloads and88 validation renders; no training or test selection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit', 'prepare', 'gpu'])
    args = parser.parse_args()
    globals()[args.mode]()
