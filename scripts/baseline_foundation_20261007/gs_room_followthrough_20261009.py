"""Official room and project adapter: frozen bridge, real entry short/full runs."""
import argparse
import importlib.util
import math
import os
from pathlib import Path
import random
import runpy
import shutil
import subprocess
import sys
import time

import gs_validate as observer_lib
import official_gs_room as official
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009/gs_room'
VENDOR = ROOT / 'vendor/gaussian-splatting'
ROLES = ('native_a', 'native_b', 'project')
SHORT = 1000


def prepare():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    import numpy as np
    from PIL import Image
    from plyfile import PlyData
    OUT.mkdir(parents=True, exist_ok=False)
    sources = official.source_identity()
    manifest = official.verify_bound()
    official.verify_cache()
    decoder = runpy.run_path(str(VENDOR / 'scene/colmap_loader.py'))
    ext = decoder['read_extrinsics_binary'](str(official.DATA / 'sparse/0/images.bin'))
    intr = decoder['read_intrinsics_binary'](str(official.DATA / 'sparse/0/cameras.bin'))
    xyz, rgb, error = decoder['read_points3D_binary'](str(official.DATA / 'sparse/0/points3D.bin'))
    # Match original file order, not sorted original point identifiers.
    p = PlyData.read(str(official.DATA / 'sparse/0/points3D.ply'))['vertex'].data
    ply_xyz = np.stack([p[n] for n in ('x', 'y', 'z')], axis=1)
    ply_rgb = np.stack([p[n] for n in ('red', 'green', 'blue')], axis=1)
    if not np.array_equal(ply_xyz, xyz.astype(np.float32)) or not np.array_equal(ply_rgb, rgb):
        raise ValueError('Existing official point cache differs from authoritative point binary/order')
    bridge = OUT / 'dataset'
    sparse = bridge / 'sparse/0'
    sparse.mkdir(parents=True)
    (bridge / 'images').mkdir()
    by_name = {im.name: im for im in ext.values()}
    cameras, image_lines, frame_rows = [], [], []
    effective = []
    for index, name in enumerate(manifest['train_names'], 1):
        im = by_name[name]
        camera = intr[im.camera_id]
        source = official.DATA / 'images_2' / name
        with Image.open(source) as image:
            width, height = image.size
        params = np.asarray(camera.params, float)
        if camera.model == 'SIMPLE_PINHOLE':
            fx0 = fy0 = params[0]
        elif camera.model == 'PINHOLE':
            fx0, fy0 = params[:2]
        else:
            raise ValueError('Official undistorted camera required')
        fx = fx0 * width / camera.width
        fy = fy0 * height / camera.height
        # Native renderer uses FoV and a centered principal point. State this
        # effective convention explicitly rather than claiming raw-K equality.
        cameras.append(f'{index} PINHOLE {width} {height} {fx:.17g} {fy:.17g} {width/2:.17g} {height/2:.17g}')
        vals = [*im.qvec, *im.tvec]
        image_lines += [f'{index} ' + ' '.join(format(float(v), '.17g') for v in vals) + f' {index} {name}', '']
        (bridge / 'images' / name).symlink_to(source.resolve())
        frame_rows.append({'name': name, 'sha256': sha(source)})
        effective.append({'name': name, 'source_image_id': im.id, 'source_camera_id': im.camera_id,
            'raw_camera_model': camera.model, 'raw_dimensions': [camera.width, camera.height], 'raw_params': params.tolist(),
            'output_dimensions': [width, height], 'effective_K': [[fx, 0., width/2], [0., fy, height/2], [0., 0., 1.]],
            'qvec_wxyz': im.qvec.tolist(), 'tvec_w2c': im.tvec.tolist()})
    (sparse / 'cameras.txt').write_text('\n'.join(cameras) + '\n')
    (sparse / 'images.txt').write_text('\n'.join(image_lines) + '\n')
    with (sparse / 'points3D.txt').open('x') as stream:
        for i, (point, color, err) in enumerate(zip(xyz, rgb, error), 1):
            stream.write(f'{i} ' + ' '.join(format(float(v), '.17g') for v in point) +
                ' ' + ' '.join(str(int(v)) for v in color) + f' {float(np.asarray(err).item()):.17g}\n')
    save(bridge / 'manifest.json', {'schema_version': 1, 'split': 'train', 'frames': frame_rows,
        'test_names': manifest['test_names'], 'reference_poses_used': False,
        'scope': 'Official reproduction data adaptation; released full-source SfM cameras/cloud, NOT strict project input-information protocol.',
        'input_information': 'Full-source released SfM cloud includes information from all source images. Only272TRAIN RGBs enter Gaussian optimization.',
        'point_ids': 'Sequential IDs preserve native binary/PLY row order; no numeric point/color change.',
        'camera_model': 'Native effective centered FoV; raw intrinsics preserved separately in bridge audit.',
        'source': str(official.DATA), 'source_manifest_sha256': sha(official.OUT / 'input_manifest.json')})
    from p4.train import validate_training_dataset
    model, fingerprint = validate_training_dataset(bridge)
    assert len(model.images) == 272 and len(model.points3D) == len(xyz)
    parsed_xyz = np.stack([model.points3D[i].xyz for i in sorted(model.points3D)]).astype(np.float32)
    assert np.array_equal(parsed_xyz, ply_xyz)
    # This shadow RNG simulates precisely the released Scene list shuffles.
    r = random.Random(0)
    training_order = list(manifest['train_names']); testing_order = list(manifest['test_names'])
    r.shuffle(training_order); r.shuffle(testing_order)
    sequence, remaining = [], list(range(len(training_order)))
    for _ in range(30000):
        if not remaining: remaining = list(range(len(training_order)))
        sequence.append(training_order[remaining.pop(r.randint(0, len(remaining)-1))])
    save(OUT / 'expected_camera_sequence.json', sequence)
    sources['project'] = {p: sha(ROOT / p) for p in observer_lib.TRACKED}
    sources['wrapper'] = sha(Path(__file__))
    save(OUT / 'bridge_audit.json', {'status': 'PASS_CPU_BRIDGE', 'train': 272, 'test': 39,
        'points': len(xyz), 'points_float32_and_colors_exact': True, 'dataset_fingerprint': fingerprint,
        'source_cameras': effective, 'native_point_cache_sha256': sha(official.DATA / 'sparse/0/points3D.ply')})
    save(OUT / 'criteria.json', {'sources': sources, 'seed': 0, 'optimization_iterations': 30000,
        'dataset_files': {p: sha(bridge / p) for p in ['manifest.json', 'sparse/0/cameras.txt', 'sparse/0/images.txt', 'sparse/0/points3D.txt']},
        'short_stop_after': SHORT, 'roles': list(ROLES), 'train': 272, 'test': 39,
        'camera_sequence_sha256': sha(OUT / 'expected_camera_sequence.json'),
        'source_manifest_sha256': sha(official.OUT / 'input_manifest.json'),
        'dataset_fingerprint': fingerprint, 'first_loss_abs': 2e-6, 'first_tensor_abs': 2e-6, 'first_tensor_rtol': 2e-4,
        'exact_gates': ['frame sequence', 'LR sequence', 'initial shape/point order', 'density/reset trigger sequence', 'finite loss'],
        'numeric_policy': 'First-step tolerances copied from prior criteria before this test. Report native-repeat spread and project deltas. No posthoc PSNR threshold or tolerance enlargement.',
        'native_path': 'Original native training function with default options, eval=True, images_2, original full source; no p4 import.',
        'project_path': 'Unmodified p4.train; effective camera/point bridge; observer consumes the39test-list shuffle after Scene to match official Python RNG. No test RGB loaded in project worker.',
        'additional_config_differences': ['Native images on CUDA versus projectCPU; identical RGB values must be checked',
             'Project disables unused exposure optimizer/depth term; original native also has no depth/trained exposure input in this case'],
        'full_scope': 'Full30kproject adaptation validation, separate from formal3sceneproject results. Native old30k is contextual sameversion reference; matching shorttrace is prerequisite, not proof of long equivalence.',
        'full_requires_user_approval_over30min': True, 'no_downloads': True})
    print('Official room CPU bridge ready;272trainingimages,39heldout; pointorder preserved')


class ShortBoundary(Exception):
    pass


class Observer(observer_lib.Observer):
    def __init__(self, function, torch, folder, role, stop):
        super().__init__(function, torch, folder, 'native' if role.startswith('native') else 'p1', 0)
        self.role = role
        self.stop = stop
        self.rng_bridge_applied = False

    def snapshot(self, phase, step, model):
        # Small evidence: full first-state/gradients, then scalar traces; no
        # repetitive giant parameter dumps throughout the long run.
        if step not in (0, 1): return
        return super().snapshot(phase, step, model)

    def __call__(self, frame, event, arg):
        if frame.f_code is self.function.__code__ and event == 'line' and frame.f_lineno == self.begin_line:
            v = frame.f_locals
            iteration = v['iteration']
            if iteration == 1 and self.role == 'project' and not self.rng_bridge_applied:
                values = list(read(official.OUT / 'input_manifest.json')['test_names'])
                random.shuffle(values)
                self.rng_bridge_applied = True
            if iteration == 1:
                scene = v['scene']
                camera_rows = [{'name': cam.image_name, 'width': cam.image_width, 'height': cam.image_height,
                    'world_view': cam.world_view_transform.detach().cpu().tolist(),
                    'full_projection': cam.full_proj_transform.detach().cpu().tolist(),
                    'center': cam.camera_center.detach().cpu().tolist()} for cam in scene.getTrainCameras()]
                save(self.folder.parent / 'camera_contract.json', {'cameras': camera_rows, 'extent': float(scene.cameras_extent),
                    'python_rng_sha256': __import__('hashlib').sha256(repr(random.getstate()).encode()).hexdigest()})
            if self.stop and iteration == self.stop + 1:
                raise ShortBoundary()
        return super().__call__(frame, event, arg)


def worker(role, full=False, approved=False):
    c = read(OUT / 'criteria.json')
    if full and (role != 'project' or not approved):
        raise ValueError('Explicit approved isolated project full execution required')
    if sha(Path(__file__)) != c['sources']['wrapper'] or official.source_identity() != {k: v for k, v in c['sources'].items() if k not in {'project', 'wrapper'}}:
        raise ValueError('Pinned source changed')
    if any(sha(ROOT / p) != h for p, h in c['sources']['project'].items()):
        raise ValueError('Project source changed')
    official.verify_bound()
    if any(sha(OUT / 'dataset' / p) != h for p, h in c['dataset_files'].items()):
        raise ValueError('Bridge source changed')
    sys.path.insert(0, str(VENDOR))
    import torch
    import numpy as np
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Allocated A40 required')
    import urllib.request
    def no_network(*a, **kw): raise RuntimeError('GPU validation forbids downloads')
    urllib.request.urlopen = no_network; torch.hub.download_url_to_file = no_network
    folder = OUT / ('full_project' if full else role)
    folder.mkdir(exist_ok=False)
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.cuda.set_device(0); torch.backends.cudnn.benchmark = False
    if role.startswith('native'):
        spec = importlib.util.spec_from_file_location('room_independent_native', VENDOR / 'train.py')
        native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
        parser = argparse.ArgumentParser()
        lp = native.ModelParams(parser); op = native.OptimizationParams(parser); pp = native.PipelineParams(parser)
        args = parser.parse_args([])
        args.source_path = str(official.DATA); args.model_path = str(folder / 'training')
        args.eval = True; args.images = 'images_2'
        function = native.training; cls = native.GaussianModel
        invoke = lambda: function(lp.extract(args), op.extract(args), pp.extract(args), [], [], [], None, -1)
        extra = {'native_options': vars(args), 'reference_p4_imports': [k for k in sys.modules if k == 'p4' or k.startswith('p4.')],
                 'native_FUSED_SSIM_AVAILABLE': native.FUSED_SSIM_AVAILABLE, 'native_SPARSE_ADAM_AVAILABLE': native.SPARSE_ADAM_AVAILABLE}
        if native.FUSED_SSIM_AVAILABLE or native.SPARSE_ADAM_AVAILABLE:
            raise ValueError('Runtime branch differs from pinned previous full reference; review before training')
    else:
        from p4 import train as project
        args = project.make_parser().parse_args(['--dataset', str(OUT / 'dataset'), '--output', str(folder / 'training'),
            '--iterations', '30000', '--seed', '0', '--checkpoint-every', '30000', '--checkpoint-iterations', '30000'])
        function = project.train
        cls = __import__('scene', fromlist=['GaussianModel']).GaussianModel
        invoke = lambda: function(args)
        extra = {'project_options': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 'rng_consumption_adapter': 'Explicit dummy39test-list shuffle; no testRGB used.'}
    obs = Observer(function, torch, folder / 'observer', role, 0 if full else SHORT)
    originals = obs.instrument(cls)
    # Observer library writes exclusively under its explicit validation root.
    observer_lib.BASE = OUT
    started = time.monotonic(); bounded = False; failure = None
    save(folder / 'started.json', {'role': role, 'full': full, 'job_id': os.environ['SLURM_JOB_ID'],
        'criteria_sha256': sha(OUT / 'criteria.json'), 'approved_over30min': approved})
    try:
        sys.settrace(obs)
        invoke()
    except ShortBoundary:
        bounded = True
    except Exception as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        sys.settrace(None)
        for name, original in originals.items(): setattr(cls, name, original)
        obs.finish(extra)
        save(folder / 'execution.json', {'wall_seconds': time.monotonic() - started, 'failure': failure,
            'intentional_short_boundary': bounded, 'iterations_observed': len(obs.rows),
            'status': 'FULL_EXECUTION_RETURNED' if full and failure is None else 'SHORT_BOUNDARY' if bounded else 'FAILED',
            'project_failed_status_file_note': 'ShortBoundary intentionally interrupts after1000completeupdates; this diagnostic model is not resumed or promoted.'})
    if role.startswith('native') and any(k == 'p4' or k.startswith('p4.') for k in sys.modules):
        raise RuntimeError('Official reference imported project code')


def compare():
    import torch
    c = read(OUT / 'criteria.json')
    trace = {role: read(OUT / role / 'observer/trace.json') for role in ROLES}
    expected = read(OUT / 'expected_camera_sequence.json')[:SHORT]
    checks = {'native_no_project_import': all(not trace[r]['reference_p4_imports'] for r in ROLES[:2])}
    for role in ROLES:
        rows = trace[role]['rows']
        checks[role + '_count_finite'] = len(rows) == SHORT and all(math.isfinite(r['loss']) for r in rows)
        # Native image_name retains extensions in the pinned release.
        checks[role + '_camera_sequence'] = [r['camera'] for r in rows] == expected
    differences = {}
    def key(events):
        return [(e['iteration'], e['method'], '<entry>' if e['caller'] in {'training','train'} else e['caller']) for e in events]
    def load(role, name):
        return torch.load(OUT / role / 'observer' / name, map_location='cpu', weights_only=False)
    for role in ('native_b', 'project'):
        a, b = trace['native_a'], trace[role]
        checks[role + '_LR'] = [r['lr'] for r in a['rows']] == [r['lr'] for r in b['rows']]
        checks[role + '_first_loss'] = abs(a['rows'][0]['loss'] - b['rows'][0]['loss']) <= c['first_loss_abs']
        checks[role + '_schedule'] = key(a['events']) == key(b['events'])
        ca, cb = read(OUT / 'native_a/camera_contract.json'), read(OUT / role / 'camera_contract.json')
        checks[role + '_RNG_before_sampling'] = ca['python_rng_sha256'] == cb['python_rng_sha256']
        cameras = observer_lib.tensor_compare(ca['cameras'], cb['cameras'], c['first_tensor_abs'], c['first_tensor_rtol'], torch)
        checks[role + '_all_camera_matrices'] = cameras['passed']
        checks[role + '_extent'] = abs(ca['extent'] - cb['extent']) <= c['first_tensor_abs'] + c['first_tensor_rtol'] * abs(ca['extent'])
        ia, ib = load('native_a', 'initial_0000.pth'), load(role, 'initial_0000.pth')
        initial = observer_lib.tensor_compare(ia['gaussians'], ib['gaussians'], c['first_tensor_abs'], c['first_tensor_rtol'], torch)
        ba, bb = load('native_a', 'first_batch.pth'), load(role, 'first_batch.pth')
        batch = observer_lib.tensor_compare(ba, bb, c['first_tensor_abs'], c['first_tensor_rtol'], torch)
        checks[role + '_initial_parameters'] = initial['passed']
        checks[role + '_first_batch'] = batch['passed']
        ga, gb = load('native_a', 'backward_0001.pth'), load(role, 'backward_0001.pth')
        gradients = observer_lib.tensor_compare(ga['gradients'], gb['gradients'], c['first_tensor_abs'], c['first_tensor_rtol'], torch)
        checks[role + '_first_gradient'] = gradients['passed']
        pa, pb = load('native_a', 'post_0001.pth'), load(role, 'post_0001.pth')
        updates = observer_lib.tensor_compare(pa['gaussians'], pb['gaussians'], c['first_tensor_abs'], c['first_tensor_rtol'], torch)
        deltas = [abs(x['loss']-y['loss']) for x, y in zip(a['rows'], b['rows'])]
        differences[role] = {'max_loss_delta': max(deltas), 'mean_loss_delta': sum(deltas)/len(deltas),
            'final_loss_delta': deltas[-1], 'initial_tensor_comparison': initial, 'first_batch_comparison': batch,
            'all_camera_comparison': cameras, 'first_gradient_comparison': gradients, 'first_update_comparison': updates,
            'update_scope': 'Exact parameter-update comparison retained, including isotropic rotation ambiguity; no tolerance relaxed.',
            'density_counts_equal': [(e['before'],e['after']) for e in a['events']] == [(e['before'],e['after']) for e in b['events']]}
    save(OUT / 'short_comparison.json', {'status': 'PASS_PREDECLARED_SHORT_GATES' if all(checks.values()) else 'FAIL',
        'checks': checks, 'differences': differences, 'full_equivalence': 'UNVERIFIED',
        'scope': '1000steps with real default30kschedule, SHstep1000, density600..1000; no opacity reset until3000.'})
    print('PASS_PREDECLARED_SHORT_GATES' if all(checks.values()) else 'FAIL_SHORT_GATES')


def short():
    for role in ROLES:
        path = OUT / (role + '.log')
        with path.open('x') as stream:
            subprocess.run([sys.executable, '-B', str(Path(__file__)), 'worker', '--role', role],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
    compare()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare','worker','short','compare','full'])
    p.add_argument('--role', choices=ROLES, default='project')
    p.add_argument('--approved-over30min', action='store_true')
    args = p.parse_args()
    {'prepare': prepare, 'worker': lambda: worker(args.role), 'short': short, 'compare': compare,
     'full': lambda: worker('project', True, args.approved_over30min)}[args.mode]()
