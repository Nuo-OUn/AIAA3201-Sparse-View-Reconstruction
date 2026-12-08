"""Isolated, pinned official 3DGS room benchmark; prepare/bind/cache are CPU only.

GPU stages execute the original CLI through runpy. The only runtime additions are
network-download refusal and passive densification timing/point-count observers.
The independent 1k probe never continues automatically into the separate 30k run.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import zlib

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
OUT = BASE / 'official_gs_room'
VENDOR = ROOT / 'vendor/gaussian-splatting'
RAW = ROOT / 'data/raw/official_validation/mipnerf360/room'
DATA = OUT / 'dataset/mipnerf360/room'
COMMIT = '54c035f7834b564019656c3e3fcc3646292f727d'
CACHE = OUT / 'metric_cache'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def git(*args, cwd=VENDOR):
    return subprocess.check_output(['git', '-C', str(cwd), *args], text=True).strip()


def source_identity():
    head = git('rev-parse', 'HEAD')
    dirty = git('diff', '--ignore-submodules=untracked', '--name-only', 'HEAD')
    if head != COMMIT or dirty:
        raise ValueError('Pinned official tracked sources changed: ' + dirty)
    submodules = []
    def walk(repo):
        for line in git('ls-tree', '-r', 'HEAD', cwd=repo).splitlines():
            fields, relative = line.split('\t', 1)
            mode, kind, expected = fields.split()
            if mode != '160000':
                continue
            path = repo / relative
            initialized = (path / '.git').exists()
            row = {'path': str(path.relative_to(VENDOR)), 'gitlink': expected,
                   'initialized': initialized}
            if initialized:
                row['head'] = git('rev-parse', 'HEAD', cwd=path)
                row['tracked_diff'] = git('diff', '--ignore-submodules=untracked', '--name-only', 'HEAD', cwd=path)
                if row['head'] != expected or row['tracked_diff']:
                    raise ValueError('Official initialized submodule changed: ' + str(path))
                walk(path)
            submodules.append(row)
    walk(VENDOR)
    paths = [VENDOR / p for p in git('ls-files', '*.py', '.gitmodules').splitlines()]
    return {'commit': head, 'tracked_diff': dirty, 'submodules': sorted(submodules, key=lambda r: r['path']),
            'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), *paths]}}


def argv(stage):
    model = OUT / ('probe/model' if stage == 'probe' else 'full/model')
    if stage in ('probe', 'full'):
        args = [str(VENDOR / 'train.py'), '-s', str(DATA), '-m', str(model), '--eval',
                '-i', 'images_2', '--disable_viewer', '--quiet', '--test_iterations', '-1']
        if stage == 'probe':
            args += ['--iterations', '1000', '--save_iterations', '1000']
        return args
    if stage == 'render':
        return [str(VENDOR / 'render.py'), '-m', str(model), '--iteration', '30000', '--skip_train', '--quiet']
    return [str(VENDOR / 'metrics.py'), '-m', str(model)]


def native_options(stage):
    namespace = runpy.run_path(str(VENDOR / 'arguments/__init__.py'))
    parser = argparse.ArgumentParser()
    for name in ('ModelParams', 'OptimizationParams', 'PipelineParams'):
        namespace[name](parser)
    # Execute the exact native parser.add_argument statements, not train imports.
    tree = ast.parse((VENDOR / 'train.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.If) and '__name__' in ast.unparse(n.test))
    for node in main.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == 'parser.add_argument'):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(VENDOR / 'train.py'), 'exec'), {'parser': parser})
    options = vars(parser.parse_args(argv(stage)[1:]))
    options['save_iterations'] = options['save_iterations'] + [options['iterations']]
    return options


def prepare():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError('Existing official room evidence must be retained')
    index_path = BASE / 'asset_inventory/mipnerf360_zip_index.json'
    index = read(index_path)
    images = sorted([r for r in index['members'] if r['name'].startswith('room/images_2/')], key=lambda r: r['name'])
    sparse = [next(r for r in index['members'] if r['name'] == 'room/sparse/0/' + name)
              for name in ('cameras.bin', 'images.bin', 'points3D.bin')]
    if len(images) != 311 or not all(r['name'].endswith('.JPG') for r in images):
        raise ValueError('Unexpected approved room image inventory')
    names = [Path(r['name']).name for r in images]
    test = names[::8]
    full_options, probe_options = native_options('full'), native_options('probe')
    if (full_options['iterations'] != 30000 or full_options['depths'] != ''
            or full_options['train_test_exp'] or full_options['antialiasing']):
        raise ValueError('Reviewed official defaults changed')
    authors_path = BASE / 'official_reference/authors_results.json'
    plan = {'status': 'PREPARED_AWAITING_APPROVED_CPU_DOWNLOAD', 'sources': source_identity(),
            'inventory_sha256': sha(index_path), 'dataset_url': index['url'],
            'official_argv': {stage: argv(stage) for stage in ('probe', 'full', 'render', 'metrics')},
            'native_full_options': full_options, 'native_probe_options': probe_options,
            'images': images, 'sparse': sparse, 'train_names': [n for n in names if n not in set(test)], 'test_names': test,
            'split': {'train': 272, 'test': 39, 'rule': 'Official readColmapSceneInfo sorted images.bin names, index % 8 == 0 held out; rechecked against binary on CPU bind'},
            'features': {'depth': 'disabled: depths empty; no depth input',
                         'exposure': 'disabled in native renderer: train_test_exp=False', 'antialiasing': False,
                         'resolution': 'native -1: image widths above 1600 auto-downsample; actual dimensions recorded at bind',
                         'optimizer': 'default Adam; fused SSIM availability is recorded at runtime',
                         'seed': 'official safe_state: Python, NumPy, torch seed 0'},
            'protocol': 'Official SfM input benchmark, including supplied COLMAP sparse model; separate from strict project train-only initialization protocol.',
            'runtime_changes': ['refuse network downloads', 'passive densification timestamps and point counts; no tensor or RNG changes'],
            'probe': {'independent_steps': 1000, 'densification_expected_iterations': [600, 700, 800, 900, 1000],
                      'continuation_to_full': False, 'planning_time_after_allocation': '1–5 min including model export; unmeasured',
                      'full_time_inference': '1k includes early densification only; 30x walltime is a diagnostic extrapolation, not a reliable upper bound'},
            'full_gate': 'Requires completed 1k probe and separate --approve-full flag AND either an explicit estimate <=30 min or --user-approved-over-30-min; never automatic.',
            'resources': 'A40 x1, CPU x4, host RAM 24–32 GiB suggested; CPU prepare/bind/cache before GPU allocation',
            'budget': 'Probe first; no 30k runtime claim until measured. Full+render+metrics need separately bounded jobs; cumulative paid cap remains CNY 10.',
            'acceptance': ['Pinned source/submodules and immutable inputs verified', 'native final iteration PLY exists',
                           '39 exact test renders and targets', 'finite official PSNR/SSIM/LPIPS-VGG per-view and aggregate'],
            'authors_reference': {'source_sha256': sha(authors_path), 'room_ours_30000': read(authors_path)['ours_30000'],
                                  'version': '2023 published reference, not identical to pinned current-version implementation',
                                  'numerical_pass_margin': None, 'interpretation': 'Report differences and protocol/version limits; no invented 1 dB pass threshold'},
            'no_download_or_submission': True}
    write(OUT / 'plan.json', plan)
    return {'status': plan['status'], 'train': 272, 'test': 39, 'native_default_iterations': 30000}


def checked_plan():
    plan = read(OUT / 'plan.json')
    if plan['sources'] != source_identity():
        raise ValueError('Prepared sources changed')
    return plan


def bind_input():
    plan = checked_plan()
    receipt_path = BASE / 'asset_inventory/room_download.json'
    receipt = read(receipt_path)
    if receipt['status'] != 'VERIFIED' or receipt['inventory_sha256'] != plan['inventory_sha256']:
        raise ValueError('Approved verified room receipt required')
    files = {r['name']: r for r in receipt['files']}
    expected = plan['images'] + plan['sparse']
    if set(files) != {r['name'] for r in expected}:
        raise ValueError('CPU download manifest must contain exactly 311 JPG and three bin files')
    from PIL import Image
    bound = []
    for row in expected:
        path = RAW.parent / row['name']
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != row['bytes'] or zlib.crc32(payload) != row['crc32'] or files[row['name']]['sha256'] != digest:
            raise ValueError('Downloaded data changed: ' + str(path))
        record = {'name': row['name'], 'bytes': len(payload), 'sha256': digest}
        if row in plan['images']:
            with Image.open(path) as im:
                w, h = im.size
                record['image_size'] = [w, h]
                scale = w / 1600 if w > 1600 else 1
                record['native_resolution_minus1_size'] = [int(w / scale), int(h / scale)]
        bound.append(record)
    # Official binary decoder is pure CPU; no p4 parser or training module import.
    decoder = runpy.run_path(str(VENDOR / 'scene/colmap_loader.py'))
    cameras = decoder['read_extrinsics_binary'](str(RAW / 'sparse/0/images.bin'))
    names = sorted(row.name for row in cameras.values())
    if names != sorted(plan['train_names'] + plan['test_names']) or names[::8] != plan['test_names']:
        raise ValueError('Official binary image names do not match predeclared 272/39 split')
    if DATA.exists():
        raise FileExistsError('Refuse to overwrite prior bound dataset')
    (DATA / 'sparse/0').mkdir(parents=True)
    (DATA / 'images_2').symlink_to(RAW / 'images_2', target_is_directory=True)
    for row in plan['sparse']:
        source = RAW.parent / row['name']
        target = DATA / 'sparse/0' / source.name
        shutil.copyfile(source, target)
        if sha(target) != sha(source):
            raise ValueError('Sparse clone did not preserve bytes')
    result = {'status': 'READY', 'plan_sha256': sha(OUT / 'plan.json'), 'receipt_sha256': sha(receipt_path),
              'files': bound, 'binary_names': names, 'train_names': plan['train_names'], 'test_names': plan['test_names'],
              'input_path': str(DATA), 'sparse_copy_policy': 'Native generated points3D.ply stays in the new dataset; original raw sparse directory is never writable through this clone'}
    write(OUT / 'input_manifest.json', result)
    return {'status': 'READY', 'files': len(bound), 'train': 272, 'test': 39}


def cache_weights():
    checked_plan()
    spec = importlib.util.find_spec('lpips')
    if spec is None or not spec.origin:
        raise ValueError('Installed lpips weight asset not found')
    backbone = ROOT / '.cache/torch/hub/checkpoints/vgg16-397923af.pth'
    linear = Path(spec.origin).parent / 'weights/v0.1/vgg.pth'
    backbone_sha = sha(backbone)
    if backbone.stat().st_size != 553433881 or not backbone_sha.startswith('397923af'):
        raise ValueError('Authorized VGG16 CPU cache missing or invalid; downloads forbidden here')
    if not linear.is_file() or linear.stat().st_size != 7289:
        raise ValueError('LPIPS v0.1 VGG linear cache asset missing')
    target_dir = CACHE / 'hub/checkpoints'
    if CACHE.exists():
        raise FileExistsError('Preserve prior metric cache')
    target_dir.mkdir(parents=True)
    (target_dir / backbone.name).symlink_to(backbone)
    shutil.copyfile(linear, target_dir / 'vgg.pth')
    result = {'status': 'READY_NO_DOWNLOAD', 'torch_home': str(CACHE),
              'assets': [{'filename': backbone.name, 'source': str(backbone), 'bytes': backbone.stat().st_size,
                          'sha256': backbone_sha, 'official_url': 'https://download.pytorch.org/models/vgg16-397923af.pth'},
                         {'filename': 'vgg.pth', 'source': str(linear), 'bytes': linear.stat().st_size, 'sha256': sha(linear),
                          'official_url': 'https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth',
                          'provenance': 'Installed lpips v0.1 packaged linear weights; used unchanged by original official loader; no new URL payload comparison claimed'}]}
    write(OUT / 'cache_receipt.json', result)
    return result


def verify_bound():
    checked_plan()
    manifest = read(OUT / 'input_manifest.json')
    if manifest['plan_sha256'] != sha(OUT / 'plan.json'):
        raise ValueError('Input plan changed')
    for row in manifest['files']:
        source = RAW.parent / row['name']
        if source.stat().st_size != row['bytes'] or sha(source) != row['sha256']:
            raise ValueError('Bound original data changed: ' + row['name'])
        if row['name'].startswith('room/sparse/0/') and sha(DATA / 'sparse/0' / source.name) != row['sha256']:
            raise ValueError('Cloned sparse binary changed')
    return manifest


def verify_cache():
    receipt = read(OUT / 'cache_receipt.json')
    for row in receipt['assets']:
        if sha(CACHE / 'hub/checkpoints' / row['filename']) != row['sha256']:
            raise ValueError('Cached metric weight changed')
    return receipt


def native_child(stage):
    os.chdir(VENDOR)
    sys.path.insert(0, str(VENDOR))
    os.environ['TORCH_HOME'] = str(CACHE)
    import torch
    import urllib.request
    def blocked(*args, **kwargs):
        raise RuntimeError('GPU-stage network downloads prohibited; run CPU --cache first')
    torch.hub.download_url_to_file = blocked
    urllib.request.urlopen = blocked
    observer = OUT / stage / 'observer.jsonl'
    start = time.monotonic()
    def record(row):
        row['elapsed_seconds'] = time.monotonic() - start
        with observer.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    record({'kind': 'runtime', 'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0), 'argv': argv(stage),
            'fused_ssim_available': importlib.util.find_spec('fused_ssim') is not None})
    if stage in ('probe', 'full'):
        from scene.gaussian_model import GaussianModel
        original = GaussianModel.densify_and_prune
        def observe(self, *args, **kwargs):
            iteration = sys._getframe(1).f_locals.get('iteration')
            before = len(self.get_xyz)
            result = original(self, *args, **kwargs)
            record({'kind': 'densify', 'iteration': iteration, 'points_before': before, 'points_after': len(self.get_xyz)})
            return result
        GaussianModel.densify_and_prune = observe
    sys.argv = argv(stage)
    runpy.run_path(sys.argv[0], run_name='__main__')
    torch.cuda.synchronize()
    record({'kind': 'native_returned'})


def execute(stage, args):
    manifest = verify_bound()
    # All GPU phases require prepared cache, including a future metrics invocation.
    verify_cache()
    if stage == 'full':
        probe = read(OUT / 'probe/completed.json')
        if probe['status'] != 'COMPLETED' or not args.approve_full:
            raise ValueError('Full run requires completed probe and separate root approval')
        if not args.user_approved_over_30_min and (args.estimated_full_minutes is None or not 0 < args.estimated_full_minutes <= 30):
            raise ValueError('Supply explicitly reviewed full estimate <=30 min, or user approval for a longer run')
    if stage == 'render':
        read(OUT / 'full/completed.json')
    if stage == 'metrics':
        read(OUT / 'render/completed.json')
        if (OUT / 'full/model/results.json').exists() or (OUT / 'full/model/per_view.json').exists():
            raise FileExistsError('Preserve existing native metrics')
    destination = OUT / stage
    destination.mkdir(exist_ok=False)
    started = {'utc': datetime.now(timezone.utc).isoformat(), 'argv': argv(stage), 'sources': source_identity(),
               'input_manifest_sha256': sha(OUT / 'input_manifest.json'), 'cache_receipt_sha256': sha(OUT / 'cache_receipt.json'),
               'approval': {'approve_full': args.approve_full, 'estimated_full_minutes': args.estimated_full_minutes,
                            'user_approved_over_30_min': args.user_approved_over_30_min}}
    write(destination / 'started.json', started)
    begin = time.monotonic()
    with (destination / 'native.log').open('x') as log:
        result = subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--native-child', stage],
                                stdout=log, stderr=subprocess.STDOUT, cwd=VENDOR)
    elapsed = time.monotonic() - begin
    if result.returncode:
        write(destination / 'failure.json', {'exit_code': result.returncode, 'wall_seconds': elapsed})
        raise RuntimeError('Official native stage failed; retain native.log and partial outputs')
    completed = {'status': 'COMPLETED', 'stage': stage, 'wall_seconds': elapsed,
                 'native_log_sha256': sha(destination / 'native.log'), 'observer_sha256': sha(destination / 'observer.jsonl')}
    if stage in ('probe', 'full'):
        iteration = 1000 if stage == 'probe' else 30000
        ply = destination / ('model/point_cloud/iteration_%d/point_cloud.ply' % iteration)
        if not ply.is_file() or not ply.stat().st_size:
            raise ValueError('Native final iteration PLY missing despite exit code zero')
        events = [json.loads(line) for line in (destination / 'observer.jsonl').read_text().splitlines()]
        density = [e for e in events if e['kind'] == 'densify']
        completed.update({'iteration': iteration, 'final_ply_sha256': sha(ply), 'densification_events': density})
        if stage == 'probe':
            if [e['iteration'] for e in density] != [600, 700, 800, 900, 1000]:
                raise ValueError('Probe did not exercise the expected native densification steps')
            completed['naive_30x_wall_minutes'] = elapsed * 30 / 60
            completed['estimate_warning'] = 'Not an upper bound: later point growth and 15k densification can substantially change throughput; root must review before full approval.'
    elif stage == 'render':
        rendered = OUT / 'full/model/test/ours_30000'
        expected = [f'{i:05d}.png' for i in range(39)]
        for folder in ('renders', 'gt'):
            if sorted(p.name for p in (rendered / folder).iterdir()) != expected:
                raise ValueError('Native render must contain exactly 39 PNG files per folder')
        completed['render_mapping'] = [{'native_png': name, 'source_image': original}
                                       for name, original in zip(expected, manifest['test_names'])]
    else:
        model = OUT / 'full/model'
        aggregate, per_view = read(model / 'results.json'), read(model / 'per_view.json')
        if set(aggregate) != {'ours_30000'} or set(per_view) != {'ours_30000'}:
            raise ValueError('Native metric output method set differs')
        expected = {f'{i:05d}.png' for i in range(39)}
        for metric in ('PSNR', 'SSIM', 'LPIPS'):
            rows = per_view['ours_30000'][metric]
            if set(rows) != expected or not all(math.isfinite(x) for x in rows.values()) or not math.isfinite(aggregate['ours_30000'][metric]):
                raise ValueError('Official metrics swallowed an error or produced incomplete/nonfinite values')
        completed.update({'metrics': aggregate, 'lpips_backbone': 'VGG', 'native_input_range': 'RGB [0,1]',
                          'results_sha256': sha(model / 'results.json'), 'per_view_sha256': sha(model / 'per_view.json')})
    write(destination / 'completed.json', completed)
    return {k: v for k, v in completed.items() if k not in ('densification_events', 'render_mapping')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ('prepare', 'bind', 'cache', 'probe', 'full', 'render', 'metrics'):
        group.add_argument('--' + flag, action='store_true')
    group.add_argument('--native-child', choices=('probe', 'full', 'render', 'metrics'), help=argparse.SUPPRESS)
    parser.add_argument('--approve-full', action='store_true')
    parser.add_argument('--estimated-full-minutes', type=float)
    parser.add_argument('--user-approved-over-30-min', action='store_true')
    args = parser.parse_args()
    if args.native_child:
        native_child(args.native_child)
        return
    if args.prepare:
        result = prepare()
    elif args.bind:
        result = bind_input()
    elif args.cache:
        result = cache_weights()
    else:
        stage = next(name for name in ('probe', 'full', 'render', 'metrics') if getattr(args, name))
        result = execute(stage, args)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
