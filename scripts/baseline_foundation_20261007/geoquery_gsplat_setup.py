"""Bounded CPU gsplat renderer overlay; never upgrades the existing environment.

This does not install or validate the complete GeoQuery training environment.
CUDA compilation is a separate CPU-allocation action, not part of pip install.
"""
import argparse
import ast
import hashlib
import importlib.metadata as md
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/geoquery_gsplat'
OVERLAY = ROOT / 'envs/overlays/geoquery_gsplat153'
WHEELS = ROOT / '.cache/packages/geoquery_gsplat153'
BUILD = ROOT / '.cache/torch_extensions/geoquery_gsplat153_torch26_cu124'
SOURCE = ROOT / 'vendor/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def environment():
    import torch
    rows = []
    for dist in md.distributions(path=[str(Path(sys.prefix) / 'lib/python3.11/site-packages')]):
        files = {}
        for rel in dist.files or []:
            if str(rel).endswith(('.dist-info/METADATA', '.dist-info/RECORD')):
                files[str(rel)] = sha(dist.locate_file(rel))
        rows.append({'name': dist.metadata['Name'], 'version': dist.version, 'metadata_record_sha256': files})
    rows.sort(key=lambda row: row['name'].lower())
    return {'python': sys.version, 'executable': sys.executable, 'prefix': sys.prefix,
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'package_metadata_inventory': rows,
            'inventory_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            'torch_init_sha256': sha(torch.__file__), 'torch_extension_sha256': sha(torch._C.__file__)}


def pypi(name, version=None):
    url = 'https://pypi.org/pypi/' + name + ('/' + version if version else '') + '/json'
    with urllib.request.urlopen(url, timeout=30) as response:
        data = json.load(response)
    candidates = [r for r in data['urls'] if r['filename'].endswith(('py3-none-any.whl', 'py2.py3-none-any.whl')) and not r['yanked']]
    if len(candidates) != 1:
        raise ValueError('Require one portable Python wheel: ' + name)
    selected = candidates[0]
    return {'name': name, 'version': data['info']['version'], 'metadata_url': url,
            'requirements': data['info']['requires_dist'] or [], 'filename': selected['filename'],
            'url': selected['url'], 'bytes': selected['size'], 'sha256': selected['digests']['sha256']}


def plan():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    if OUT.exists():
        raise FileExistsError('Preserve prior overlay evidence')
    before = environment()
    if before['torch'] != '2.6.0+cu124' or before['torch_cuda'] != '12.4':
        raise ValueError('Only the reviewed existing Torch/CUDA environment is authorized')
    selected = {'gsplat': pypi('gsplat', '1.5.3')}
    installed = {canonicalize_name(r['name']): r['version'] for r in before['package_metadata_inventory']}
    pending = ['gsplat']
    while pending:
        row = selected[pending.pop(0)]
        for text in row['requirements']:
            req = Requirement(text)
            if req.marker and not req.marker.evaluate({'extra': ''}):
                continue
            name = canonicalize_name(req.name)
            if name in installed:
                if req.specifier and installed[name] not in req.specifier:
                    raise ValueError('Existing dependency would need upgrade; refuse: ' + str(req))
            elif name not in selected:
                selected[name] = pypi(name)
                if req.specifier and selected[name]['version'] not in req.specifier:
                    raise ValueError('Selected dependency does not satisfy bound: ' + str(req))
                pending.append(name)
    rows = sorted(selected.values(), key=lambda r: r['name'])
    total = sum(r['bytes'] for r in rows)
    if total > 10_000_000:
        raise ValueError('Bounded small-download allowance exceeded')
    native_tree = ast.parse(SOURCE.read_text())
    runner = next(n for n in native_tree.body if isinstance(n, ast.ClassDef) and n.name == 'Runner')
    render = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == 'rasterize_splats')
    call = next(n for n in ast.walk(render) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'rasterization')
    receipt = {'status': 'PLANNED_CPU_ONLY', 'version': '1.5.3', 'upstream_geoquery_pins_gsplat': False,
               'selection_reason': 'Official stable tagged release; rasterization signature covers all pinned GeoQuery keyword arguments and expected strategy/optimizer APIs. Compatibility candidate, not a recovered author version.',
               'official_release': 'https://github.com/nerfstudio-project/gsplat/releases/tag/v1.5.3',
               'source_sha256': {str(SOURCE.relative_to(ROOT)): sha(SOURCE), str(Path(__file__).relative_to(ROOT)): sha(__file__)},
               'native_renderer_keywords': [k.arg for k in call.keywords if k.arg],
               'packages': rows, 'download_bytes': total, 'target': str(OVERLAY), 'wheel_cache': str(WHEELS),
               'environment_before': before,
               'cuda_headers': str(Path(os.environ['CUDA_HOME']) / 'include/cuda_runtime.h'),
               'nvcc': subprocess.check_output([str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc'), '--version'], text=True),
               'compiler': subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
               'cpu_install_estimate': '1–3 min depending on network; universal Python wheels do not compile during installation',
               'separate_cpu_jit_estimate': '5–15 min provisional, 4 CPU / 16–24 GiB, explicit TORCH_CUDA_ARCH_LIST=8.6 for A40; no GPU needed',
               'full_trainer_missing_scope': 'Viewer/tyro/fused_ssim/dataset and model dependencies are not installed here; only gsplat renderer surface is covered',
               'claim_limit': 'Same checkpoint/camera renderer diagnostic, not native end-to-end GeoQuery reproduction or author benchmark'}
    save(OUT / 'plan.json', receipt)
    return {'status': receipt['status'], 'packages': [{'name': r['name'], 'version': r['version'], 'bytes': r['bytes']} for r in rows], 'total_bytes': total}


def install():
    plan = read(OUT / 'plan.json')
    if environment() != plan['environment_before']:
        raise ValueError('Original environment changed before installation')
    if OVERLAY.exists():
        raise FileExistsError('Never reuse or replace another overlay')
    WHEELS.mkdir(parents=True, exist_ok=True)
    wheel_paths = []
    for row in plan['packages']:
        path = WHEELS / row['filename']
        if not path.exists():
            with urllib.request.urlopen(row['url'], timeout=60) as response:
                payload = response.read(row['bytes'] + 1)
            if len(payload) != row['bytes'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError('Official wheel size/SHA mismatch')
            with path.open('xb') as f:
                f.write(payload)
        if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Cached wheel differs from pinned metadata')
        wheel_paths.append(str(path))
    command = [sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index', '--no-compile',
               '--target', str(OVERLAY), *wheel_paths]
    begin = time.monotonic()
    with (OUT / 'pip_install.log').open('x') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    after = environment()
    if after != plan['environment_before']:
        raise ValueError('Original environment metadata or Torch binaries changed')
    installed = {str(p.relative_to(OVERLAY)): sha(p) for p in OVERLAY.rglob('*') if p.is_file()}
    receipt = {'status': 'INSTALLED_OVERLAY_BASE_UNCHANGED', 'command': command, 'seconds': time.monotonic() - begin,
               'plan_sha256': sha(OUT / 'plan.json'), 'environment_after': after, 'overlay_file_sha256': installed,
               'base_comparison_scope': 'Package versions + METADATA/RECORD bytes + torch __init__ and extension binary; pip was constrained to independent target and no dependencies'}
    save(OUT / 'install_receipt.json', receipt)
    return {'status': receipt['status'], 'files': len(installed), 'base_inventory_sha256': after['inventory_sha256']}


def api():
    plan = read(OUT / 'plan.json')
    installed = read(OUT / 'install_receipt.json')
    if installed['plan_sha256'] != sha(OUT / 'plan.json'):
        raise ValueError('Prepared plan changed')
    sys.path.insert(0, str(OVERLAY))
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy, MCMCStrategy
    from gsplat.optimizers import SelectiveAdam
    from gsplat.distributed import cli
    try:
        from gsplat.compression import PngCompression
        compression_import = 'PASS'
    except ImportError as error:
        compression_import = str(error)
    parameters = inspect.signature(rasterization).parameters
    missing = sorted(set(plan['native_renderer_keywords']) - set(parameters))
    if missing:
        raise ValueError('Native renderer API not supported: ' + ','.join(missing))
    full_missing = [name for name in ('tyro', 'viser', 'nerfview', 'fused_ssim', 'torchmetrics', 'imageio', 'tensorly', 'tensorboard', 'omegaconf')
                    if importlib.util.find_spec(name) is None]
    result = {'status': 'API_PASS_GPU_RENDER_UNVERIFIED', 'signature': str(inspect.signature(rasterization)),
              'imports': ['rasterization', 'DefaultStrategy', 'MCMCStrategy', 'SelectiveAdam', 'cli'],
              'compression_import': compression_import,
              'full_trainer_missing_modules': full_missing, 'install_receipt_sha256': sha(OUT / 'install_receipt.json'),
              'jit_build_done': False, 'renderer_gpu_executed': False}
    save(OUT / 'api_preflight.json', result)
    return result


def compile_cuda():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use allocated CPU resources for compilation, not a login node')
    read(OUT / 'api_preflight.json')
    os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'
    os.environ['TORCH_EXTENSIONS_DIR'] = str(BUILD)
    os.environ['MAX_JOBS'] = str(min(2, int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))))
    os.environ['PATH'] = str(Path(sys.prefix) / 'bin') + os.pathsep + os.environ['PATH']
    sys.path.insert(0, str(OVERLAY))
    begin = time.monotonic()
    from gsplat.cuda import _backend
    if _backend._C is None:
        raise RuntimeError('gsplat CUDA extension did not build/load')
    save(OUT / 'cpu_build_receipt.json', {'status': 'BUILT_CPU_GPU_EXECUTION_UNVERIFIED', 'seconds': time.monotonic() - begin,
         'arch': '8.6', 'module': _backend._C.__file__, 'module_sha256': sha(_backend._C.__file__),
         'job_id': os.environ['SLURM_JOB_ID'], 'torch_extensions_dir': str(BUILD)})
    return {'status': 'BUILT_CPU_GPU_EXECUTION_UNVERIFIED'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['plan', 'install', 'api', 'compile'], required=True)
    args = parser.parse_args()
    print(json.dumps({'plan': plan, 'install': install, 'api': api, 'compile': compile_cuda}[args.mode](), allow_nan=False))
