"""Fixed R0/camera Graphdeco versus native GeoQuery gsplat renderer diagnostic.

Extracts and executes the exact upstream Runner.rasterize_splats method without
importing the unrelated training/viewer/diffusion stack. No models are trained.
Backend image/depth differences are descriptive, not author-score acceptance.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/geoquery_gsplat'
OVERLAY = ROOT / 'envs/overlays/geoquery_gsplat153'
BUILD = ROOT / '.cache/torch_extensions/geoquery_gsplat153_torch26_cu124'
VENDOR = ROOT / 'vendor/geoquery'
SOURCE = VENDOR / 'examples_geoquery/gsplat/train_geoquery_gsplat.py'
SCENES = ('Waymo-405841', 'DL3DV-2', 'Re10k-1')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sources():
    paths = [Path(__file__), SOURCE, ROOT / 'p4/train.py', ROOT / 'p4/geometry.py', ROOT / 'p4/part3/views.py',
             OVERLAY / 'gsplat/rendering.py', OVERLAY / 'gsplat/cuda/_wrapper.py',
             OVERLAY / 'gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu',
             ROOT / 'vendor/gaussian-splatting/gaussian_renderer/__init__.py',
             ROOT / 'vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/auxiliary.h',
             ROOT / 'vendor/gaussian-splatting/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu']
    commit = subprocess.check_output(['git', '-C', str(VENDOR), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != '8439c4ffdf87783c9dbc29329c72df77ab13e01d':
        raise ValueError('Native GeoQuery source changed')
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def prepare():
    cases = []
    for scene in SCENES:
        manifest_path = ROOT / 'runs/part3' / scene / 'seed2026/C1/R1/rendering/rendered.json'
        manifest = read(manifest_path)
        if manifest['status'] != 'complete' or manifest['inputs']['reference_poses_used']:
            raise ValueError('Use only completed project R0 query inputs')
        checkpoint = Path(manifest['inputs']['parent'])
        if sha(checkpoint) != manifest['inputs']['parent_checkpoint_sha256']:
            raise ValueError('R0 checkpoint changed')
        cases.append({'scene': scene, 'manifest': str(manifest_path), 'manifest_sha256': sha(manifest_path),
                      'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
                      'iteration': manifest['inputs']['parent_iteration'], 'view': manifest['views'][0]})
    criteria = {'scope': 'Three fixed first R1 interpolated query cameras and their R0 checkpoints; inference renderer diagnostic only',
                'source_sha256': sources(), 'install_receipt_sha256': sha(OUT / 'install_receipt.json'),
                'selection': 'First saved C1/R1 query per scene, selected before any backend comparison',
                'projection_absolute_tolerance_pixels': 0.001,
                'projection_tolerance_basis': 'Subpixel float32 projection agreement; absolute 0.001 px, independent of image score',
                'acceptance': ['immutable identical checkpoint/camera', 'all outputs finite', 'alpha in [0,1] within 1e-6',
                               'native gsplat projected means agree with independent full-K projection within 0.001px for a fixed visible-point sample'],
                'rgb_depth_numeric_pass_threshold': None,
                'comparison_policy': 'Report RGB/alpha/depth differences, no equivalence or author-reproduction claim from closeness',
                'coordinates': 'w2c OpenCV axes, c2w inverse; quaternion wxyz; both consume identical boundary-centered K. Graphdeco raster uses integer pixel centers and projected K-.5; gsplat evaluates pixels at x+.5 and projects K unchanged.',
                'controls': {'gsplat': 'Native pinned GeoQuery method, packed=False, sparse_grad=False, classic, distributed=False, pinhole, app_opt=False, SH degree from checkpoint; renderer defaults eps2d=.3, near=.01, far=1e10',
                             'graphdeco': 'Existing project render_geometry, AA/exposure off, SH from checkpoint, black background; CUDA near cull z<=.2, covariance blur .3',
                             'near_clip_difference': 'Native defaults intentionally retained; record counts in .01<z<=.2, no tuning to make RGB agree',
                             'RGB': 'Original native trajectory export clamps gsplat RGB to [0,1]; project renderer also clamps. Record raw gsplat range and clamp count.',
                             'depth': 'Both expected camera-z in the same estimated world scale, not sensor/MVS truth; common positive-depth alpha>.5 mask fixed before comparison',
                             'no_crop_mask_exposure_adjustment': True},
                'timing_budget': 'After separate CPU JIT build, <=2 GPU min expected for three scenes; no downloads or compilation on allocated GPU',
                'end_to_end_geoquery_reproduced': False, 'author_gsplat_version_recovered': False,
                'cases': cases}
    save(OUT / 'renderer_criteria.json', criteria)
    return {'status': 'PREPARED_RENDERER_DIAGNOSTIC', 'cases': len(cases), 'cpu_build_required': True}


def difference(left, right, mask=None):
    import numpy as np
    d = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    if mask is not None:
        d = d[mask]
    if not d.size:
        return {'count': 0, 'mae': None, 'rmse': None, 'max_abs': None}
    return {'count': int(d.size), 'mae': float(np.mean(np.abs(d))), 'rmse': float(np.sqrt(np.mean(d*d))),
            'max_abs': float(np.max(np.abs(d)))}


def gpu():
    import numpy as np
    import torch
    from PIL import Image
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Allocated Slurm GPU required')
    criteria = read(OUT / 'renderer_criteria.json')
    if sources() != criteria['source_sha256'] or sha(OUT / 'install_receipt.json') != criteria['install_receipt_sha256']:
        raise ValueError('Frozen renderer sources or installation changed')
    build = read(OUT / 'cpu_build_receipt.json')
    if sha(build['module']) != build['module_sha256']:
        raise ValueError('CPU-compiled module changed')
    os.environ['TORCH_EXTENSIONS_DIR'] = str(BUILD)
    os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'
    sys.path.insert(0, str(OVERLAY))
    # Directly load the CPU-produced module, so native gsplat cannot JIT on GPU.
    import importlib.util
    spec = importlib.util.spec_from_file_location(Path(build['module']).name.split('.')[0], build['module'])
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    sys.modules['gsplat.csrc'] = extension
    import gsplat
    gsplat.csrc = extension
    from gsplat.cuda import _backend
    if _backend._C is not extension:
        raise RuntimeError('Native backend did not load the exact CPU-compiled module')
    from gsplat.rendering import rasterization
    from gsplat.strategy import DefaultStrategy
    tree = ast.parse(SOURCE.read_text())
    runner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Runner')
    method = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == 'rasterize_splats')
    namespace = {'Tensor': torch.Tensor, 'Optional': Optional, 'Tuple': Tuple, 'Dict': Dict,
                 'torch': torch, 'DefaultStrategy': DefaultStrategy, 'rasterization': rasterization}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), 'exec'), namespace)
    sys.path.insert(0, str(ROOT))
    from p4.train import load_backend, _restore_gaussian_parameters
    from p4.part3.views import render_geometry
    backend = load_backend()
    destination = OUT / 'renderer_gpu_v1'
    destination.mkdir(exist_ok=False)
    save(destination / 'started.json', {'criteria_sha256': sha(OUT / 'renderer_criteria.json'),
         'cpu_build_receipt_sha256': sha(OUT / 'cpu_build_receipt.json'), 'job_id': os.environ['SLURM_JOB_ID'],
         'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)})
    begin = time.monotonic()
    results = []
    for case in criteria['cases']:
        if sha(case['checkpoint']) != case['checkpoint_sha256'] or sha(case['manifest']) != case['manifest_sha256']:
            raise ValueError('Frozen checkpoint/camera manifest changed')
        payload = torch.load(case['checkpoint'], map_location='cpu', weights_only=False)
        gaussians = backend.GaussianModel(3)
        captured = _restore_gaussian_parameters(torch, payload['gaussians'])
        (gaussians.active_sh_degree, gaussians._xyz, gaussians._features_dc, gaussians._features_rest,
         gaussians._scaling, gaussians._rotation, gaussians._opacity) = captured[:7]
        view = case['view']
        graph_rgb, graph_depth, graph_alpha = render_geometry(backend, gaussians, view)
        cfg = SimpleNamespace(app_opt=False, antialiased=False, packed=False, sparse_grad=False,
                              strategy=DefaultStrategy(), camera_model='pinhole', sh_degree=gaussians.active_sh_degree)
        native = SimpleNamespace(cfg=cfg, world_size=1, splats={'means': gaussians._xyz, 'quats': gaussians._rotation,
                  'scales': gaussians._scaling, 'opacities': gaussians._opacity[:, 0],
                  'sh0': gaussians._features_dc, 'shN': gaussians._features_rest})
        w2c = np.asarray(view['w2c'], np.float64)
        c2w = torch.as_tensor(np.linalg.inv(w2c), dtype=torch.float32, device='cuda')[None]
        k = torch.as_tensor(view['K'], dtype=torch.float32, device='cuda')[None]
        with torch.no_grad():
            color, alpha, info = namespace['rasterize_splats'](native, c2w, k, view['width'], view['height'],
                               render_mode='RGB+ED', sh_degree=gaussians.active_sh_degree)
        raw = color[0].detach().cpu().numpy()
        gs_rgb, gs_depth, gs_alpha = np.clip(raw[..., :3], 0, 1), raw[..., 3], alpha[0, ..., 0].detach().cpu().numpy()
        xyz = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
        cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
        projected = cam @ np.asarray(view['K'], np.float64).T
        radii = info['radii'][0].detach().cpu().numpy()
        visible = (radii.max(-1) > 0) if radii.ndim == 2 else radii > 0
        eligible = np.flatnonzero(visible & (cam[:, 2] > .2))
        indices = eligible[np.linspace(0, len(eligible)-1, min(256, len(eligible))).round().astype(int)] if len(eligible) else np.array([], dtype=int)
        predicted = projected[indices, :2] / projected[indices, 2:3]
        native_pixels = info['means2d'][0, indices].detach().cpu().numpy()
        projection = difference(native_pixels, predicted)
        common = (graph_alpha > .5) & (gs_alpha > .5) & (graph_depth > 0) & (gs_depth > 0)
        gates = {'finite_outputs': all(np.isfinite(a).all() for a in [graph_rgb, graph_depth, graph_alpha, raw, gs_alpha]),
                 'alpha_range': bool(gs_alpha.min() >= -1e-6 and gs_alpha.max() <= 1+1e-6 and graph_alpha.min() >= -1e-6 and graph_alpha.max() <= 1+1e-6),
                 'independent_projection': bool(projection['count'] and projection['max_abs'] <= criteria['projection_absolute_tolerance_pixels'])}
        row = {'scene': case['scene'], 'checkpoint_sha256': case['checkpoint_sha256'], 'query_id': view['id'],
               'gaussians': len(xyz), 'SH_degree': gaussians.active_sh_degree, 'camera': {'w2c': view['w2c'], 'K': view['K'], 'width': view['width'], 'height': view['height']},
               'projection': projection, 'near_clip_disagreement_point_count': int(((cam[:, 2] > .01) & (cam[:, 2] <= .2)).sum()),
               'RGB_difference': difference(graph_rgb, gs_rgb), 'alpha_difference': difference(graph_alpha, gs_alpha),
               'expected_z_difference_common_alpha_above_half': difference(graph_depth, gs_depth, common),
               'common_depth_fraction': float(common.mean()), 'gsplat_raw_rgb_min': float(raw[..., :3].min()),
               'gsplat_raw_rgb_max': float(raw[..., :3].max()), 'gsplat_rgb_clamped_values': int(((raw[..., :3] < 0) | (raw[..., :3] > 1)).sum()),
               'gates': gates, 'numeric_backend_equivalence_claimed': False}
        rgb_delta = row['RGB_difference']['rmse']
        row['between_renderer_rgb_PSNR'] = float(-20 * math.log10(rgb_delta)) if rgb_delta > 0 else None
        for name, image in [('graphdeco', graph_rgb), ('gsplat', gs_rgb)]:
            Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(destination / (case['scene'] + '_' + name + '.png'))
        save(destination / (case['scene'] + '.json'), row)
        results.append(row)
        del payload, captured, gaussians, native, color, alpha, info
        torch.cuda.empty_cache()
    summary = {'status': 'PASS' if all(all(row['gates'].values()) for row in results) else 'FAIL',
               'wall_seconds': time.monotonic() - begin, 'cases': results,
               'interpretation': 'PASS only validates renderer interface/finite output/camera projection. Backend differences are descriptive; no native full GeoQuery reproduction claim.',
               'gpu_jit_compilation': False, 'models_modified': False, 'held_out_RGB_accessed': False}
    save(destination / 'summary.json', summary)
    return {'status': summary['status'], 'wall_seconds': summary['wall_seconds'], 'cases': len(results)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['prepare', 'gpu'], required=True)
    args = parser.parse_args()
    print(json.dumps(prepare() if args.mode == 'prepare' else gpu(), allow_nan=False))
