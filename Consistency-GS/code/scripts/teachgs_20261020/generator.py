"""Native GSFixer inference with optional small, separately stored LoRA deltas.

The generator's RGB output is NEW diffusion output. Native first-forward
conditioning is captured verbatim so the denoising trainer sees exactly the
same control video, caption and DINO/VGGT features as inference. No teacher or
validation RGB enters this file. The frozen upstream source is never edited.
"""
from __future__ import annotations
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'vendor/gsfixer_20261012/project_v1/Reconstruction'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    os.replace(tmp, p)


def save_torch(path, value):
    import torch
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    torch.save(value, tmp); os.replace(tmp, p)


def native_imports():
    # Both absolute search paths are needed: upstream otherwise assumes its cwd.
    for path in (SOURCE, SOURCE / 'gsfixer/vggt'):
        if str(path) not in sys.path: sys.path.insert(0, str(path))
    # Preserve the known-good import order for CameraInfo unpickling.
    import utils.loss_utils  # noqa
    import gaussian_renderer  # noqa
    import utils.camera_utils  # noqa


def native_opts(request):
    import torch
    native_imports()
    from args import config_args
    config = Path(request.get('native_config', ROOT / 'runs/gsfixer_reproduction_20261012/planning/formal_v2' /
                              (request['scene'] + '__GSFixer30k') / 'native_config.json'))
    old = sys.argv
    try:
        sys.argv = ['train.py'] + json.loads(config.read_text())['argv']
        opts = config_args()
    finally: sys.argv = old
    opts.seed = int(request['seed'])
    opts.save_dir = str(Path(request['output_dir']) / 'native_temporary')
    opts.weight_dtype = torch.bfloat16
    if opts.num_frames != 49 or opts.sample_size != [480, 720] or opts.diffusion_inference_steps != 50:
        raise ValueError('Frozen 49-frame/480x720/50-step inference settings changed')
    return opts


def load_rgb(path, key=None):
    import torch
    import numpy as np
    path = Path(path)
    if path.suffix == '.npz':
        with np.load(path) as d: value = d[key or 'rgb']
    else:
        value = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(value, dict):
            if key: value = value[key]
            elif 'rgb' in value: value = value['rgb']
            elif 'data' in value:
                value = [x[0] if isinstance(x, (list, tuple)) else x.get('image', x.get('rgb')) for x in value['data']]
            else: raise ValueError('No RGB key in candidate cache')
    if isinstance(value, (list, tuple)): value = torch.stack([torch.as_tensor(x) for x in value])
    value = torch.as_tensor(value).float()
    if tuple(value.shape) == (49, 3, 480, 720): value = value.permute(0, 2, 3, 1)
    if tuple(value.shape) != (49, 480, 720, 3): raise ValueError(f'Invalid clip shape: {value.shape}')
    if not torch.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError('Invalid candidate RGB values')
    return value.contiguous()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--request', required=True)
    a = p.parse_args(); request_path = Path(a.request)
    req = json.loads(request_path.read_text()); out = Path(req['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        done = json.loads((out / 'complete.json').read_text())
        if done['request_sha256'] != sha(request_path): raise ValueError('Completed request changed')
        for item in done['artifacts']:
            if sha(item['path']) != item['sha256']: raise ValueError('Completed artifact changed')
        return
    import torch
    native_imports()
    start = time.monotonic(); opts = native_opts(req)
    pack = torch.load(req['control_path'], map_location='cpu', weights_only=False)
    control = pack['control_rgb']
    if tuple(control.shape) != (49, 3, 480, 720): raise ValueError('Control dimensions changed')
    # Native parent renders are not clamped; changing that here would change
    # the conditioning protocol. Only the real anchor pixels are bounded RGB.
    if not torch.isfinite(control).all(): raise ValueError('Nonfinite control pixels')
    from gsfixer.cogvideo.inference import GSFixer
    fixer = GSFixer(opts)
    adapter_receipt = None
    if req.get('adapter_path'):
        from scripts.teachgs_20261020.lora_train import inject_lora, load_adapter
        saved = torch.load(req['adapter_path'], map_location='cpu', weights_only=False)
        specification = saved['lora_specification']
        inject_lora(fixer.pipeline.transformer, specification)
        load_adapter(fixer.pipeline.transformer, saved['adapter_state'])
        adapter_receipt = {'path': str(req['adapter_path']), 'sha256': sha(req['adapter_path']),
                           'completed_updates': saved['step'], 'branch': saved['branch']}
    captured = {}
    tail = {}
    forward_count = 0
    class ConditioningReady(Exception): pass

    def capture_first(_module, args, kwargs):
        nonlocal forward_count
        forward_count += 1
        x = kwargs['hidden_states']
        if x.shape[0] != 2 or x.shape[2] != 32:
            raise ValueError('Native CFG or latent layout changed')
        def cpu(v):
            if torch.is_tensor(v): return v.detach().cpu().clone()
            if isinstance(v, (list, tuple)): return type(v)(cpu(x) for x in v)
            return v
        # Saving the native final sampler input allows differentiation through
        # that exact last step without retaining the preceding 49-step graph.
        if forward_count == 50:
            tail.update({'hidden_states': cpu(x),
                         'encoder_hidden_states': cpu(kwargs['encoder_hidden_states']),
                         'cross_latents': cpu_dict(kwargs['cross_latents']),
                         'timestep': cpu(kwargs['timestep']),
                         'image_rotary_emb': cpu(kwargs.get('image_rotary_emb')),
                         'scheduler_config': dict(fixer.pipeline.scheduler.config),
                         'scheduler_timesteps': cpu(fixer.pipeline.scheduler.timesteps),
                         'guidance_scale': float(opts.diffusion_guidance_scale),
                         'num_inference_steps': int(opts.diffusion_inference_steps),
                         'control_sha256': sha(req['control_path']),
                         'parent_sha256': pack['parent_sha256'],
                         'scene': req['scene'], 'condition_id': req['condition_id'],
                         'seed': req['seed'], 'adapter': adapter_receipt,
                         'prefix': '49 frozen no-grad native DDIM steps; last-step truncated derivative'})
        if captured: return
        captured.update({
            'control_latents': cpu(x[1:, :, 16:]),
            'prompt_embeds': cpu(kwargs['encoder_hidden_states'][1:]),
            'cross_latents': {k: cpu(v[v.shape[0] // 2:]) for k, v in kwargs['cross_latents'].items()},
            'image_rotary_emb': cpu(kwargs.get('image_rotary_emb')),
            'latent_shape': list(x[1:, :, :16].shape),
            'scheduler_config': dict(fixer.pipeline.scheduler.config),
            'prediction_type': fixer.pipeline.scheduler.config.prediction_type,
            'control_sha256': sha(req['control_path']),
            'parent_sha256': pack['parent_sha256'],
            'scene': req['scene'], 'condition_id': req['condition_id'],
            'seed': req['seed'], 'adapter': adapter_receipt,
            'capture': 'Conditional half of the first unmodified native transformer call',
        })
        save_torch(out / 'conditioning.pt', captured)
        if req.get('prepare_only', False): raise ConditioningReady()

    def cpu_dict(d):
        return {k: v.detach().cpu().clone() for k, v in d.items()}

    original_step = fixer.pipeline.scheduler.step
    @functools.wraps(original_step)
    def record_scheduler_step(*args, **kwargs):
        value = original_step(*args, **kwargs)
        if tail:
            tail['expected_final_latents'] = value[0].detach().to(opts.weight_dtype).cpu().clone()
            save_torch(out / 'tail.pt', tail)
        return value
    fixer.pipeline.scheduler.step = record_scheduler_step

    hook = fixer.pipeline.transformer.register_forward_pre_hook(capture_first, with_kwargs=True)
    try:
        with torch.no_grad():
            rgb = fixer.repair(control.to(opts.device))
    except ConditioningReady:
        if not req.get('prepare_only', False): raise
        rgb = pack.get('target_rgb')
        if rgb is None: raise ValueError('Restoration conditioning requires true target_rgb in control pack')
        if tuple(rgb.shape) == (49, 3, 480, 720): rgb = rgb.permute(0, 2, 3, 1)
        fixer.pipeline.maybe_free_model_hooks()
    hook.remove()
    if not captured: raise RuntimeError('Native transformer conditioning was not captured')
    rgb = rgb.detach().cpu().float()
    if tuple(rgb.shape) != (49, 480, 720, 3) or not torch.isfinite(rgb).all():
        raise ValueError('Invalid fresh generated RGB')
    cameras = pack.get('camera_infos')
    cache = {'rgb': rgb, 'camera_infos': cameras,
             'data': [{'image': rgb[i], 'cam_info': cameras[i]} for i in range(49)] if cameras is not None else None,
             'scene': req['scene'], 'condition_id': req['condition_id'], 'seed': req['seed'],
             'parent_sha256': pack['parent_sha256'], 'control_path': req['control_path'],
             'control_sha256': sha(req['control_path']), 'adapter': adapter_receipt}
    save_torch(out / 'cache.pt', cache)
    artifacts = [out / 'cache.pt', out / 'conditioning.pt']
    if (out / 'tail.pt').exists(): artifacts.append(out / 'tail.pt')
    if req.get('encode_for_training', True):
        # Offload unused feature networks before the target VAE encoding. The
        # VAE uses its deterministic posterior mode, exactly like native control.
        for name in ('captioner', 'image_encoder', 'vggt'):
            getattr(fixer, name).to('cpu')
        torch.cuda.empty_cache()
        candidates = [('new', rgb, str(out / 'cache.pt'))]
        if req.get('existing_candidate_path'):
            candidates.append(('existing', load_rgb(req['existing_candidate_path'], req.get('existing_rgb_key')),
                               req['existing_candidate_path']))
        for label, video, source in candidates:
            video = (video.permute(3, 0, 1, 2).unsqueeze(0) * 2 - 1).to(opts.device, dtype=opts.weight_dtype)
            with torch.no_grad():
                encoded = fixer.pipeline.vae.encode(video)[0].mode() * fixer.pipeline.vae.config.scaling_factor
                encoded = encoded.permute(0, 2, 1, 3, 4).contiguous().cpu()
            if tuple(encoded.shape) != tuple(captured['latent_shape']): raise ValueError('Target latent layout mismatch')
            latent_file = out / (label + '_target_latents.pt')
            save_torch(latent_file, {'target_latents': encoded, 'rgb_source': source,
                                   'rgb_source_sha256': sha(source),
                                   'conditioning_path': str(out / 'conditioning.pt'),
                                   'conditioning_sha256': sha(out / 'conditioning.pt'),
                                   'parent_sha256': pack['parent_sha256'],
                                   'encoding': 'frozen VAE posterior mode times native scaling factor'})
            artifacts.append(latent_file)
            del video, encoded
    torch.cuda.synchronize()
    receipt = {'status': 'COMPLETE', 'request_sha256': sha(request_path),
               'scene': req['scene'], 'condition_id': req['condition_id'], 'seed': req['seed'],
               'parent_sha256': pack['parent_sha256'], 'adapter': adapter_receipt,
               'elapsed_seconds': time.monotonic() - start,
               'max_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
               'frames': 49, 'height': 480, 'width': 720, 'diffusion_steps': 50,
               'control_min': float(control.min()), 'control_max': float(control.max()),
               'artifacts': [{'path': str(x.resolve()), 'sha256': sha(x), 'bytes': x.stat().st_size} for x in artifacts],
               'fresh_generation': not req.get('prepare_only', False),
               'preparation_only': req.get('prepare_only', False),
               'teacher_rgb_access': False, 'validation_rgb_access': False,
               'test_access': False}
    write_json(out / 'complete.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__': main()
