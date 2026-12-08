"""Ordinary restoration (B) and true pixel-feedback TeachGS (C).

C's derivative is pixel credit -> frozen VAE input -> final DDIM step -> LoRA.
Three exact VJPs are recomputed sequentially to fit one A40; no scalar reward
is substituted. Earlier native DDIM steps are a fixed, explicitly truncated
prefix. Frozen model parameters still transmit gradients to their inputs.
"""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from .generator import ROOT, sha, write_json, save_torch
from .lora_train import (DEFAULT_SPEC, adapter_parameters, adapter_state, denoise_loss,
                         load_adapter, load_transformer, move, tensor_hash)


def last_ddim_step(model, tail, device='cuda'):
    """Native CFG and scheduler algebra, with autograd enabled when requested."""
    from diffusers import DDIMScheduler
    d = move(tail, device)
    scheduler = DDIMScheduler.from_config(d['scheduler_config'])
    scheduler.set_timesteps(int(d['num_inference_steps']), device=device)
    if not torch.equal(scheduler.timesteps, d['scheduler_timesteps']):
        raise ValueError('Native sampler schedule changed')
    t = d['timestep']
    if int(t[0]) != int(scheduler.timesteps[-1]): raise ValueError('Captured input is not the final DDIM step')
    pred = model(hidden_states=d['hidden_states'], encoder_hidden_states=d['encoder_hidden_states'],
                 timestep=t, cross_latents=d['cross_latents'], image_rotary_emb=d['image_rotary_emb'],
                 return_dict=False)[0].float()
    unconditional, conditional = pred.chunk(2)
    guided = unconditional + d['guidance_scale'] * (conditional - unconditional)
    # DDIM scale_model_input is identity. The captured first16 channels are x_t.
    noisy = d['hidden_states'][:1, :, :16]
    return scheduler.step(guided, int(t[0]), noisy, eta=0.0, return_dict=False)[0].to(
        d['encoder_hidden_states'].dtype)


def load_vae():
    from diffusers import AutoencoderKLCogVideoX
    vae = AutoencoderKLCogVideoX.from_pretrained(str(ROOT / 'weights/gsfixer_20261012/CogVideoX-5b-I2V'),
                                               subfolder='vae', torch_dtype=torch.bfloat16).eval()
    vae.requires_grad_(False)
    # Reentrant checkpointing does not account for tensors in temporal-cache
    # dictionaries. Wrap individual native resnets with non-reentrant checkpoint
    # so all causal cache dependencies remain connected, without spatial tiling.
    for module in vae.modules():
        if hasattr(module, 'gradient_checkpointing'): module.gradient_checkpointing = False
    for module in vae.decoder.modules():
        if module.__class__.__name__ == 'CogVideoXResnetBlock3D':
            original = module.forward
            def make_forward(fn):
                def forward(*args, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(fn, *args, use_reentrant=False, **kwargs)
                    return fn(*args, **kwargs)
                return forward
            module.forward = make_forward(original)
    return vae


def decode_rgb(vae, latent):
    """Return float RGB in TCHW layout, matching pixel_feedback.normalize_video."""
    z = (1 / vae.config.scaling_factor) * latent.permute(0, 2, 1, 3, 4)
    raw = vae.decode(z.to(dtype=vae.dtype), return_dict=False)[0]
    # Native VideoProcessor's differentiable denormalization, before PIL/uint8.
    return (raw.float() / 2 + .5).clamp(0, 1)[0].permute(1, 0, 2, 3).contiguous()


def align_pixel_gradient(gradient, video):
    """Align only the two explicitly permitted full-video layouts, never guess."""
    shapes = {(49, 3, 480, 720): 'TCHW', (49, 480, 720, 3): 'THWC'}
    try:
        source, target = shapes[tuple(gradient.shape)], shapes[tuple(video.shape)]
    except KeyError as exc:
        raise ValueError('Unsupported pixel-credit or decoded-video dimensions') from exc
    if source != target:
        gradient = gradient.permute(0, 2, 3, 1) if source == 'TCHW' else gradient.permute(0, 3, 1, 2)
    if not torch.isfinite(gradient).all(): raise ValueError('Nonfinite pixel gradient')
    return gradient, {'pixel_feedback_layout': source, 'decoded_video_layout': target,
                      'explicit_transpose_applied': source != target, 'gradient_shape': list(gradient.shape)}


def release(module):
    module.to('cpu'); gc.collect(); torch.cuda.empty_cache()


def pixel_feedback(episode, video, output, mode='feedback'):
    command = [sys.executable, '-B', '-m', 'scripts.teachgs_20261020.pixel_feedback',
               '--episode', str(episode), '--video', str(video), '--output', str(output), '--mode', mode]
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with (output / 'child.stdout.log').open('w') as stdout, (output / 'child.stderr.log').open('w') as stderr:
        completed = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr)
    if completed.returncode: raise RuntimeError(f'Pixel feedback failed: {output}, exit {completed.returncode}')
    grad = torch.load(output / 'pixel_gradient.pt', map_location='cpu', weights_only=False)
    if grad['video_sha256'] != sha(video): raise ValueError('Pixel credit refers to a different generated video')
    return grad, json.loads((output / 'receipt.json').read_text())


def credit_backward(model, vae, tail, episode, step_dir, coefficient=1.0, mode='feedback'):
    """Compute the chain as decoder VJP then DiT VJP at identical saved values."""
    step_dir = Path(step_dir); step_dir.mkdir(parents=True, exist_ok=True)
    model.to('cuda')
    with torch.no_grad(): latent = last_ddim_step(model, tail).detach().cpu()
    release(model)
    vae.to('cuda')
    with torch.no_grad(): video = decode_rgb(vae, latent.cuda()).cpu()
    release(vae)
    video_path = step_dir / 'current_video.pt'
    save_torch(video_path, {'rgb': video, 'rgb_layout': 'TCHW', 'tail_sha256': tensor_hash({'latent': latent}),
                            'adapter_sha256': tensor_hash(adapter_state(model))})
    grad, receipt = pixel_feedback(episode, video_path, step_dir / 'pixel_feedback', mode)
    pixel_grad, layout_receipt = align_pixel_gradient(grad['pixel_gradient'], video)
    if not torch.count_nonzero(pixel_grad): raise ValueError('TeachGS has zero pixel credit')

    # First VJP: full causal decoder. No detaching temporal convolution caches.
    vae.to('cuda')
    z = latent.cuda().detach().requires_grad_(True)
    decoded = decode_rgb(vae, z)
    error = (decoded.detach().cpu() - video).abs().max().item()
    if error != 0: raise RuntimeError(f'VAE recomputation differs from credited RGB: {error}')
    decoded.backward(pixel_grad.to(decoded) * float(coefficient))
    dz = z.grad.detach().cpu().clone()
    if not torch.isfinite(dz).all() or not torch.count_nonzero(dz):
        raise RuntimeError('Pixel credit did not pass through the VAE')
    del decoded, z
    release(vae)

    # Second VJP: recompute exactly the same last diffusion step, then provide
    # the decoder-derived gradient as its upstream gradient.
    model.to('cuda')
    znew = last_ddim_step(model, tail)
    if not torch.equal(znew.detach().cpu(), latent):
        raise RuntimeError('Diffusion recomputation differs from the credited latent')
    znew.backward(dz.to(znew))
    norms = {n: float(p.grad.detach().float().norm()) if p.grad is not None else 0.
             for n, p in adapter_parameters(model).items()}
    if not any(x > 0 for x in norms.values()) or not all(np.isfinite(list(norms.values()))):
        raise RuntimeError('Pixel credit did not reach LoRA')
    if any(p.grad is not None for n, p in model.named_parameters() if n not in adapter_parameters(model)):
        raise RuntimeError('A frozen base parameter received a gradient')
    summary = {'pixel_credit_rms': float(pixel_grad.square().mean().sqrt()),
               'latent_credit_rms': float(dz.float().square().mean().sqrt()),
               'lora_credit_gradient_norms': norms, 'vae_recompute_max_abs': error,
               'pixel_layout_contract': layout_receipt,
               'latent_recompute_exact': True, 'feedback_receipt': receipt,
               'differentiation': 'pixel feedback -> native full VAE -> final native DDIM -> LoRA',
               'prefix_differentiated': False, 'scalar_reward_used_as_gradient': False}
    write_json(step_dir / 'credit_receipt.json', summary)
    return summary


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def balanced_gradients(real, teach, ratio=.1, cap=1e8):
    """A positive stop-gradient scale; it preserves raw pixel-credit direction.

    Units of the one-step reconstruction objective can be much smaller than
    velocity MSE. This frozen rule prevents a valid credit from rounding away;
    it is not selected using validation and does not alter the raw math gate.
    """
    if set(real) != set(teach): raise ValueError('Gradient parameter sets differ')
    rnorm = sum(float(x.double().square().sum()) for x in real.values()) ** .5
    tnorm = sum(float(x.double().square().sum()) for x in teach.values()) ** .5
    if not np.isfinite(rnorm + tnorm) or rnorm <= 0 or tnorm <= 0:
        raise ValueError('Cannot balance nonfinite or zero gradients')
    raw_scale = ratio * rnorm / (tnorm + 1e-12)
    scale = min(cap, raw_scale)
    combined = {n: real[n] + scale * teach[n] for n in real}
    return combined, {'raw_restoration_gradient_norm': rnorm, 'raw_teach_gradient_norm': tnorm,
                      'teach_scale': scale, 'unclipped_scale': raw_scale,
                      'balanced_teach_gradient_norm': scale * tnorm,
                      'target_teach_to_restore_norm_ratio': ratio,
                      'scale_cap': cap, 'weak_signal_warning': tnorm < 1e-12 or raw_scale >= cap}


def restoration_only_update(model, optimizer, gradients):
    """One exact local Adam counterfactual, solely for proving C changed update."""
    params = {n: torch.nn.Parameter(p.detach().clone()) for n, p in adapter_parameters(model).items()}
    clone = torch.optim.AdamW(list(params.values()), lr=optimizer.param_groups[0]['lr'],
                             betas=(.9, .999), eps=1e-8, weight_decay=0.)
    clone.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for n, p in params.items(): p.grad = gradients[n].detach().clone()
    torch.nn.utils.clip_grad_norm_(list(params.values()), 1.)
    clone.step()
    return {n: p.detach().clone() for n, p in params.items()}


def update_reservation(elapsed, max_update_seconds, request):
    reserve = max(max_update_seconds * 1.3, float(request.get('estimated_update_seconds', 600.)))
    margin = float(request.get('checkpoint_exit_margin_seconds', 90.))
    hard = float(request.get('segment_hard_seconds', 1500.))
    return elapsed + reserve + margin <= hard, reserve, margin, hard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', required=True)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--recover-only', action='store_true')
    parser.add_argument('--tail-gate', action='store_true')
    args = parser.parse_args()
    request_path = Path(args.request); req = json.loads(request_path.read_text())
    branch = req['branch']
    if branch not in ('B', 'C'): raise ValueError('This engine only implements ordinary restoration B and pixel TeachGS C')
    out = Path(req['output_dir']); out.mkdir(parents=True, exist_ok=True)
    schedule = json.loads(Path(req['schedule_path']).read_text())
    if isinstance(schedule, dict): schedule = schedule['draws']
    if len(schedule) != req['updates'] or [r['step'] for r in schedule] != list(range(1, req['updates'] + 1)):
        raise ValueError('Frozen update schedule is incomplete')
    schedule_sha = sha(req['schedule_path']); request_sha = sha(request_path)
    checkpoint_path = out / 'checkpoint.pt'
    start = time.monotonic(); stop = {'requested': False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(requested=True))
    specification = req.get('lora_specification', DEFAULT_SPEC)
    model = load_transformer(specification=specification)
    initial_hash = tensor_hash(adapter_state(model))
    optimizer = torch.optim.AdamW(list(adapter_parameters(model).values()), lr=req.get('learning_rate', 1e-4),
                                  betas=(.9, .999), eps=1e-8, weight_decay=0.)
    step = 0; prior_seconds = 0.; max_update_seconds = 0.
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        for key, expected in [('branch', branch), ('request_sha256', request_sha), ('schedule_sha256', schedule_sha),
                              ('protocol_sha256', req['protocol_sha256']), ('initial_adapter_hash', initial_hash)]:
            if state[key] != expected: raise ValueError(f'Resume identity changed: {key}')
        load_adapter(model, state['adapter_state']); optimizer.load_state_dict(state['optimizer_state'])
        restore_rng(state['rng']); step = state['step']; prior_seconds = state['elapsed_seconds']
        max_update_seconds = float(state.get('max_update_seconds', 0.))
        if tensor_hash(adapter_state(model)) != state['adapter_sha256']: raise ValueError('Adapter restore mismatch')
        from scripts.gsfixer_reproduction_20261012.validate_clip_recovery_v3 import exact_digest
        if exact_digest(optimizer.state_dict()) != exact_digest(state['optimizer_state']):
            raise ValueError('Optimizer cold restoration differs from saved state')
        if exact_digest(rng_state()) != exact_digest(state['rng']):
            raise ValueError('RNG cold restoration differs from saved state')
        write_json(out / f'restored_{step:06d}.json', {'status': 'EXACT_STATE_RESTORED', 'step': step,
                   'adapter_sha256': state['adapter_sha256'], 'checkpoint_sha256': sha(checkpoint_path),
                   'optimizer_groups': len(optimizer.param_groups), 'optimizer_exact': True, 'rng_restored': True,
                   'schedule_sha256': schedule_sha, 'protocol_sha256': req['protocol_sha256']})
    if args.recover_only:
        if not checkpoint_path.exists(): raise ValueError('No full checkpoint to cold-restore')
        write_json(out / 'recovered.json', {'status': 'PASS', 'step': step,
                   'adapter_sha256': tensor_hash(adapter_state(model)), 'checkpoint_sha256': sha(checkpoint_path),
                   'adapter_exact': True, 'optimizer_exact': True, 'rng_exact': True,
                   'schedule_sha256': schedule_sha, 'protocol_sha256': req['protocol_sha256'],
                   'full_state': True, 'fresh_process': True})
        return
    vae = load_vae() if branch == 'C' else None
    allocation_start_step = step
    def save():
        state = {'branch': branch, 'step': step, 'data_cursor': step,
                 'protocol_sha256': req['protocol_sha256'], 'request_sha256': request_sha,
                 'schedule_sha256': schedule_sha, 'draw_schedule': schedule,
                 'lora_specification': specification, 'adapter_state': adapter_state(model),
                 'adapter_sha256': tensor_hash(adapter_state(model)), 'initial_adapter_hash': initial_hash,
                 'optimizer_state': optimizer.state_dict(), 'rng': rng_state(),
                 'elapsed_seconds': prior_seconds + time.monotonic() - start,
                 'max_update_seconds': max_update_seconds,
                 'base_frozen': True, 'complete_state': True}
        save_torch(checkpoint_path, state)
        receipt = {'status': 'COMPLETE' if step == req['updates'] else 'CHECKPOINTED', 'step': step,
                   'progress': {'completed_updates': step, 'total_updates': req['updates']},
                   'branch': branch, 'complete_state': True, 'protocol_sha256': req['protocol_sha256'],
                   'request_sha256': request_sha, 'schedule_sha256': schedule_sha,
                   'adapter_changed': state['adapter_sha256'] != initial_hash,
                   'elapsed_seconds': state['elapsed_seconds'],
                   'max_update_seconds': max_update_seconds,
                   'max_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
                   'artifacts': [{'path': str(checkpoint_path.resolve()), 'sha256': sha(checkpoint_path),
                                  'bytes': checkpoint_path.stat().st_size, 'role': 'full_state'}]}
        if step == req['updates']:
            adapter_path = out / 'adapter.pt'
            save_torch(adapter_path, {k: state[k] for k in ('branch', 'step', 'lora_specification', 'adapter_state',
                       'adapter_sha256', 'initial_adapter_hash', 'protocol_sha256', 'request_sha256', 'schedule_sha256')})
            receipt['artifacts'].append({'path': str(adapter_path.resolve()), 'sha256': sha(adapter_path),
                                         'bytes': adapter_path.stat().st_size, 'role': 'generator_adapter'})
        write_json(out / ('complete.json' if step == req['updates'] else 'continuation.json'), receipt)
    for row in schedule[step:]:
        # A completed update is indivisible. Do not start it merely because the
        # soft deadline has not arrived: reserve observed worst-step duration,
        # its safety margin, and an atomic checkpoint/exit margin first.
        elapsed = time.monotonic() - start
        fits, reserve, save_margin, hard_seconds = update_reservation(elapsed, max_update_seconds, req)
        if not fits:
            guard = {'status': 'CANNOT_START_ANOTHER_COMPLETE_UPDATE', 'step': step,
                     'elapsed_this_segment': elapsed, 'reserved_next_update_seconds': reserve,
                     'max_observed_update_seconds': max_update_seconds,
                     'save_exit_margin_seconds': save_margin, 'segment_hard_seconds': hard_seconds}
            write_json(out / 'runtime_guard.json', guard)
            save()
            # If not even the first update in a fresh allocation can fit, an
            # identical automatic continuation cannot repair the limitation.
            if step == allocation_start_step:
                raise RuntimeError('A complete update plus safe checkpoint cannot fit the allocated segment')
            raise SystemExit(75)
        begin = time.monotonic(); optimizer.zero_grad(set_to_none=True)
        credit = None
        teach_grads = None
        if branch == 'C':
            tail = torch.load(row['teach']['tail_path'], map_location='cpu', weights_only=False)
            if args.tail_gate and step == 0:
                with torch.no_grad(): z = last_ddim_step(model, tail)
                expected = tail['expected_final_latents']
                diff = (z.cpu().float() - expected.float()).abs()
                # Zero initialized LoRA must preserve native final-step output.
                if not torch.equal(z.cpu(), expected): raise RuntimeError('Zero-LoRA tail differs from native final latent')
                write_json(out / 'native_tail_gate.json', {'status': 'PASS', 'exact': True,
                           'max_abs': float(diff.max()), 'tail_sha256': sha(row['teach']['tail_path'])})
            credit = credit_backward(model, vae, tail, row['teach']['episode_path'],
                                     out / 'steps' / f'{row["step"]:06d}',
                                     req.get('teach_coefficient', 1.), 'gate' if args.tail_gate and step == 0 else 'feedback')
            teach_grads = {n: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                           for n, p in adapter_parameters(model).items()}
            optimizer.zero_grad(set_to_none=True)
        condition = torch.load(row['restore']['conditioning_path'], map_location='cpu', weights_only=False)
        target = torch.load(row['restore']['target_latents_path'], map_location='cpu', weights_only=False)['target_latents']
        model.to('cuda')
        loss = denoise_loss(model, condition, target, row['timestep'], row['noise_seed'])
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite restoration loss')
        (loss * req.get('restore_coefficient', 1.)).backward()
        counterfactual = None; balance = None
        if teach_grads is not None:
            restoration_grads = {n: p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                                 for n, p in adapter_parameters(model).items()}
            counterfactual = restoration_only_update(model, optimizer, restoration_grads)
            combined, balance = balanced_gradients(restoration_grads, teach_grads,
                          req.get('teach_gradient_ratio', .1), req.get('teach_gradient_scale_cap', 1e8))
            for n, p in adapter_parameters(model).items(): p.grad = combined[n]
        total_norm = float(torch.nn.utils.clip_grad_norm_(list(adapter_parameters(model).values()), 1.))
        if not np.isfinite(total_norm) or total_norm <= 0: raise RuntimeError('Invalid LoRA update gradient')
        optimizer.step(); step = row['step']
        if counterfactual is not None:
            maximum = max(float((p.detach() - counterfactual[n]).abs().max()) for n, p in adapter_parameters(model).items())
            changed = sum(int(torch.count_nonzero(p.detach() != counterfactual[n])) for n, p in adapter_parameters(model).items())
            balance.update(restoration_only_update_max_difference=maximum,
                           parameters_different_from_restoration_only=changed)
            if changed == 0: raise RuntimeError('TeachGS update indistinguishable from matched restoration-only Adam update')
        max_update_seconds = max(max_update_seconds, time.monotonic() - begin)
        with (out / 'loss.jsonl').open('a', encoding='utf8') as log:
            log.write(json.dumps({'step': step, 'branch': branch, 'restoration_loss': float(loss.detach()),
                     'gradient_norm_before_clip': total_norm, 'seconds': time.monotonic() - begin,
                     'timestep': row['timestep'], 'noise_seed': row['noise_seed'],
                     'adapter_sha256': tensor_hash(adapter_state(model)), 'credit': credit,
                     'gradient_balance': balance,
                     'max_gpu_memory_bytes': torch.cuda.max_memory_allocated()}, allow_nan=False) + '\n')
        save()
        if step < req['updates'] and (stop['requested'] or (args.stop_after and step - allocation_start_step >= args.stop_after)
                                     or time.monotonic() - start >= req.get('segment_soft_seconds', 1100)):
            raise SystemExit(75)
    if tensor_hash(adapter_state(model)) == initial_hash: raise RuntimeError('Generator parameters never changed')


if __name__ == '__main__': main()
