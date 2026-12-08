"""Shared, dependency-free LoRA and velocity-denoising primitives for TeachGS.

This module does not turn scalar rewards into TeachGS. The actual TeachGS
pixel-gradient chain is implemented separately in train_teachgs.py.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_SPEC = {'rank': 4, 'alpha': 4.0, 'last_blocks': 2,
                'targets': ['attn1.to_q', 'attn1.to_k', 'attn1.to_v', 'attn1.to_out.0'],
                'initialization_seed': 2026}


class LoRALinear(nn.Module):
    """Keep the original linear operation, add a trainable fp32 low-rank delta."""
    def __init__(self, base, rank=4, alpha=4.0):
        super().__init__()
        if not isinstance(base, nn.Linear): raise TypeError('LoRA target must be native Linear')
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = int(rank), float(alpha)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self): return self.base.weight

    @property
    def bias(self): return self.base.bias

    def forward(self, x):
        output = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
        return output + (delta * (self.alpha / self.rank)).to(output.dtype)


def inject_lora(model, specification=None):
    specification = dict(DEFAULT_SPEC if specification is None else specification)
    model.requires_grad_(False)
    if any(isinstance(m, LoRALinear) for m in model.modules()): raise RuntimeError('LoRA already injected')
    old = torch.get_rng_state()
    torch.manual_seed(specification['initialization_seed'])
    selected = []
    try:
        first = len(model.transformer_blocks) - specification['last_blocks']
        if first < 0: raise ValueError('Invalid adapted block count')
        for index in range(first, len(model.transformer_blocks)):
            for suffix in specification['targets']:
                name = f'transformer_blocks.{index}.{suffix}'
                parent_name, child = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
                base = parent[int(child)] if child.isdigit() else getattr(parent, child)
                wrapped = LoRALinear(base, specification['rank'], specification['alpha'])
                if child.isdigit(): parent[int(child)] = wrapped
                else: setattr(parent, child, wrapped)
                selected.append(name)
    finally: torch.set_rng_state(old)
    model._teachgs_lora_spec = specification
    return {'specification': specification, 'modules': selected,
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def adapter_parameters(model):
    return {n: p for n, p in model.named_parameters() if n.endswith(('.lora_A', '.lora_B'))}


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n, p in adapter_parameters(model).items()}


def load_adapter(model, state):
    params = adapter_parameters(model)
    if set(params) != set(state): raise ValueError('Adapter parameter identities changed')
    with torch.no_grad():
        for name, p in params.items():
            if p.shape != state[name].shape: raise ValueError('Adapter shape changed')
            p.copy_(state[name].to(p))


def tensor_hash(value):
    h = hashlib.sha256()
    for name, x in sorted(value.items()):
        x = x.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(x.dtype).encode()); h.update(str(tuple(x.shape)).encode())
        h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def move(value, device='cuda'):
    if torch.is_tensor(value): return value.to(device)
    if isinstance(value, dict): return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, tuple): return tuple(move(v, device) for v in value)
    if isinstance(value, list): return [move(v, device) for v in value]
    return value


def load_transformer(device='cuda', specification=None):
    from .generator import native_imports, ROOT
    native_imports()
    from gsfixer.cogvideo.crosstransformer3d import CogVideoXCrossTransformer3DModel
    model = CogVideoXCrossTransformer3DModel.from_pretrained_2d(
        str(ROOT / 'weights/gsfixer_20261012/GSFixer')).to(dtype=torch.bfloat16, device=device).eval()
    model.requires_grad_(False)
    if specification is not False: inject_lora(model, specification)
    # Native global checkpointing retains no benefit for a frozen prefix; all
    # gradients naturally begin at the first selected LoRA block.
    model.gradient_checkpointing = False
    return model


def scheduler_from_condition(condition):
    from diffusers import DDIMScheduler
    scheduler = DDIMScheduler.from_config(condition['scheduler_config'])
    if scheduler.config.prediction_type != 'v_prediction':
        raise ValueError('The frozen GSFixer checkpoint predicts velocity, not noise')
    return scheduler


def denoise_loss(model, condition, target_latents, timestep, noise_seed, device='cuda'):
    """One standard conditional video-restoration velocity loss; no RGB feedback."""
    condition = move(condition, device)
    target = target_latents.to(device=device, dtype=torch.bfloat16)
    scheduler = scheduler_from_condition(condition)
    # CPU-created noise is stable across B/C/D device placement and resumes.
    generator = torch.Generator(device='cpu').manual_seed(int(noise_seed))
    noise = torch.randn(target.shape, generator=generator, dtype=torch.float32).to(target)
    t = torch.tensor([int(timestep)], device=device, dtype=torch.long)
    noisy = scheduler.add_noise(target, noise, t)
    prediction = model(hidden_states=torch.cat([noisy, condition['control_latents']], dim=2),
                       encoder_hidden_states=condition['prompt_embeds'], timestep=t,
                       cross_latents=condition['cross_latents'],
                       image_rotary_emb=condition['image_rotary_emb'], return_dict=False)[0]
    velocity = scheduler.get_velocity(target, noise, t)
    return F.mse_loss(prediction.float(), velocity.float())
