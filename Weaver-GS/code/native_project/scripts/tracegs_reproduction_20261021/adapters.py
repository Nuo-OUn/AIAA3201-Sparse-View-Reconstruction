"""TRACE-GS rank-32 adapters, independent of the earlier TeachGS LoRA.

The old TeachGS experiment adapted only the last two blocks at rank 4. Reusing
that specification here would not reproduce TRACE-GS. This module targets both
attention modules of all 42 blocks, as specified in the TRACE-GS appendix.
"""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = tuple(f'{attention}.{projection}' for attention in ('attn1', 'attn_cross')
                for projection in ('to_q', 'to_k', 'to_v', 'to_out.0'))


class Factors(nn.Module):
    def __init__(self, input_dim, output_dim, rank, device, dtype):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, input_dim, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(output_dim, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return F.linear(F.linear(x.to(self.A.dtype), self.A), self.B)


class RoleLinear(nn.Module):
    def __init__(self, base, rank=32, alpha=32., factor_dtype=torch.float32):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('Expected an unfused native Linear projection')
        self.base = base.requires_grad_(False)
        self.rank, self.alpha, self.role = rank, alpha, 'warm'
        self.roles = nn.ModuleDict({'warm': Factors(base.in_features, base.out_features, rank,
                                                    base.weight.device, factor_dtype)})

    @property
    def weight(self): return self.base.weight

    @property
    def bias(self): return self.base.bias

    def forward(self, x):
        output = self.base(x)
        if self.role == 'base': return output
        # Do not skip zero B during training: B still needs its initial gradient.
        delta = self.roles[self.role](x) * (self.alpha/self.rank)
        return output + delta.to(output.dtype)


def install(model, *, blocks=42, hidden=3072, rank=32, alpha=32., seed=2026,
            factor_dtype=torch.float32):
    if len(model.transformer_blocks) != blocks:
        raise ValueError('Unexpected number of backbone transformer blocks')
    if any(isinstance(x, RoleLinear) for x in model.modules()):
        raise ValueError('Adapters already installed')
    # Validate every target BEFORE mutating the model.
    targets = []
    for i in range(blocks):
        for suffix in TARGETS:
            name = f'transformer_blocks.{i}.{suffix}'
            base = model.get_submodule(name)
            if not isinstance(base, nn.Linear) or (base.in_features, base.out_features) != (hidden, hidden):
                raise ValueError('Projection differs from paper: ' + name)
            targets.append((name, base))
    model.requires_grad_(False)
    # Fork both CPU and used CUDA generators, so adapter creation cannot change
    # the experiment's data/noise RNG streams.
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for name, base in targets:
            parent, child = name.rsplit('.', 1)
            parent = model.get_submodule(parent)
            wrapped = RoleLinear(base, rank, alpha, factor_dtype)
            if child.isdigit(): parent[int(child)] = wrapped
            else: setattr(parent, child, wrapped)
    count = sum(p.numel() for p in role_parameters(model, 'warm').values())
    expected = blocks * 16 * rank * hidden
    if count != expected: raise RuntimeError('Adapter parameter count mismatch')
    return {'targets': [n for n, _ in targets], 'target_count': len(targets),
            'parameters_per_adapter': count, 'rank': rank, 'alpha': alpha,
            'factor_dtype': str(factor_dtype), 'initialization_seed': seed}


def role_parameters(model, role):
    return {f'{name}.{part}': parameter for name, module in model.named_modules()
            if isinstance(module, RoleLinear) and role in module.roles
            for part, parameter in module.roles[role].named_parameters()}


def activate(model, role):
    for module in model.modules():
        if isinstance(module, RoleLinear):
            if role != 'base' and role not in module.roles:
                raise ValueError('Role is not initialized: ' + role)
            module.role = role


def clone_stage2(model):
    """New optimizer required after this call; teacher tensors never alias student."""
    for module in model.modules():
        if isinstance(module, RoleLinear):
            if 'student' in module.roles: raise ValueError('Stage 2 already initialized')
            source = module.roles['warm']
            module.roles['teacher'] = copy.deepcopy(source).requires_grad_(False)
            module.roles['student'] = copy.deepcopy(source).requires_grad_(True)
            source.requires_grad_(False)
    activate(model, 'student')


def export_role(model, role):
    return {name: tensor.detach().cpu().clone() for name, tensor in role_parameters(model, role).items()}


def load_role(model, role, state):
    target = role_parameters(model, role)
    if set(target) != set(state): raise ValueError('Adapter state key mismatch')
    with torch.no_grad():
        for name, parameter in target.items():
            if parameter.shape != state[name].shape: raise ValueError('Adapter shape mismatch')
            parameter.copy_(state[name].to(parameter))


class RetrievalCapture:
    """Capture the existing final-block response BEFORE to_out.0.

Using the native module's input preserves its existing Q/K normalization and
SDPA implementation, rather than recomputing a subtly different attention map.
The response is a value-weighted feature, not the attention probability matrix.
"""
    def __init__(self, model):
        self.value = None
        module = model.transformer_blocks[-1].attn_cross.to_out[0]
        self.handle = module.register_forward_pre_hook(self._capture)

    def _capture(self, module, args):
        self.value = args[0]
        return None  # Never return a live tensor from a diagnostic hook.

    def take(self):
        if self.value is None: raise RuntimeError('Final reference attention was not executed')
        value, self.value = self.value, None
        return value

    def close(self):
        self.handle.remove()
        self.value = None
