"""Paper-defined objectives and a detached, student-driven rollout.

These functions implement the math, not the missing author training recipe.
The deployment scheduler's v-prediction convention is an explicit independent
implementation choice, pending release of TRACE-GS's scheduler configuration.
"""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F


def stable(x):
    # Preserve float64 for independent gradient checks; accumulate bf16 in fp32.
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def mse(x, y):
    if x.shape != y.shape:
        raise ValueError('Teacher/student tensor shapes differ')
    return F.mse_loss(stable(x), stable(y))


def warm_loss(student_velocity, dense_velocity, target_velocity, align_weight=1.0):
    """Stage 1: BOTH roles train the shared adapter through their FM terms.

Only the teacher operand of direction alignment is detached. Detaching the
entire dense path here would silently omit one of the paper's three terms.
"""
    sparse = mse(student_velocity, target_velocity.detach())
    dense = mse(dense_velocity, target_velocity.detach())
    align = mse(student_velocity, dense_velocity.detach())
    return sparse + dense + align_weight * align, {'sparse': sparse, 'dense': dense, 'align': align}


def normalize_response(response, epsilon=1e-6):
    if epsilon <= 0:
        raise ValueError('Normalization epsilon must be positive')
    response = stable(response)
    # Appendix Eq.21 adds epsilon to the norm, not max(norm, epsilon).
    return response / (torch.linalg.vector_norm(response, dim=-1, keepdim=True) + epsilon)


def local_distillation(student, teacher, retrieval_weight=.15, epsilon=1e-6):
    velocity = mse(student[0], teacher[0].detach())
    response = mse(normalize_response(student[1], epsilon),
                   normalize_response(teacher[1].detach(), epsilon))
    return velocity + retrieval_weight * response, {'trajectory': velocity, 'retrieval': response}


def vp_noise_target(clean, noise, alpha):
    """Native GSFixer DDIM v-prediction target, not epsilon or x0 prediction."""
    if clean.shape != noise.shape:
        raise ValueError('Noise and clean latent shape mismatch')
    a = torch.as_tensor(alpha, device=clean.device, dtype=clean.dtype)
    if bool(((a < 0) | (a > 1)).any()):
        raise ValueError('alpha_cumprod must lie in [0, 1]')
    noisy = a.sqrt() * clean + (1-a).sqrt() * noise
    velocity = a.sqrt() * noise - (1-a).sqrt() * clean
    return noisy, velocity


def ddim_v_transition(state, velocity, alpha_t, alpha_next, *, clip_sample=False,
                      clip_sample_range=1.0, use_clipped_model_output=False):
    """Deterministic DDIM between the ACTUAL selected time-grid endpoints.

Calling stock DDIM.step(t) on a random subgrid can use the wrong previous t:
many versions subtract a fixed stride. We explicitly supply both alpha values.
No random draw or independent teacher trajectory is introduced here.
"""
    x, v = stable(state), stable(velocity)
    a = torch.as_tensor(alpha_t, dtype=x.dtype, device=x.device)
    b = torch.as_tensor(alpha_next, dtype=x.dtype, device=x.device)
    # Native zero-terminal-SNR scheduling has alpha=0 at t=999. Velocity
    # prediction is well-defined there; unlike epsilon inversion it divides
    # by neither sqrt(alpha) nor the signal-to-noise ratio.
    if not bool((a >= 0).all() and (a <= b).all() and (b <= 1).all()):
        raise ValueError('Invalid descending denoising endpoints')
    clean = a.sqrt() * x - (1-a).sqrt() * v
    noise = a.sqrt() * v + (1-a).sqrt() * x
    if clip_sample:
        clean = clean.clamp(-clip_sample_range, clip_sample_range)
    if use_clipped_model_output:
        if bool((a >= 1).any()):
            raise ValueError('Cannot recompute epsilon at zero-noise input')
        noise = (x - a.sqrt()*clean)/(1-a).sqrt()
    return (b.sqrt()*clean + (1-b).sqrt()*noise).to(state.dtype)


def sample_training_grid(deployment_times, count, generator):
    """Explicit assumption: retain first/last queries, sample the interior.

The paper specifies resampling but not its distribution; record this choice
in the protocol rather than presenting it as recovered author code.
"""
    times = torch.as_tensor(deployment_times, dtype=torch.long, device='cpu')
    if len(times) < count or count < 2 or not bool((times[:-1] > times[1:]).all()):
        raise ValueError('Need a strictly descending deployment grid')
    interior = torch.randperm(len(times)-2, generator=generator)[:count-2] + 1
    indices = torch.cat((torch.tensor([0]), interior, torch.tensor([len(times)-1]))).sort().values
    return times[indices].tolist()


def shared_caption_dropout(embedding, generator, probability=.1):
    """Return one shared mask/embedding for both roles; dropped tokens are zero."""
    if not 0 <= probability <= 1:
        raise ValueError('Invalid caption dropout')
    mask = torch.rand(embedding.shape[0], generator=generator, device='cpu') < probability
    keep = (~mask).to(embedding.device).reshape((-1,) + (1,)*(embedding.ndim-1))
    return embedding * keep, mask


def rollout_backward(student, teacher, initial_state, times, transition, *,
                     retrieval_weight=.15, epsilon=1e-6, streaming=True, loss_scale=1.0):
    """Accumulate all local losses without an optimizer step inside the rollout.

Streaming backward is a memory optimization for A40. Detached transitions make
its mathematical gradient the same as retaining all local graphs; we test this
against the retained-graph reference. Parameters stay fixed throughout all N
queries. Actual backend numerical agreement remains a separate GPU gate.
"""
    if not times:
        raise ValueError('Empty rollout')
    z = initial_state.detach()
    pending, records = [], []
    for i, timestep in enumerate(times):
        if z.requires_grad or z.grad_fn is not None:
            raise RuntimeError('Gradient leaked across a scheduler transition')
        # Teacher first, then student: checkpoint recomputation must retain the
        # student's adapter role through its backward, not a mutable teacher role.
        with torch.no_grad():
            target = teacher(z, timestep)
        prediction = student(z, timestep)
        loss, terms = local_distillation(prediction, target, retrieval_weight, epsilon)
        next_time = times[i+1] if i+1 < len(times) else -1
        with torch.no_grad():
            next_z = transition(z, prediction[0].detach(), timestep, next_time).detach()
        scaled = loss * (loss_scale / len(times))
        if streaming:
            scaled.backward()
        else:
            pending.append(scaled)
        records.append({'timestep': timestep, 'next_timestep': next_time,
                        'trajectory': float(terms['trajectory'].detach()),
                        'retrieval': float(terms['retrieval'].detach()),
                        'loss': float(loss.detach())})
        z = next_z
    if not streaming:
        torch.stack(pending).sum().backward()
    return z, records


def generated_supervision_weight(step, total=30000, first=7000):
    if not 0 <= step <= total:
        raise ValueError('Global GS step is outside protocol')
    return 0.0 if step < first else math.sin(math.pi*(step-first)/(total-first))
