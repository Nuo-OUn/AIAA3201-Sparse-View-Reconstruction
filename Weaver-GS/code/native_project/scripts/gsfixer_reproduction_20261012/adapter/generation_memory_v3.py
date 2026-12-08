"""Limit autograd to Gaussian optimization, not frozen image generation.

The pinned GSFixer reconstruction implementation extracts DINO/VGGT features
outside no_grad, then runs diffusion under no_grad and converts its output
through PIL/NumPy. No later Gaussian loss can backpropagate through that graph.
Keep all forward settings and weights; remove only unused backward recording.
The native source is untouched. This explicit adapter is part of provenance.
"""
import functools
from pathlib import Path


def install(native):
    import torch

    cls = native.GSFixer
    if getattr(cls, '_p4_inference_no_grad', False):
        raise RuntimeError('Inference memory guard already installed')
    original = cls.repair

    @functools.wraps(original)
    def repair_without_backward_graph(self, *args, **kwargs):
        with torch.no_grad():
            return original(self, *args, **kwargs)

    cls.repair = repair_without_backward_graph
    cls._p4_inference_no_grad = True
    from .project_input import digest
    return {'memory_adapter_sha256': digest(__file__),
            'scope': 'GSFixer.repair only; Gaussian training remains grad-enabled',
            'change': 'disable unused autograd recording for frozen feature inference',
            'weights_precision_resolution_steps_changed': False}


def configure(native, args):
    """Memory-only adapter for the separately declared official room run."""
    if not args.repair:
        raise ValueError('Memory guard is needed only on an inference path')
    return install(native)


def project_configure(native, args):
    from .project_input import configure as data_configure
    return {**data_configure(native, args), **install(native)}


def install_feature_probe(model, extract, label, emit):
    """One real original/guarded feature comparison, restricted to the pilot.

    Both forwards see the same input, module mode and RNG. Record
    memory allocations without saved-tensor hooks. The v2 hook returned its
    live input tensor and retained the control graph; that diagnostic is kept
    as failure evidence. Here the uninstrumented control is freed before the
    guarded forward and VAE inference.
    This is real model execution, not a mock-quality gate.
    """
    import gc
    import torch
    from ..runtime.state import rng_state, restore_rng
    from ..validate_clip_recovery import exact_digest

    original = model.forward

    def probe(*args, **kwargs):
        model.forward = original  # exactly one probe per loaded model
        state = rng_state()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        with torch.enable_grad():
            control = original(*args, **kwargs)
        selected = extract(control)
        control_allocated = torch.cuda.memory_allocated()
        expected = selected.detach().cpu().clone()
        control_requires_grad = selected.requires_grad
        control_after_rng = exact_digest(rng_state())
        del selected, control
        gc.collect()
        torch.cuda.empty_cache()
        control_freed_allocated = torch.cuda.memory_allocated()
        restore_rng(state)
        with torch.no_grad():
            result = original(*args, **kwargs)
        actual = extract(result)
        fixed_after_rng = exact_digest(rng_state())
        actual_cpu = actual.detach().cpu()
        same = torch.equal(expected, actual_cpu)
        report = {
            'model': label, 'exact_consumed_feature_values': same,
            'shape': list(expected.shape), 'dtype': str(expected.dtype),
            'max_abs': float((expected.double() - actual_cpu.double()).abs().max().item()),
            'control_requires_grad': control_requires_grad,
            'guarded_requires_grad': actual.requires_grad,
            'same_rng_after_forward': control_after_rng == fixed_after_rng,
            'control_saved_tensor_tracking': 'disabled; v2 diagnostic hooks formed reference cycles',
            'control_freed_allocated_delta_bytes': control_freed_allocated - before,
            'control_allocated_delta_bytes': control_allocated - before,
            'guarded_allocated_delta_bytes': torch.cuda.memory_allocated() - before,
            'claim': 'same real native feature call; no generated-image quality claim',
        }
        emit(report)
        if not same or actual.requires_grad or control_after_rng != fixed_after_rng:
            raise RuntimeError('Frozen feature inference equivalence needs review: ' + label)
        return result

    model.forward = probe
