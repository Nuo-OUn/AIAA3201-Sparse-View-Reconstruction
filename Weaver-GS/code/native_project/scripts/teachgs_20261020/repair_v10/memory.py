"""Exact activation placement for the full native causal VAE, without tiling.

Non-reentrant checkpoint stores nested kwargs dictionaries as Python objects.
Flattening makes their cache tensors saved tensor inputs, so save_on_cpu can
offload them too. Neither causal caches nor their gradients are detached.
"""
from __future__ import annotations
import copy, gc, json, resource, time
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils._pytree import tree_flatten, tree_unflatten
from scripts.teachgs_20261020 import train_teachgs as native
from scripts.teachgs_20261020.common import ROOT, RUN, digest, read, write

NATIVE_DECODE = native.decode_rgb
NATIVE_LOAD = native.load_vae


def flat_checkpoint(function, *args, **kwargs):
    """Expose every nested tensor to checkpoint's saved-input machinery."""
    leaves, structure = tree_flatten((args, kwargs))
    def invoke(*flat):
        positional, named = tree_unflatten(flat, structure)
        return function(*positional, **named)
    return checkpoint(invoke, *leaves, use_reentrant=False)


def load_vae():
    from diffusers import AutoencoderKLCogVideoX
    vae = AutoencoderKLCogVideoX.from_pretrained(
        str(ROOT/'weights/gsfixer_20261012/CogVideoX-5b-I2V'), subfolder='vae',
        torch_dtype=torch.bfloat16).eval().requires_grad_(False)
    for module in vae.modules():
        if hasattr(module, 'gradient_checkpointing'):module.gradient_checkpointing=False
    for module in vae.decoder.modules():
        if module.__class__.__name__=='CogVideoXResnetBlock3D':
            def wrapped(function):
                def forward(*args, **kwargs):
                    return flat_checkpoint(function,*args,**kwargs) if torch.is_grad_enabled() else function(*args,**kwargs)
                return forward
            module.forward=wrapped(module.forward)
    return vae


def decode_rgb(vae, latent):
    # Bitwise CPU copies preserve saved tensors, unlike reduced precision or
    # spatial/temporal tiling. Native decode and its causal state are unchanged.
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        return NATIVE_DECODE(vae,latent)


def validate_native_mapping():
    """Real pretrained VAE, all 13 latent frames; small spatial extent only.

This checks the memory adapter, not full-resolution memory or task quality.
The actual 49x480x720 C pilot remains the next required gate.
"""
    path=RUN/'repair_v10/native_vae_mapping.json'
    identity={'source_sha256':digest(__file__),'contract':'exact native RGB and latent VJP; temporal cache intact'}
    if path.exists():
        prior=read(path)
        if prior.get('status')!='PASS' or prior.get('identity')!=identity:raise RuntimeError('Invalid VAE mapping receipt')
        return prior
    start=time.monotonic()
    cpu_generator=torch.Generator().manual_seed(20261020)
    latent=torch.randn((1,13,16,8,12),generator=cpu_generator).to(torch.bfloat16)
    expected_gradient=None;expected_video=None;rows=[]
    for label,loader,decoder in [('native',NATIVE_LOAD,NATIVE_DECODE),('cpu_saved_flattened',load_vae,decode_rgb)]:
        vae=loader().cuda();z=latent.cuda().detach().requires_grad_(True)
        output=decoder(vae,z)
        upstream=torch.linspace(-.5,.5,output.numel(),device=output.device,dtype=output.dtype).reshape_as(output)
        output.backward(upstream)
        video=output.detach().cpu();gradient=z.grad.detach().cpu()
        if not torch.isfinite(gradient).all() or not torch.count_nonzero(gradient):raise RuntimeError('VAE gradient is invalid')
        if label=='native':expected_video=video;expected_gradient=gradient
        else:
            if not torch.equal(video,expected_video):raise RuntimeError('Memory adapter changed VAE forward')
            if not torch.equal(gradient,expected_gradient):raise RuntimeError('Memory adapter changed VAE VJP')
        rows.append({'path':label,'gradient_norm':float(gradient.float().norm()),'output_shape':list(output.shape)})
        del output,z,vae,upstream
        gc.collect();torch.cuda.empty_cache()
    record={'status':'PASS','identity':identity,'forward_exact':True,'latent_vjp_exact':True,
            'checks':rows,'seconds':time.monotonic()-start,'full_resolution_memory_verified':False,
            'cpu_maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    write(path,record,exclusive=True)
    return record
