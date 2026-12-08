"""Synchronize clean RGB estimates, never unrelated temporal latent tokens.

This module contains no model loader and updates no weights. The caller supplies
the frozen VAE's decode/encode functions. It is a research adapter, not a claim
that an image-diffusion paper transfers unchanged to a temporal video VAE.
"""
from __future__ import annotations
import math


def check_scheduler(scheduler):
    """Restrict the first experiment to the actual native deterministic DDIM."""
    from diffusers import DDIMScheduler
    if type(scheduler) is not DDIMScheduler:
        raise ValueError("Only the frozen DDIMScheduler path is supported")
    config = scheduler.config
    if config.prediction_type != "v_prediction":
        raise ValueError("Expected the actual GSFixer v-prediction checkpoint")
    if config.clip_sample or config.thresholding:
        raise ValueError("Clipping changes the clean-estimate algebra")
    if scheduler.num_inference_steps != 50:
        raise ValueError("Keep the native 50 denoising steps")


def clean_estimate(scheduler, sample, model_output, timestep):
    """v-prediction -> predicted clean latent, following native DDIM exactly."""
    import torch
    check_scheduler(scheduler)
    # In the frozen pipeline model_output is FP32, while sample may be BF16.
    # Do not force sample to FP32: native pointwise rounding must be preserved.
    alpha = scheduler.alphas_cumprod[int(timestep)].to(sample.device)
    beta = 1 - alpha
    result = alpha.sqrt() * sample - beta.sqrt() * model_output
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite clean estimate")
    return result


def step_with_clean_correction(scheduler, sample, model_output, timestep, corrected_clean=None):
    """Update DDIM consistently after replacing its clean prediction.

    For eta=0, x_prev=sqrt(a_prev)*x0 + sqrt(1-a_prev)*epsilon.
    With the current x_t fixed, correcting x0 by d changes epsilon by
    -sqrt(a_t/(1-a_t))*d. Therefore the exact change to the original scheduler
    result is [sqrt(a_prev)-sqrt((1-a_prev)*a_t/(1-a_t))]*d.

    Computing a correction to the *native result* also gives an exact zero
    branch, without introducing a numerically different second implementation
    of the unmodified sampler.
    """
    import torch
    check_scheduler(scheduler)
    baseline = scheduler.step(model_output, timestep, sample, eta=0, return_dict=True)
    if corrected_clean is None:
        return baseline.prev_sample
    if corrected_clean.shape != baseline.pred_original_sample.shape:
        raise ValueError("Clean latent shape mismatch")
    delta = corrected_clean - baseline.pred_original_sample
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite synchronization correction")
    if not torch.count_nonzero(delta):
        return baseline.prev_sample
    t = int(timestep)
    previous_t = t - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    alpha = scheduler.alphas_cumprod[t].to(sample.device)
    previous_alpha = (scheduler.alphas_cumprod[previous_t] if previous_t >= 0
                      else scheduler.final_alpha_cumprod).to(sample.device)
    if float(1-alpha) <= 0:
        raise ValueError("Undefined fixed-x_t correction at zero noise")
    coefficient = previous_alpha.sqrt() - ((1-previous_alpha)*alpha/(1-alpha)).sqrt()
    return baseline.prev_sample + coefficient * delta


def validate_matches(matches, frame_count):
    """A match must be one-to-one, non-anchor, and independently camera-verified."""
    left, right = set(), set()
    for match in matches:
        a, b = match["left_frame"], match["right_frame"]
        if not (0 < a < frame_count-1 and 0 < b < frame_count-1):
            raise ValueError("Real reference anchors cannot enter generated-view synchronization")
        if a in left or b in right:
            raise ValueError("Repeated frame match would silently change its weight")
        if not match.get("camera_id") or not match.get("camera_exactly_equal", False):
            raise ValueError("Require actual K/w2c/size equality, not an assumed correspondence")
        left.add(a)
        right.add(b)
    return left, right


def mix_rgb_pair(videos, matches, strength):
    """Mix only the same-camera RGB frames; all other input pixels stay exact."""
    import torch
    if len(videos) != 2 or videos[0].shape != videos[1].shape or videos[0].ndim != 4:
        raise ValueError("Expected two videos in [frames,channels,height,width] order")
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Synchronization strength must be in [0,1]")
    left, right = validate_matches(matches, videos[0].shape[0])
    if strength == 0 or not matches:
        return videos, {"changed_frames": [[], []], "strength": strength}
    result = [x.clone() for x in videos]
    for match in matches:
        a, b = match["left_frame"], match["right_frame"]
        target = (videos[0][a].float() + videos[1][b].float()) / 2
        result[0][a] = videos[0][a].float() + strength*(target-videos[0][a].float())
        result[1][b] = videos[1][b].float() + strength*(target-videos[1][b].float())
    for original, corrected, allowed in zip(videos, result, (left, right)):
        untouched = [i for i in range(original.shape[0]) if i not in allowed]
        assert torch.equal(original[untouched], corrected[untouched])
    return result, {"changed_frames": [sorted(left), sorted(right)], "strength": strength,
                    "nonoverlap_RGB_exact_before_encoding": True,
                    "anchor_RGB_exact_before_encoding": True}


def synchronize_clean_pair(clean, matches, strength, decode, encode, measure_spill=True):
    """RGB consensus followed by a VAE encoding *difference*.

    A temporal VAE is not an inverse map and can change frames beyond the edited
    interval. Subtract E(original decoded video) from E(mixed video) so that the
    correction does not include the VAE's ordinary round-trip error. This does
    not guarantee zero spill: measure the corrected decode on every RGB frame.
    """
    import torch
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Invalid strength")
    if strength == 0:
        # In particular, do not decode, encode, quantize or alter any RNG state.
        return clean, {"strength": 0, "exact_identity": True, "vae_calls": 0}
    if len(clean) != 2:
        raise ValueError("The first study handles one pair at a time")
    # Keep decoded videos in CPU RAM; a single frozen model lives on the GPU.
    decoded = [decode(z).detach().float().cpu() for z in clean]
    mixed, receipt = mix_rgb_pair(decoded, matches, strength)
    corrected, diagnostics = [], []
    for index in range(2):
        before = encode(decoded[index])
        after = encode(mixed[index])
        if before.shape != clean[index].shape or after.shape != before.shape:
            raise ValueError("Temporal encoding layout changed")
        delta = (after.float()-before.float()).to(clean[index].device)
        z = clean[index] + delta
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite synchronized latent")
        corrected.append(z)
        item = {"latent_delta_rms": float(delta.square().mean().sqrt()),
                "latent_layout": list(z.shape)}
        if measure_spill:
            changed_rgb = decode(z).detach().float().cpu()
            if changed_rgb.shape != decoded[index].shape:
                raise ValueError("Decode changed the frame count")
            item["decode_change_mae_per_frame"] = (
                (changed_rgb-decoded[index]).abs().flatten(1).mean(1).tolist())
            item["decode_change_max_per_frame"] = (
                (changed_rgb-decoded[index]).abs().flatten(1).max(1).values.tolist())
            item["anchor_change_mae"] = [
                item["decode_change_mae_per_frame"][i] for i in (0, len(decoded[index])-1)]
        diagnostics.append(item)
    return corrected, {**receipt, "temporal_latents_matched_by_RGB_index": False,
                       "correction": "E(mixed decoded RGB) - E(original decoded RGB)",
                       "clips": diagnostics}
