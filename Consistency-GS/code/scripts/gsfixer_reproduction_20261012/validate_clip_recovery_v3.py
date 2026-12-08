"""One real native Reconstruction clip, followed by a fresh-process restore.

Only the diagnostic warm-up schedule is shortened. The 49-frame, 50-step,
720x480 generation call is unchanged. Stop after the first atomic clip commit;
the second allocation reloads all actual models and verifies the recovery state
without generating a redundant second clip. Neither phase is a quality result.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "scripts.gsfixer_reproduction_20261012"
RUN = Path("runs/gsfixer_reproduction_20261012")


def write(path, value):
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_json
    atomic_json(path, value)


def digest(path):
    from scripts.gsfixer_reproduction_20261012.runtime.state import sha256
    return sha256(path)


def read(path):
    return json.loads(Path(path).read_text())


def exact_digest(value):
    """Canonical typed bytes for serialization checks, including CameraInfo."""
    import numpy as np
    import torch
    h = hashlib.sha256()
    def walk(v):
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(b"tensor" + str(t.dtype).encode() + str(tuple(t.shape)).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(b"numpy" + str(v.dtype).encode() + str(v.shape).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            h.update(b"dict{")
            for k in sorted(v, key=str):
                walk(k); walk(v[k])
            h.update(b"}")
        elif isinstance(v, (tuple, list)):
            h.update(type(v).__name__.encode() + b"[")
            for item in v: walk(item)
            h.update(b"]")
        elif type(v).__name__ == "CameraInfo":
            h.update(b"CameraInfo"); walk(vars(v))
        elif isinstance(v, np.generic):
            walk(v.item())
        elif isinstance(v, (str, int, float, bool)) or v is None:
            h.update(type(v).__name__.encode() + json.dumps(v, allow_nan=False).encode() + b";")
        else:
            raise TypeError("Unsupported recovery evidence type: " + type(v).__name__)
    walk(value)
    return h.hexdigest()


def configure(native, args):
    """Observe the real native loader/pipeline and stop at one committed clip."""
    import torch
    from scripts.gsfixer_reproduction_20261012.adapter.project_input import configure as project_hook
    from scripts.gsfixer_reproduction_20261012.runtime.state import (
        capture_gaussians, rng_state, restore_rng, StatefulRegSet)
    # runner.py is executed as a separate file by its bounded parent process.
    worker = sys.modules["__main__"]
    if not hasattr(worker, "Continuation"):
        raise RuntimeError("Clip observer must be installed by the native runtime worker")
    phase = os.environ.get("P4_CLIP_CHECK_PHASE")
    if phase not in ("generate", "recover"):
        raise ValueError("Explicit clip validation phase required")
    if not args.repair or args.iterations != 4 or args.start_diffusion_iter != 2:
        raise ValueError("Observer is restricted to its two-update diagnostic warm-up")
    provenance = project_hook(native, args)
    root = Path(args.model.model_path).parent
    audit_file = root / (phase + "_audit.json")
    started = time.monotonic()
    audit = {"phase": phase, "status": "RUNNING", "pipeline_calls": [], "loader": [],
             "official_quality_claim": False, "uses_cpu_mock_generation": False}
    def emit(stage, **kwargs):
        audit.update(stage=stage, elapsed_seconds=time.monotonic()-started, **kwargs)
        if torch.cuda.is_initialized():
            audit["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            audit["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        write(audit_file, audit)

    import gsfixer.cogvideo.inference as inference
    # Import only the bounded safetensors-header helper, not its demo entry.
    sys.path.insert(0, str(ROOT / "scripts/gsfixer_reproduction_20261012"))
    from pilot_demo import read_safetensors_shapes, compare_shapes
    checkpoint_shapes = {}
    for file in sorted(Path(args.transformer_path).glob("*.safetensors")):
        header = read_safetensors_shapes(file)
        if set(header) & set(checkpoint_shapes):
            raise ValueError("Duplicate checkpoint tensor keys")
        checkpoint_shapes.update({k: v["shape"] for k, v in header.items()})
    if not checkpoint_shapes:
        raise ValueError("No original transformer checkpoint inventory")
    cls = inference.CogVideoXCrossTransformer3DModel
    original_loader = cls.from_pretrained_2d.__func__
    original_load_state = torch.nn.Module.load_state_dict
    def audited_state(model, state, *pos, **kw):
        result = original_load_state(model, state, *pos, **kw)
        if isinstance(model, cls):
            audit["loader"].append({"api":"load_state_dict", "strict":kw.get("strict", pos[0] if pos else True),
                "missing_keys":list(result.missing_keys), "unexpected_keys":list(result.unexpected_keys)})
            emit("transformer_state_loaded")
        return result
    torch.nn.Module.load_state_dict = audited_state
    def audited_custom_loader(model_cls, *pos, **kw):
        model = original_loader(model_cls, *pos, **kw)
        comparison = compare_shapes(checkpoint_shapes, {k:list(v.shape) for k,v in model.state_dict().items()})
        audit["transformer_original_header_comparison"] = comparison
        emit("custom_from_pretrained_2d_complete")
        if any(comparison[k] for k in ("missing_keys", "unexpected_keys", "shape_mismatches")):
            raise RuntimeError("Custom loader skipped or reshaped original checkpoint tensors")
        if any(x["missing_keys"] or x["unexpected_keys"] for x in audit["loader"]):
            raise RuntimeError("Custom loader reported incomplete parameter loading")
        return model
    cls.from_pretrained_2d = classmethod(audited_custom_loader)

    def tensor_summary(t):
        t = t.detach()
        result = {"shape":list(t.shape), "dtype":str(t.dtype), "finite":bool(torch.isfinite(t).all()),
                  "min":float(t.min()), "max":float(t.max()), "sha256":exact_digest(t)}
        if not result["finite"]:
            raise RuntimeError("Nonfinite pipeline input")
        return result
    pipeline_cls = inference.CogVideoXVideoToVideoControlPipeline
    call = pipeline_cls.__call__
    def observed_call(pipeline, *pos, **kw):
        if phase == "recover":
            raise RuntimeError("Recovery probe must reuse its committed clip, never generate again")
        settings = {k:kw[k] for k in ("height", "width", "num_inference_steps", "guidance_scale")}
        if settings != {"height":480,"width":720,"num_inference_steps":50,"guidance_scale":6.0}:
            raise RuntimeError("Native full-clip settings changed")
        if list(kw["control_video"].shape) != [1,3,49,480,720] or kw["generator"].initial_seed() != 43:
            raise RuntimeError("Native clip length or diffusion seed changed")
        if kw.get("callback_on_step_end") is not None:
            raise RuntimeError("Unexpected pre-existing callback")
        row = {"settings":settings,"seed":43,"prompt":kw["prompt"],"steps":[],
               "inputs":{k:tensor_summary(kw[k]) for k in
                         ("control_video","ref_image","ref_dino_latents","ref_vggt_latents")}}
        audit["pipeline_calls"].append(row)
        began = time.monotonic()
        def step(pipe, index, timestep, values):
            row["steps"].append(int(index))
            if index == 0 or (index+1)%10 == 0: emit("denoising", completed_steps=int(index)+1)
            return values
        kw["callback_on_step_end"] = step
        if len(audit['real_feature_comparisons']) != 2:
            raise RuntimeError('Missing real DINO/VGGT equivalence evidence before diffusion')
        row['input_requires_grad'] = {k:kw[k].requires_grad for k in
                                      ('control_video','ref_image','ref_dino_latents','ref_vggt_latents')}
        if any(row['input_requires_grad'].values()):
            raise RuntimeError('Unused autograd graph reached inference-only diffusion')
        emit('native_pipeline_entry')
        try:
            result = call(pipeline, *pos, **kw)
        except Exception as error:
            emit('pipeline_failed', status='FAILED', error=str(error),
                 allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())
            raise
        torch.cuda.synchronize()
        row["seconds"] = time.monotonic()-began
        if row["steps"] != list(range(50)) or len(result.frames[0]) != 49:
            raise RuntimeError("Incomplete native denoising output")
        emit("clip_inference_complete")
        return result
    pipeline_cls.__call__ = observed_call
    original_boundary = worker.Continuation.clip_boundary
    def stop_after_first(runtime, start_index):
        try:
            original_boundary(runtime, start_index)
        except worker.SegmentComplete:
            # A normal wall-clock yield after atomic commit is equally valid;
            # preserve the same checkpoint and finish only its audit record.
            pass
        if runtime.state["generation"]["next_clip"] != 1 or len(runtime.state["clips"]) != 1:
            raise RuntimeError("Expected exactly one committed native clip")
        if len(audit["pipeline_calls"]) != 1:
            raise RuntimeError("Expected exactly one full real pipeline call")
        emit("clip_committed", status="REAL_CLIP_COMMITTED", checkpoint=runtime.latest,
             clip=runtime.state["clips"][0], generation={
                 k:runtime.state["generation"][k] for k in ("round","next_clip","total_clips","parent_model_checkpoint")},
             generation_pose_sha256=exact_digest(runtime.state["generation"]["random_pose"]),
             completed_clip_seconds=runtime.state["completed_clip_seconds"])
        runtime.status("SEGMENT_COMPLETE", reason="diagnostic_first_complete_clip")
        raise worker.SegmentComplete("diagnostic_first_complete_clip")
    worker.Continuation.clip_boundary = stop_after_first

    if phase == "recover":
        def verify_recovery(runtime):
            if runtime.latest is None:
                raise RuntimeError("Recovery phase requires a committed checkpoint")
            saved = torch.load(runtime.latest["path"], map_location="cpu", weights_only=False)
            scene = runtime.manager.scene
            actual = {"gaussians":capture_gaussians(scene.gaussians),
                "loaders":{name:getattr(scene,name).state_dict() for name in saved["loaders"]},
                "regset":scene.regset.state_dict(include_data=False), "rng":rng_state(),
                "ema_loss_for_log":runtime.manager.ema_loss_for_log,
                "ema_Ll1depth_for_log":runtime.manager.ema_Ll1depth_for_log}
            comparisons = {key:{"saved":exact_digest(saved[key]),"restored":exact_digest(value)}
                           for key,value in actual.items()}
            if any(v["saved"] != v["restored"] for v in comparisons.values()):
                emit("recovery_mismatch", comparisons=comparisons)
                raise RuntimeError("Fresh process failed exact recovery of committed native state")
            g = runtime.state["generation"]
            if runtime.state["iteration"] != 2 or g["next_clip"] != 1 or g["total_clips"] != 7:
                raise RuntimeError("Absolute iteration or generation cursor was not recovered")
            clips = runtime.state["clips"]
            if len(clips) != 1 or digest(clips[0]["path"]) != clips[0]["sha256"]:
                raise RuntimeError("Committed clip changed")
            clip = torch.load(clips[0]["path"], map_location="cpu", weights_only=False)
            if exact_digest(clip["data"]) != exact_digest(scene.regset.data) or len(scene.regset) != 49:
                raise RuntimeError("Fresh process failed exact cached RGB/camera restoration")
            # Probe next generated sample against the serialized native cursor,
            # then restore it, including RNG, so this is an observational check.
            before = rng_state(); regstate = scene.regset.state_dict(include_data=False)
            expected = StatefulRegSet(); expected.data = clip["data"]; expected.load_state_dict(saved["regset"])
            expect_hash = exact_digest(next(expected)); restore_rng(before)
            got_hash = exact_digest(next(scene.regset))
            scene.regset.load_state_dict(regstate); restore_rng(before)
            if got_hash != expect_hash: raise RuntimeError("Next generated sample differs after recovery")
            # Use the real native overlap calculation, not copied constants.
            outpaint = native.OutpaintSparse(runtime.manager.extrapolator,scene,args)
            starts, overlaps = outpaint.generate_overlapping_indices(85)
            remaining = runtime.remaining_clips(starts, overlaps)
            if remaining != list(zip(starts,overlaps))[1:]:
                raise RuntimeError("Recovery would repeat or skip a generated clip")
            emit("fresh_process_full_restore_complete", status="REAL_CLIP_RECOVERY_PASS",
                 exact_state=comparisons, cached_rgb_camera_sha256=exact_digest(scene.regset.data),
                 next_generated_sample_sha256=got_hash, next_clip=1, remaining_clips=len(remaining),
                 reloaded_native_models=True, pipeline_calls_during_restore=0,
                 scope="One real clip and complete native cold restore; no diffusion step-level continuation or full-round claim")
            runtime.status("SEGMENT_COMPLETE", reason="diagnostic_fresh_process_restore_verified")
            raise worker.SegmentComplete("diagnostic_fresh_process_restore_verified")
        worker.Continuation.run = verify_recovery
    from scripts.gsfixer_reproduction_20261012.adapter.generation_memory_v3 import install, install_feature_probe
    memory = install(native)
    audit['memory_adapter'] = memory
    audit['real_feature_comparisons'] = []
    original_init = native.GSFixer.__init__
    def probe_features_after_load(instance, *pos, **kw):
        original_init(instance, *pos, **kw)
        if phase == 'generate':
            def feature_result(row):
                audit['real_feature_comparisons'].append(row)
                emit('real_feature_equivalence')
            install_feature_probe(instance.image_encoder, lambda x: x.last_hidden_state,
                                  'DINOv2', feature_result)
            install_feature_probe(instance.vggt.aggregator, lambda x: x[0][-1],
                                  'VGGT_aggregator_last_output', feature_result)
    native.GSFixer.__init__ = probe_features_after_load
    emit("observer_installed")
    return {**provenance, **memory, "clip_observer_sha256":digest(__file__), "diagnostic_only":True,
            "math_modified_by_observer":False, "stop_scope":"one complete clip; full native cold restore"}


def driver(options):
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    estimate = options.estimated_clip_seconds
    if estimate is None:
        ready = read(options.estimate_from_demo)
        if ready.get("status") != "PILOT_COMPLETE":
            raise RuntimeError("Require a completed real official demo before the Reconstruction clip")
        demo = read(ready["complete_evidence"])
        if digest(ready["complete_evidence"]) != ready["complete_sha256"]:
            raise RuntimeError("Demo timing evidence changed")
        estimate = float(demo["native_pipeline_seconds_including_output_audit"]) + 30.
        write(output/(options.phase+"_timing_assumption.json"), {
            "measured_demo_pipeline_seconds":demo["native_pipeline_seconds_including_output_audit"],
            "feature_preparation_allowance_seconds":30, "runtime_reserve_multiplier":1.3,
            "source":str(options.estimate_from_demo),
            "limitation":"Demo is an initial estimate; Reconstruction's measured full clip replaces it before formal work"})
    if not 0 < estimate < 1440:
        raise ValueError("A complete native clip has not been shown to fit a debug allocation")
    spec = read(ROOT/RUN/"planning/formal_v1/Re10k-1__GSFixer30k/native_config.json")
    argv = list(spec["argv"])
    replacements = {"--iterations":"4", "--start_diffusion_iter":"2", "--diffusion_until":"3",
                    "--test_iterations":"999999", "--save_dir":str(output/"native_temporary")}
    for flag,value in replacements.items(): argv[argv.index(flag)+1] = value
    config = {"argv":argv}
    protocol = {"kind":"DIAGNOSTIC_REAL_CLIP_RECOVERY", "scene":"Re10k-1", "warmup_updates":2,
        "full_clip_frames":49,"full_clip_steps":50,"resolution":[720,480],"diffusion_seed":43,
        "quality_claim":False,"reference_held_out_RGB_used":False,
        "acceptance_before_execution":{"loader":"all original checkpoint keys and shapes, no missing native parameters",
            "clip":"50 steps,49 finite RGB frames, atomically committed with parent model",
            "cold_restore":"exact model/optimizer/loaders/RNG/EMA/regset and cached camera/RGB bytes",
            "next_clip":"one committed, six remaining, no duplicate generation"},
        "wrapper_sha256":digest(__file__),
        "memory_adapter_sha256":digest(ROOT/"scripts/gsfixer_reproduction_20261012/adapter/generation_memory.py"),
        "generation_memory_policy":"no_grad over frozen repair; Gaussian training unchanged",
        "real_feature_gate":"original versus no_grad consumed DINO/VGGT output and RNG exact"}
    for name,value in [("native_config.json",config),("protocol.json",protocol)]:
        p = output/name
        if p.exists() and read(p) != value: raise ValueError("Diagnostic changed; use a new output namespace")
        if not p.exists(): write(p,value)
    if options.phase == "recover" and read(output/"run/generate_audit.json")["status"] != "REAL_CLIP_COMMITTED":
        raise RuntimeError("Recover only a complete real clip")
    if options.phase == "generate" and (output/"run/latest_checkpoint.json").exists():
        raise RuntimeError("Do not repeat pilot generation automatically; preserve and inspect existing checkpoint")
    command = [sys.executable,"-B","-m",PREFIX+".runtime.runner","--source-root",
        str(ROOT/"vendor/gsfixer_20261012/project_v1/Reconstruction"),
        "--config-json",str(output/"native_config.json"),"--protocol-json",str(output/"protocol.json"),
        "--output-run",str(output/"run"),"--adapter-module",PREFIX+".validate_clip_recovery_v3",
        "--python-path",str(ROOT),"--max-seconds","1200","--hard-stop-seconds","1560",
        "--checkpoint-margin-seconds","120","--estimated-clip-seconds",str(estimate)]
    write(output/(options.phase+"_command.json"),{"command":command,"phase":options.phase})
    env = dict(os.environ,P4_CLIP_CHECK_PHASE=options.phase)
    with (output/(options.phase+".log")).open("x") as log:
        code = subprocess.run(command,env=env,stdout=log,stderr=log,cwd=ROOT).returncode
    audit = read(output/"run"/(options.phase+"_audit.json"))
    expected = "REAL_CLIP_COMMITTED" if options.phase=="generate" else "REAL_CLIP_RECOVERY_PASS"
    if code != 75 or audit["status"] != expected:
        raise RuntimeError("Real clip phase incomplete; inspect its preserved log")
    write(output/(options.phase+"_ready.json"), {"status":expected,"audit":str(output/"run"/(options.phase+"_audit.json")),
           "audit_sha256":digest(output/"run"/(options.phase+"_audit.json")),"scope":protocol})
    print(json.dumps({"status":expected,"output":str(output)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["generate","recover"],required=True)
    p.add_argument("--output",type=Path,required=True)
    timing = p.add_mutually_exclusive_group(required=True)
    timing.add_argument("--estimated-clip-seconds",type=float)
    timing.add_argument("--estimate-from-demo",type=Path)
    driver(p.parse_args())
