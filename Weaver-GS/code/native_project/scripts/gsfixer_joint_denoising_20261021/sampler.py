"""Actual frozen GSFixer sampling with a resumable pair of denoising states.

Native calls supply the baseline and conditioning. The research path replays
those same inputs one diffusion step at a time. No LoRA module is imported or
injected, and no network receives an optimizer or an update.
"""
from __future__ import annotations
import gc
import time
from .common import *
from .synchronization import clean_estimate, step_with_clean_correction, synchronize_clean_pair


class FrozenSampler:
    def __init__(self, scene, output, native=False):
        import torch
        self.torch = torch
        torch.set_num_threads(4)
        self.opts = native_args(scene, output)
        # Upstream has an absolute 'vggt' import rooted at this directory.
        import sys
        sys.path.insert(0, str(SOURCE / "gsfixer/vggt"))
        from gsfixer.cogvideo.inference import GSFixer
        start = time.monotonic()
        if native:
            self.fixer = GSFixer(self.opts)
        else:
            # Only the original pipeline is needed once conditioning is cached.
            # This skips unused BLIP/DINO/VGGT loading, without changing inputs.
            self.fixer = GSFixer.__new__(GSFixer)
            self.fixer.opts = self.opts
            self.fixer.setup_diffusion(self.opts)
        self.pipe = self.fixer.pipeline
        self.manual = False
        self.scene = scene
        self.load_seconds = time.monotonic()-start
        self.location = None
        for module in (self.pipe.transformer, self.pipe.vae):
            module.requires_grad_(False)
        # Upstream's custom from_pretrained_2d returns a training=True module.
        # Preserve that mode rather than silently changing the native baseline.
        # Its configured dropout is zero; fail if a stochastic layer is found.
        assert not any(isinstance(m, torch.nn.Dropout) and m.training and m.p > 0
                       for m in self.pipe.transformer.modules())
        write(output / f"loading_{os.environ['SLURM_JOB_ID']}_{time.time_ns()}.json",
              {"seconds": self.load_seconds, "native_features_loaded": native,
               "gpu": torch.cuda.get_device_name(), "weights_updated": False,
               "lora_modules": [n for n, _ in self.pipe.transformer.named_modules() if "lora" in n.lower()]})

    def native_clip(self, clip, folder):
        import numpy as np
        torch = self.torch
        if self.manual:
            raise RuntimeError("Native baseline must run before manual placement is installed")
        folder.mkdir(parents=True, exist_ok=True)
        ready = folder / "complete.json"
        if ready.exists():
            record = read(ready)
            for item in record["artifacts"]:
                checked(item)
            return record
        receipt = control_receipt(self.scene, clip)
        pack = torch.load(checked(receipt["control"]), map_location="cpu", mmap=True, weights_only=False)
        captured, golden = {}, []
        original_step = self.pipe.scheduler.step
        started = time.monotonic()

        def hook(module, args, kwargs):
            if captured:
                return
            assert kwargs["hidden_states"].shape == (2, 13, 32, 60, 90)
            captured.update(cpu_tree(kwargs))
            captured["cameras"] = pack["camera_infos"]
            captured["control"] = receipt["control"]
            captured["parent"] = receipt["parent"]
            captured["clip"] = clip
            captured["scene"] = self.scene
            captured["seed"] = 43
            captured["scheduler_config"] = dict(self.pipe.scheduler.config)
            captured["scheduler_timesteps"] = self.pipe.scheduler.timesteps.detach().cpu().clone()
            captured["dtype"] = str(kwargs["encoder_hidden_states"].dtype)
            captured["tf32"] = torch.backends.cuda.matmul.allow_tf32
            captured["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
            captured["cudnn_benchmark"] = torch.backends.cudnn.benchmark
            captured["transformer_training"] = module.training
            return None

        def step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            golden.append(result[0].detach().to(self.opts.weight_dtype).cpu().clone())
            return result

        h = self.pipe.transformer.register_forward_pre_hook(hook, with_kwargs=True)
        self.pipe.scheduler.step = step
        try:
            with torch.no_grad():
                rgb = self.fixer.repair(pack["control_rgb"].to(self.opts.device))
        finally:
            h.remove()
            self.pipe.scheduler.step = original_step
        assert len(golden) == 50 and tuple(rgb.shape) == (49, 480, 720, 3)
        assert torch.isfinite(rgb).all()
        condition = save_torch(folder / "condition.pt", captured)
        trajectory = save_torch(folder / "native_latents.pt", golden)
        cache = write_cache(folder / "cache.pt", rgb.float(), captured, "A_native")
        record = {"status": "PASS", "scene": self.scene, "clip": clip,
                  "condition": condition, "trajectory": trajectory, "cache": cache,
                  "artifacts": [condition, trajectory, cache],
                  "seconds": time.monotonic()-started, "job_id": os.environ["SLURM_JOB_ID"],
                  "no_lora": True, "native_full_50_steps": True}
        write(ready, record)
        del rgb, golden, pack
        return record

    def prepare_manual(self):
        if self.manual:
            return
        # Repeated model offloading affects placement only. The real zero-strength
        # gate below compares this exact path to the native full sampler.
        from accelerate.hooks import remove_hook_from_module
        for name in ("transformer", "vae", "text_encoder"):
            module = getattr(self.pipe, name, None)
            if module is not None:
                remove_hook_from_module(module, recurse=True)
                module.to("cpu")
        for name in ("captioner", "image_encoder", "vggt"):
            module = getattr(self.fixer, name, None)
            if module is not None:
                module.to("cpu")
        self.manual = True
        self.location = "cpu"
        gc.collect()
        self.torch.cuda.empty_cache()

    def place(self, which):
        self.prepare_manual()
        if self.location != which:
            other = "vae" if which == "transformer" else "transformer"
            getattr(self.pipe, other).to("cpu")
            self.torch.cuda.empty_cache()
            getattr(self.pipe, which).to("cuda")
            self.location = which

    def scheduler(self, condition):
        from diffusers import DDIMScheduler
        result = DDIMScheduler.from_config(condition["scheduler_config"])
        result.set_timesteps(50, device="cuda")
        assert self.torch.equal(result.timesteps.cpu(), condition["scheduler_timesteps"])
        return result

    def predict(self, z, condition, scheduler, index):
        torch = self.torch
        self.place("transformer")
        assert self.pipe.transformer.training == condition["transformer_training"]
        torch.backends.cuda.matmul.allow_tf32 = condition["tf32"]
        torch.backends.cudnn.allow_tf32 = condition["cudnn_tf32"]
        torch.backends.cudnn.benchmark = condition["cudnn_benchmark"]
        def gpu(value):
            if torch.is_tensor(value):
                return value.to("cuda")
            if isinstance(value, dict):
                return {k: gpu(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(gpu(v) for v in value)
            return value
        z = z.cuda()
        t = scheduler.timesteps[index]
        control = condition["hidden_states"][:, :, 16:].cuda()
        latent = scheduler.scale_model_input(torch.cat([z, z]), t)
        x = torch.cat([latent, control], dim=2)
        with torch.no_grad():
            output = self.pipe.transformer(
                hidden_states=x, encoder_hidden_states=gpu(condition["encoder_hidden_states"]),
                timestep=t.expand(x.shape[0]), cross_latents=gpu(condition["cross_latents"]),
                image_rotary_emb=gpu(condition.get("image_rotary_emb")), return_dict=False)[0].float()
            uncond, cond = output.chunk(2)
            prediction = uncond + 6*(cond-uncond)
        return prediction

    def decode(self, z):
        self.place("vae")
        torch = self.torch
        with torch.no_grad():
            out = self.pipe.decode_latents(z.to("cuda", dtype=self.opts.weight_dtype))
            # RGB operations use [0,1], as the final native postprocessor does.
            return (out[0].float().permute(1, 0, 2, 3)/2+.5).clamp(0, 1).cpu()

    def encode(self, rgb):
        self.place("vae")
        with self.torch.no_grad():
            video = (rgb.permute(1, 0, 2, 3)[None]*2-1).to("cuda", dtype=self.opts.weight_dtype)
            result = self.pipe.vae.encode(video)[0].mode()*self.pipe.vae.config.scaling_factor
            return result.permute(0, 2, 1, 3, 4).contiguous().cpu()

    def final_rgb(self, z):
        self.place("vae")
        torch = self.torch
        with torch.no_grad():
            decoded = self.pipe.decode_latents(z.to("cuda", dtype=self.opts.weight_dtype))
            images = self.pipe.video_processor.postprocess_video(video=decoded, output_type="pil")[0]
            import numpy as np
            return torch.stack([torch.from_numpy(np.array(x)).float()/255 for x in images])

    def pair_step(self, latents, conditions, schedulers, index, mapping, strength):
        torch = self.torch
        predictions, clean = [], []
        with torch.no_grad():
            for z, condition, scheduler in zip(latents, conditions, schedulers):
                pred = self.predict(z, condition, scheduler, index)
                predictions.append(pred.cpu())
                clean.append(clean_estimate(scheduler, z.cuda(), pred, scheduler.timesteps[index]).cpu())
            evidence = None
            if index in (29, 39) and strength:
                corrected, evidence = synchronize_clean_pair(
                    clean, mapping, strength, self.decode, self.encode, measure_spill=True)
            else:
                corrected = [None, None]
            result = []
            for z, pred, new_clean, scheduler in zip(latents, predictions, corrected, schedulers):
                out = step_with_clean_correction(
                    scheduler, z.cuda(), pred.cuda(), scheduler.timesteps[index],
                    new_clean.cuda() if new_clean is not None else None)
                result.append(out.to(self.opts.weight_dtype).cpu())
            return result, evidence
