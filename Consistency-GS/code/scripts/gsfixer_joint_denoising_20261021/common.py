"""Bookkeeping confined to this experiment; prior runs are read-only inputs."""
from pathlib import Path
import os
import signal
import time
from scripts.teachgs_20261020.controller import read, write, digest, utc

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/gsfixer_joint_denoising_20261021"
OLD = ROOT / "runs/gsfixer_attribution_20261019"
SOURCE = ROOT / "vendor/gsfixer_20261012/project_v1/Reconstruction"
SCENES = ("Re10k-1", "Waymo-405841")


def pointer(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size}


def checked(item):
    p = Path(item["path"])
    if p.stat().st_size != item["bytes"] or digest(p) != item["sha256"]:
        raise RuntimeError("Frozen input changed: " + str(p))
    return p


def native_imports():
    from scripts.gsfixer_abc_search_20261019.fast_v2.common import native_imports as load
    return load()


def native_args(scene, out):
    import sys
    import torch
    native_imports()
    from args import config_args
    m = read(OLD / "inputs" / scene / "manifest.json")
    previous = sys.argv
    try:
        sys.argv = ["frozen_native_args"] + read(checked(m["native_config"]))["argv"]
        result = config_args()
    finally:
        sys.argv = previous
    result.save_dir = str(out / "native_temporary")
    result.weight_dtype = torch.bfloat16
    assert result.num_frames == 49 and result.sample_size == [480, 720]
    assert result.diffusion_inference_steps == 50 and result.diffusion_guidance_scale == 6
    assert result.seed == 43 and not result.train_test_exp
    return result


def save_torch(path, value):
    import torch
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, p)
    return pointer(p)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.nn.Parameter):
        return torch.nn.Parameter(value.detach().cpu().clone(), requires_grad=value.requires_grad)
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def tensor_difference(a, b):
    import torch
    d = a.detach().cpu().double() - b.detach().cpu().double()
    return {"exact": torch.equal(a.cpu(), b.cpu()),
            "max_abs": float(d.abs().max()), "rms": float(d.square().mean().sqrt())}


def matches(scene, pair):
    inventory = read(RUN / "audit" / scene / "inventory.json")
    entry = next(p for p in inventory["pairs"] if p["clips"] == list(pair))
    # This flag is earned by exact matrix equality in the cache audit, not
    # inferred from temporal proximity or a file name.
    return [{**m, "camera_exactly_equal": True} for m in entry["matches"]]


def control_receipt(scene, clip):
    p = ROOT / "runs/teachgs_20261020/controls" / scene / f"clip_{clip:03d}.json"
    result = read(p)
    m = read(OLD / "inputs" / scene / "manifest.json")
    assert result["parent"] == m["parent"] and result["clip_index"] == clip
    assert result["test_access"] is False and result["teacher_rgb_access"] is False
    return result


def write_cache(path, rgb, condition, label):
    data = [{"image": rgb[i].cpu(), "cam_info": c} for i, c in enumerate(condition["cameras"])]
    return save_torch(path, {"data": data, "rgb": rgb.cpu(),
                            "parent": condition["parent"], "clip_index": condition["clip"],
                            "control": condition["control"], "label": label,
                            "weights": "frozen original GSFixer; no LoRA", "round": 0})


class Segment:
    """Complete-state checkpoint contract shared by generation and GS workers."""
    def __init__(self, folder):
        import torch
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.soft = float(os.environ.get("TEACHGS_SOFT_SECONDS", "1200"))
        self.hard = float(os.environ.get("TEACHGS_HARD_SECONDS", "1560"))
        self.protocol = digest(RUN / "protocol.json")
        self.job = os.environ.get("SLURM_JOB_ID")
        if not self.job:
            raise RuntimeError("GPU work requires a real allocation")
        self.request_stop = False
        for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), lambda *_: setattr(self, "request_stop", True))
        self.state = {}
        self.saved_rng = None
        latest = self.folder / "latest.json"
        self.resumed = latest.exists()
        if self.resumed:
            from scripts.gsfixer_reproduction_20261012.runtime.state import restore_rng, rng_state
            from scripts.gsfixer_abc_search_20261019.fast_v2.ownership import fingerprint
            p = read(latest)
            payload = torch.load(checked(p), map_location="cpu", weights_only=False)
            assert payload["protocol_sha256"] == self.protocol
            self.state = payload["state"]
            self.saved_rng = payload["rng"]
            assert fingerprint(self.state) == payload["state_fingerprint"]
            restore_rng(payload["rng"])
            assert fingerprint(rng_state()) == fingerprint(payload["rng"])
            write(self.folder / "restores" / f"{self.job}.json",
                  {"status": "PASS", "exact_saved_state": True, "rng_exact": True,
                   "checkpoint": p, "progress": payload["progress"], "utc": utc()})

    def restore_rng_after_loading(self):
        """Constructing modules may consume RNG; continuation starts after that."""
        if self.saved_rng is not None:
            from scripts.gsfixer_reproduction_20261012.runtime.state import restore_rng, rng_state
            from scripts.gsfixer_abc_search_20261019.fast_v2.ownership import fingerprint
            restore_rng(self.saved_rng)
            assert fingerprint(rng_state()) == fingerprint(self.saved_rng)

    def enough(self, seconds=0):
        elapsed = time.monotonic() - self.started
        return not self.request_stop and elapsed < self.soft and elapsed + seconds + 90 < self.hard

    def save(self, progress, reason):
        from scripts.gsfixer_reproduction_20261012.runtime.state import rng_state
        from scripts.gsfixer_abc_search_20261019.fast_v2.ownership import fingerprint
        payload = {"state": cpu_tree(self.state), "rng": rng_state(),
                   "protocol_sha256": self.protocol, "progress": progress,
                   "reason": reason, "job_id": self.job}
        payload["state_fingerprint"] = fingerprint(payload["state"])
        p = self.folder / "checkpoints" / f"state_{time.time_ns()}.pt"
        item = save_torch(p, payload)
        write(self.folder / "latest.json", item)
        relative = str(p.relative_to(RUN))
        write(self.folder / "checkpoint_receipt.json",
              {"status": "CHECKPOINTED", "complete_state": True, "protocol_sha256": self.protocol,
               "progress": progress, "artifacts": [
                   {**item, "path": relative, "role": "full_state"}], "reason": reason})
        return item

    def finish(self, extra=None):
        write(self.folder / "complete.json",
              {"status": "PASS", "utc": utc(), "job_id": self.job,
               "protocol_sha256": self.protocol,
               "seconds_this_allocation": time.monotonic()-self.started, **(extra or {})})
