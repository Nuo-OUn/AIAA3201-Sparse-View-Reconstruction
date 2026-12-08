"""Isolated Part3 loss/gradient and real train_stage recovery validation.

No original source/config/result is modified. New dataset clones avoid the
product trainer's native point-cache write to the old dataset. SIGUSR1 stops
the unchanged trainer after a bounded number of actual Adam calls.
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
import shutil
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "runs/baseline_foundation_20261007/fusion"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare():
    criteria = {
        "scope": "existing three R0 checkpoints; unchanged product weighted_loss and train_stage; isolated artifacts only",
        "loss_absolute_tolerance": 2e-6,
        "pixel_gradient_absolute_tolerance": 2e-6,
        "model_tensor_atol": 2e-5,
        "model_tensor_rtol": 2e-5,
        "rng_and_camera_queues": "exact",
        "actual_training_steps_per_call": 4,
        "resume_check": "4 uninterrupted versus 2+2 through the actual checkpoint loader",
        "round_boundary_check": "existing C0/C1/C2 R1 state read/restore and next-step schedule; no claim of official gsplat reproduction",
        "ones_degeneracy": "force every copied C2 view accepted and weights=1; same copied C1 image bytes, same R0 and real batch/RNG",
        "zero_degeneracy": "weights=0 are filtered by actual read_pseudo, then actual trainer must match C0",
        "non_coverage": ["Complete gsplat schedule reproduction", "GS expected-z equivalence to MVS/DA3 depth", "historical per-step supervision trace"],
        "product_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (ROOT / "p4/part3").glob("*.py")},
    }
    save(BASE / "criteria.json", criteria)
    rows = []
    for scene in SCENES:
        root = ROOT / "runs/part3" / scene / "seed2026"
        a, b = read(root / "C1/R1/generation/generated.json"), read(root / "C2/R1/generation/generated.json")
        av, bv = {x["id"]: x for x in a["views"]}, {x["id"]: x for x in b["views"]}
        rows.append({"scene": scene, "R0_sha256": sha(root / "R0/checkpoints/latest.pth"),
                     "R1_parent_equal": a["inputs"]["parent_checkpoint_sha256"] == b["inputs"]["parent_checkpoint_sha256"],
                     "query_ids_equal": list(av) == list(bv),
                     "R1_C1_C2_saved_RGB_equal": {k: a["files"][av[k]["rgb"]] == b["files"][bv[k]["rgb"]] for k in av},
                     "C1_accepted": a["accepted_count"], "C2_accepted": b["accepted_count"]})
    save(BASE / "cpu_precheck.json", {"criteria_sha256": sha(BASE / "criteria.json"), "rows": rows,
                                     "no_model_execution": True})
    print(json.dumps({"status": "PREPARED", "output": str(BASE)}))


def compare(torch, a, b, path="", result=None):
    if result is None:
        result = {"all_close": True, "exact": True, "max_tensor_abs": 0., "differences": []}
    equal, close = True, True
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.shape != b.shape:
            equal = close = False
        else:
            x, y = a.detach().cpu(), b.detach().cpu()
            equal = torch.equal(x, y)
            if x.is_floating_point():
                delta = float((x - y).abs().max()) if x.numel() else 0.
                result["max_tensor_abs"] = max(result["max_tensor_abs"], delta)
                close = bool(torch.allclose(x, y, atol=2e-5, rtol=2e-5))
            else:
                close = equal
    elif isinstance(a, dict):
        equal = close = a.keys() == b.keys()
        if close:
            for k in a:
                compare(torch, a[k], b[k], path + "/" + str(k), result)
    elif isinstance(a, (list, tuple)):
        equal = close = len(a) == len(b)
        if close:
            for i, (x, y) in enumerate(zip(a, b)):
                compare(torch, x, y, path + "/" + str(i), result)
    elif hasattr(a, "dtype") and hasattr(a, "shape"):
        import numpy as np
        equal = close = bool(np.array_equal(a, b))
    else:
        equal = close = a == b
    result["exact"] &= bool(equal)
    result["all_close"] &= bool(close)
    if not close and len(result["differences"]) < 24:
        result["differences"].append(path)
    return result


def cloned_dataset(scene, out):
    source = ROOT / "runs/part2" / scene / "sparse/dataset"
    target = out / "dataset"
    target.mkdir(parents=True)
    for p in source.iterdir():
        if p.name == "sparse":
            shutil.copytree(p, target / p.name)
        elif p.is_dir():
            (target / p.name).symlink_to(p.resolve(), target_is_directory=True)
        else:
            shutil.copy2(p, target / p.name)
    return target


def copied_pseudo(scene, variant, out):
    import numpy as np
    source = ROOT / "runs/part3" / scene / "seed2026/C1/R1/generation"
    manifest = read(source / "generated.json")
    manifest["inputs"]["branch"] = "C1" if variant == "C1" else "C2"
    out.mkdir(parents=True)
    for view in manifest["views"]:
        for name in ("rgb", "weights"):
            (out / view[name]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / view["rgb"], out / view["rgb"])
        weights = np.zeros((view["height"], view["width"]), np.float32) if variant == "zero" else np.ones((view["height"], view["width"]), np.float32)
        np.save(out / view["weights"], weights, allow_pickle=False)
        view["accepted"] = True  # zero removal is tested in the real read_pseudo function
    manifest["files"] = {v[k]: sha(out / v[k]) for v in manifest["views"] for k in ("rgb", "weights")}
    manifest["accepted_count"] = len(manifest["views"])
    save(out / "generated.json", manifest)
    return out


def gpu():
    import numpy as np
    from PIL import Image
    import torch
    import p4.part3.trainer as trainer
    import p4.train as train
    from p4.part3 import config
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Allocated Slurm GPU required")
    criteria = read(BASE / "criteria.json")
    for rel, expected in criteria["product_source_sha256"].items():
        if sha(ROOT / rel) != expected:
            raise ValueError("Frozen product source changed")
    out = BASE / "gpu_v1"
    out.mkdir(parents=True, exist_ok=False)
    cfg, backend = config(), train.load_backend()
    started = time.perf_counter()
    loss_rows, training_rows, round_rows = [], [], []
    for scene in SCENES:
        scene_out = out / scene
        scene_out.mkdir()
        dataset = cloned_dataset(scene, scene_out)
        parent = ROOT / "runs/part3" / scene / "seed2026/R0/checkpoints/latest.pth"
        source = ROOT / "runs/part3" / scene / "seed2026/C1/R1/generation"
        view = read(source / "generated.json")["views"][0]
        target = torch.tensor(np.asarray(Image.open(source / view["rgb"]).convert("RGB"), np.float32) / 255, device="cuda").permute(2, 0, 1)
        torch.manual_seed(9026)
        prediction = torch.rand_like(target).requires_grad_()
        ones, zeros = torch.ones_like(target[0]), torch.zeros_like(target[0])
        native = .8 * backend.losses.l1_loss(prediction, target) + .2 * (1 - backend.losses.ssim(prediction, target))
        weighted = trainer.weighted_loss(torch, backend.losses, prediction, target, ones, .2)
        ng = torch.autograd.grad(native, prediction, retain_graph=True)[0]
        wg = torch.autograd.grad(weighted, prediction)[0]
        zero = trainer.weighted_loss(torch, backend.losses, prediction, target, zeros, .2)
        invalid_rejected = []
        for bad in (-ones, ones * float("nan")):
            try:
                trainer.weighted_loss(torch, backend.losses, prediction, target, bad, .2)
                invalid_rejected.append(False)
            except ValueError:
                invalid_rejected.append(True)
        loss_rows.append({"scene": scene, "source_pseudo_sha256": sha(source / view["rgb"]),
                          "ones_loss_abs": abs(float(native) - float(weighted)),
                          "ones_pixel_gradient_max_abs": float((ng - wg).abs().max()),
                          "zero_returns_none": zero is None, "invalid_confidence_rejected": invalid_rejected})
        pseudo = {name: copied_pseudo(scene, name, scene_out / ("generated_" + name)) for name in ("C1", "C2", "zero")}
        sessions = {}

        def actual_stage(label, branch, generated, limit, round_number=1, parent_path=parent):
            events = []
            instances = []
            counted = {"steps": 0}
            class ProbeGaussian(backend.GaussianModel):
                def training_setup(self, opts):
                    if self.optimizer is not None and "step" in vars(self.optimizer):
                        del self.optimizer.step
                    super().training_setup(opts)
                    if not any(x is self for x in instances):
                        instances.append(self)
                    original = self.optimizer.step
                    def step(*args, **kwargs):
                        gradients = {g["name"]: g["params"][0].grad.detach().cpu().clone() if g["params"][0].grad is not None else None for g in self.optimizer.param_groups}
                        events.append({"lr": {g["name"]: g["lr"] for g in self.optimizer.param_groups}, "gradients": gradients})
                        answer = original(*args, **kwargs)
                        counted["steps"] += 1
                        if counted["steps"] >= limit:
                            os.kill(os.getpid(), signal.SIGUSR1)
                        return answer
                    self.optimizer.step = step
            guarded = copy.copy(backend)
            guarded.GaussianModel = ProbeGaussian
            original_loader = trainer.load_backend
            trainer.load_backend = lambda: guarded
            args = SimpleNamespace(output=str(scene_out / label), dataset=str(dataset), round=round_number,
                                   branch=branch, parent=str(parent_path), seed=2026,
                                   generated=str(generated) if generated else None, origin=None, max_seconds=600)
            try:
                status = trainer.train_stage(args, cfg)
            finally:
                trainer.load_backend = original_loader
                for instance in instances:
                    if "step" in vars(instance.optimizer):
                        del instance.optimizer.step
                instances.clear()
                gc.collect()
            state = torch.load(scene_out / label / "checkpoints/latest.pth", map_location="cpu", weights_only=False)
            return state, events, status

        for label, branch, generated in (("C0", "C0", None), ("C1", "C1", pseudo["C1"]),
                                          ("C2", "C2", pseudo["C2"]), ("zero", "C2", pseudo["zero"])):
            sessions[label] = actual_stage(label, branch, generated, 4)
        resumed_first = actual_stage("resume_C1", "C1", pseudo["C1"], 2)
        resumed_last = actual_stage("resume_C1", "C1", pseudo["C1"], 2)
        checks = {}
        for key, left, right in (("C2_ones_vs_C1", sessions["C1"], sessions["C2"]),
                                 ("all_zero_vs_C0", sessions["C0"], sessions["zero"]),
                                 ("C1_4_vs_2plus2", sessions["C1"], resumed_last)):
            a, b = left[0], right[0]
            checks[key] = {"gaussian_optimizer_density_state": compare(torch, a["gaussians"], b["gaussians"]),
                           "real_queue": a["remaining_camera_indices"] == b["remaining_camera_indices"],
                           "pseudo_queue": a["remaining_pseudo_indices"] == b["remaining_pseudo_indices"],
                           "rng": compare(torch, a["rng"], b["rng"]), "iteration": [a["iteration"], b["iteration"]]}
            if key != "C1_4_vs_2plus2":
                checks[key]["per_step_gradients_and_lr"] = compare(torch, left[1], right[1])
        checks["C1_4_vs_2plus2"]["per_step_gradients_and_lr"] = compare(torch, sessions["C1"][1], resumed_first[1] + resumed_last[1])
        checks["C0_C1_RNG_after_four_steps"] = compare(torch, sessions["C0"][0]["rng"], sessions["C1"][0]["rng"])
        checks["C0_C1_RNG_after_four_steps"]["gate"] = False
        checks["C0_C1_RNG_after_four_steps"]["interpretation"] = "Descriptive: pseudo sampling consumes shared Python RNG; equal starts do not guarantee later equal real batches."
        training_rows.append({"scene": scene, "checks": checks,
                              "status": {k: v[2] for k, v in sessions.items()},
                              "intervention": "Subclass only observes gradients/LR and sends SIGUSR1 after actual optimizer calls; mathematics and trainer source unchanged."})
        # Actual round-2 loader, one real step from each historical R1 parent.
        for branch in ("C0", "C1", "C2"):
            r1 = ROOT / "runs/part3" / scene / "seed2026" / branch / "R1/checkpoints/latest.pth"
            generated = ROOT / "runs/part3" / scene / "seed2026" / branch / "R2/generation" if branch != "C0" else None
            state, events, status = actual_stage("round2_" + branch, branch, generated, 1, 2, r1)
            old = torch.load(r1, map_location="cpu", weights_only=False)
            # Independent restoration reference uses official restore and saved optimizer state.
            options = SimpleNamespace(dataset=dataset, output=scene_out / "reference", iterations=13000, white_background=False)
            _, opt = train._reference_options(backend, options)
            model = backend.GaussianModel(3)
            # Scene.create_from_pcd normally initializes these disabled exposure
            # fields before native restore; this independent reference has no Scene.
            model._exposure = torch.nn.Parameter(torch.eye(3, 4, device="cuda")[None].repeat(len(old["camera_order"]), 1, 1), requires_grad=False)
            model.pretrained_exposures = None
            model.restore(train._restore_gaussian_parameters(torch, old["gaussians"]), opt)
            restore_comparison = compare(torch, model.capture(), old["gaussians"])
            expected_lr = model.update_learning_rate(10001)
            train.restore_rng(torch, old["rng"])
            expected_queue = list(old["remaining_camera_indices"])
            expected_camera = train.next_camera_index(expected_queue, len(old["camera_order"]))
            expected_rng = train.capture_rng(torch)
            round_rows.append({"scene": scene, "branch": branch, "parent_sha256": sha(r1),
                               "actual_iteration": state["iteration"], "actual_x_lr": events[0]["lr"]["xyz"],
                               "independent_expected_x_lr": expected_lr, "official_restore_matches_saved_state": restore_comparison,
                               "expected_next_real_camera": old["camera_order"][expected_camera],
                               "real_queue_matches": expected_queue == state["remaining_camera_indices"],
                               "rng_after_one_step_matches": compare(torch, expected_rng, state["rng"]),
                               "scope": "Actual round2 loader and first update; independent saved-state restore, not a full round rerun."})
        del sessions, resumed_first, resumed_last
        torch.cuda.empty_cache()
    gates = [x["ones_loss_abs"] <= 2e-6 and x["ones_pixel_gradient_max_abs"] <= 2e-6 and x["zero_returns_none"] and all(x["invalid_confidence_rejected"]) for x in loss_rows]
    for row in training_rows:
        for key in ("C2_ones_vs_C1", "all_zero_vs_C0", "C1_4_vs_2plus2"):
            c = row["checks"][key]
            gates.append(c["gaussian_optimizer_density_state"]["all_close"] and c["real_queue"] and c["pseudo_queue"] and c["rng"]["exact"] and c["per_step_gradients_and_lr"]["all_close"])
    gates.extend(x["actual_iteration"] == 10001 and x["official_restore_matches_saved_state"]["all_close"] and x["actual_x_lr"] == x["independent_expected_x_lr"] and x["real_queue_matches"] and x["rng_after_one_step_matches"]["exact"] for x in round_rows)
    summary = {"status": "PASS" if all(gates) else "FAIL", "criteria_sha256": sha(BASE / "criteria.json"),
               "loss_checks": loss_rows, "actual_trainer_checks": training_rows, "round_boundary_checks": round_rows,
               "elapsed_seconds": time.perf_counter() - started, "slurm_job_id": os.environ["SLURM_JOB_ID"],
               "not_official_geoquery_benchmark": True, "old_artifacts_modified": False}
    save(out / "summary.json", summary)
    print(json.dumps({"status": summary["status"], "output": str(out), "seconds": summary["elapsed_seconds"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "gpu"), required=True)
    args = parser.parse_args()
    prepare() if args.mode == "prepare" else gpu()
