"""Four isolated official i3dgs replays, with read-only instrumentation.

prepare: audit six existing runs and freeze four diagnostic inputs/criteria.
run --case NAME: execute pinned train.py with runpy; never overwrite old runs.
summary: aggregate diagnostics without promoting them to formal benchmarks.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import threading
import time
from functools import wraps

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "runs/baseline_foundation_20261007"
HOME = BASE / "i3dgs_cases"
VENDOR = ROOT / "vendor/i3dgs"
COMMIT = "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42"
CASES = ("re10k_full_strict", "re10k_sparse_strict", "dl3dv_native_internal", "dl3dv_strict_internal")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_identity():
    head = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(VENDOR), "diff", "--name-only", "--ignore-submodules=untracked", "HEAD"], text=True).strip()
    if head != COMMIT or dirty:
        raise ValueError("Official tracked source must remain pinned and unchanged")
    paths = [Path(__file__), Path(__file__).with_name("i3dgs_exposure.py"),
             ROOT / "scripts/part2_native.py", ROOT / "p4/part2/assets.py", ROOT / "p4/part2/compatibility.py",
             *[VENDOR / p for p in ("train.py", "args.py", "dataloaders/image_dataset.py", "poses/pose_initializer.py",
                "scene/scene_model.py", "scene/keyframe.py", "scene/scene_model_trainer.py", "scene/scene_model_evaluation.py",
                "scene/scene_model_renderer.py", "scene/optimizers.py")]]
    return {"official_commit": head, "files": {str(p.relative_to(ROOT)): digest(p) for p in paths}}


def prepare():
    if HOME.exists() or (BASE / "i3dgs_plan.json").exists():
        raise FileExistsError("Never replace existing foundation evidence")
    criteria = {"sources": source_identity(), "diagnostic_only": True, "declared_before_replay": True,
                "cases": list(CASES), "official_num_iterations": 30, "finetune_epochs": [],
                "input_read_gate": "every consumed frame must exactly match frozen diagnostic input; no project val/test RGB or reference poses",
                "strict_gate": "zero is_test frames, zero excluded-internal holdout consumed, no Rt/focal input metadata",
                "native_internal_gate": "heldout RGB may initialize/refine its own pose; zero Gaussian optimizer updates on a test frame",
                "training_accounting": "count actual optimization_step/keyframe.step/GaussianAdam.step separately; input_seen is not retained keyframes",
                "exposure": {"classification": "native protocol / reload-information-loss diagnostic, not assumed training error",
                    "fix_scope": "restore recorded matrix to newly deserialized keyframe only; no re-estimation or old artifact edit",
                    "restored_matrix_max_abs": 0.0, "restored_rgb_max_abs": 64 * 2**-23,
                    "loaded_pose_max_abs": 64 * 2**-23,
                    "identity_loss_size": "descriptive, no subjective score threshold"},
                "sampling": "Exposure regression first/middle/last retained keyframe; all per-step pose and exposure states logged",
                "runtime": "4 native runs, planning 4–10 total GPU minutes, hard total requested allocation <=15min",
                "limitations": ["Instrumentation synchronizes small tensors, so walltime is not official benchmark throughput",
                    "Replays diagnose existing configuration; output differences do not overwrite original model evidence",
                    "Internal protocol pair uses 64 project TRAIN frames; it is not an official public benchmark reproduction",
                    "No claim of convergence from 30 iterations; EOF optimization count is measured"]}
    write(BASE / "i3dgs_criteria.json", criteria)
    existing = []
    for scene in ("Waymo-405841", "DL3DV-2", "Re10k-1"):
        for setting in ("full", "sparse"):
            p = ROOT / "runs/part2" / scene / setting
            manifest, metadata, command = read(p / "input_manifest.json"), read(p / "model/metadata.json"), read(p / "native_command.json")
            log = (p / "native.log").read_text(errors="replace")
            existing.append({"scene": scene, "setting": setting, "input_frames": len(manifest["frames"]),
                "retained_keyframes": len(metadata["keyframes"]), "argv": command["argv"],
                "bootstrap_capacity_messages": re.findall(r"\[p4 compatibility\][^\r\n]*", log),
                "serialized_keyframe_fields": sorted(metadata["keyframes"][0]),
                "exposure_serialized": any("colour_corr" in k for k in metadata["keyframes"]),
                "step_count_available": False,
                "eof_bootstrap_inference": "8 -> fewer-camera adapter line plus <8 final keyframes and official EOF path implies bootstrap-only candidate; confirm using replay trace" if scene == "Re10k-1" else "incremental keyframes present; exact historic steps unrecorded",
                "sha256": {f: digest(p / f) for f in ("input_manifest.json", "native_command.json", "native.log", "model/metadata.json", "model/hierarchy.ply")}})
    write(BASE / "i3dgs_existing_audit.json", existing)
    planned = []
    for name in CASES:
        scene = "Re10k-1" if name.startswith("re10k") else "DL3DV-2"
        setting = "sparse" if "sparse" in name else "full"
        original = ROOT / "runs/part2" / scene / setting
        manifest = read(original / "input_manifest.json")
        frames = sorted(manifest["frames"], key=lambda f: f["name"])
        holdout = []
        if name.startswith("dl3dv"):
            frames = frames[:64]
            holdout = [f["name"] for i, f in enumerate(frames) if i % 8 == 0]
        native = name == "dl3dv_native_internal"
        chosen = [f for f in frames if native or f["name"] not in holdout]
        output = HOME / name
        (output / "input/images").mkdir(parents=True)
        frozen = []
        for f in chosen:
            path = original / "input/images" / f["name"]
            if f["split"] != "train" or digest(path) != f["sha256"]:
                raise ValueError("Only hash-bound project training RGB may enter these diagnostics")
            (output / "input/images" / f["name"]).symlink_to(path.resolve())
            frozen.append({"name": f["name"], "sha256": f["sha256"], "original_index": f["original_index"],
                           "native_is_test": native and f["name"] in holdout, "source": str(path.relative_to(ROOT))})
        item = {"name": name, "scene": scene, "source_setting": setting, "diagnostic_only": True,
                "test_hold": 8 if native else -1, "input": frozen, "internal_holdout_names": holdout,
                "excluded_internal_holdouts": [] if native else holdout, "project_heldout_rgb_used": False,
                "reference_poses_used": False, "original_manifest_sha256": digest(original / "input_manifest.json"),
                "original_hierarchy_sha256": digest(original / "model/hierarchy.ply"),
                "criteria_sha256": digest(BASE / "i3dgs_criteria.json")}
        write(output / "input_manifest.json", item)
        planned.append({"name": name, "input_frames": len(chosen), "native_internal_test_frames": len(holdout) if native else 0,
                        "input_manifest_sha256": digest(output / "input_manifest.json")})
    write(BASE / "i3dgs_plan.json", {"status": "PREPARED", "cases": planned, "criteria_sha256": digest(BASE / "i3dgs_criteria.json")})
    return planned


def install_trace(output, manifest, torch):
    from dataloaders.image_dataset import ImageDataset
    from poses.pose_initializer import PoseInitializer
    from scene.scene_model import SceneModel
    from scene.keyframe import Keyframe
    from scene.optimizers import SparseGaussianAdam
    from scripts.baseline_foundation_20261007.i3dgs_exposure import restore_keyframe_colour
    events, models, regression = [], [], []
    local = threading.local()
    expected = {r["name"]: r for r in manifest["input"]}
    def add(kind, **data):
        events.append({"index": len(events), "kind": kind, **data})
    def state(kf):
        return {"name": kf.info.get("name"), "is_test": bool(kf.is_test), "index": kf.index,
                "Rt": kf.get_Rt().detach().cpu().tolist(), "colour_corr": kf.colour_corr.detach().cpu().tolist(),
                "num_steps": getattr(kf, "num_steps", None), "optimize_pose": bool(kf.optimize_pose)}
    def wrap(cls, name, fn):
        original = getattr(cls, name)
        @wraps(original)
        def call(self, *args, **kwargs):
            return fn(original, self, *args, **kwargs)
        setattr(cls, name, call)
    def getnext(fn, self):
        image, info = fn(self)
        name = info["name"]
        if name not in expected or bool(info["is_test"]) != expected[name]["native_is_test"] or "Rt" in info or "focal" in info:
            raise ValueError("Unexpected consumed image/test split/pose metadata")
        add("input_seen", name=name, is_test=bool(info["is_test"]), shape=list(image.shape), reference_pose_present=False)
        return image, info
    wrap(ImageDataset, "getnext", getnext)
    def init(fn, self, *a, **kw):
        result = fn(self, *a, **kw)
        if not self.inference_mode:
            models.append(self)
            add("native_options", options={k: getattr(self.args, k) for k in ("num_iterations", "test_hold", "lr_poses", "lr_colour_corr", "num_keyframes_miniba_bootstrap", "save_at_finetune_epoch", "downsampling")})
        return result
    wrap(SceneModel, "__init__", init)
    def bootstrap(fn, self, desc, dicts, ordered):
        add("bootstrap_start", names=[d["info"]["name"] for d in dicts], is_test=[bool(d["info"]["is_test"]) for d in dicts], ordered=bool(ordered), input_seen_so_far=sum(e["kind"] == "input_seen" for e in events))
        result = fn(self, desc, dicts, ordered)
        add("bootstrap_result", success=result[0] is not None, Rt=None if result[0] is None else result[0].detach().cpu().tolist())
        return result
    wrap(PoseInitializer, "initialize_bootstrap", bootstrap)
    def incremental(fn, self, keyframes, desc, index, force_add, is_test):
        caller = sys._getframe(2)
        info = caller.f_locals.get("info", {})
        result = fn(self, keyframes, desc, index, force_add, is_test)
        add("incremental_pose", name=info.get("name"), context_test_flag=bool(is_test), force_add=bool(force_add), success=result[0] is not None,
            reason=str(result[1]), Rt=None if result[0] is None else result[0].detach().cpu().tolist())
        return result
    wrap(PoseInitializer, "initialize_incremental", incremental)
    def retained(fn, self, keyframe, *a, **kw):
        result = fn(self, keyframe, *a, **kw)
        add("retained_keyframe", **state(keyframe))
        return result
    wrap(SceneModel, "add_keyframe", retained)
    def loop(fn, self, n_iters):
        caller = sys._getframe(2)
        add("optimization_loop_begin", iterations=int(n_iters), caller=caller.f_code.co_name, line=caller.f_lineno, keyframe_count=len(self.keyframes))
        result = fn(self, n_iters)
        add("optimization_loop_end", iterations=int(n_iters))
        return result
    wrap(SceneModel, "optimization_loop", loop)
    def optstep(fn, self, *a, **kw):
        local.selected = None
        add("optimization_step_begin", gaussians=int(len(self.xyz)), finetuning=bool(kw.get("finetuning", False)))
        result = fn(self, *a, **kw)
        add("optimization_step_end", selected=getattr(local, "selected", None))
        return result
    wrap(SceneModel, "optimization_step", optstep)
    def kstep(fn, self):
        result = fn(self)
        local.selected = {"name": self.info.get("name"), "is_test": bool(self.is_test)}
        add("keyframe_step", **state(self), optimizer_parameter_names=list(self.optimizer.params))
        return result
    wrap(Keyframe, "step", kstep)
    def gsstep(fn, self, *a, **kw):
        selected = getattr(local, "selected", None)
        if selected is None or selected["is_test"]:
            raise ValueError("Gaussian update selected no keyframe or an internal test keyframe")
        result = fn(self, *a, **kw)
        add("gaussian_step", **selected, parameter_names_with_grad=[k for k, v in self.params.items() if v["val"].grad is not None])
        return result
    wrap(SparseGaussianAdam, "step", gsstep)
    def save(fn, self, path, *a, **kw):
        result = fn(self, path, *a, **kw)
        add("save_complete", path=str(path), keyframes=[state(k) for k in self.keyframes])
        return result
    wrap(SceneModel, "save", save)
    def exposure_regression():
        if len(models) != 1:
            raise ValueError("Expected exactly one native training SceneModel")
        model = models[0]
        rows = [state(k) for k in model.keyframes]
        write(output / "exposure_sidecar.json", {"source": "live native scene after official save/harmonization", "model_metadata_sha256": digest(output / "model/metadata.json"), "keyframes": rows, "diagnostic_only": True})
        harmonization = []
        for index, kf in enumerate(model.keyframes):
            if not kf.is_test:
                continue
            left = next((k for k in reversed(model.keyframes[:index]) if not k.is_test), None)
            right = next((k for k in model.keyframes[index+1:] if not k.is_test), None)
            neighbours = [k for k in (left, right) if k is not None]
            if neighbours:
                manual_mean = sum(k.colour_corr.detach() for k in neighbours) / len(neighbours)
                harmonization.append({"test_name": kf.info["name"], "train_neighbours": [k.info["name"] for k in neighbours],
                                      "max_abs": float((kf.colour_corr - manual_mean).abs().max())})
        write(output / "exposure_harmonization.json", harmonization)
        for index in sorted({0, len(rows) // 2, len(rows) - 1}):
            kf, row = model.keyframes[index], rows[index]
            clone = Keyframe.from_json(kf.to_json(), kf.index, model.height, model.width)
            with torch.no_grad():
                pose_error = float((clone.get_Rt() - kf.get_Rt()).abs().max())
                before_matrix = float((clone.colour_corr - kf.colour_corr).abs().max())
                raw = model.render_from_id(index, compensate_exposure=False)["render"]
                before = model.apply_compensation(clone, raw)
                matrix = torch.as_tensor(row["colour_corr"], dtype=raw.dtype, device=raw.device)
                manual = (matrix[:, :3] @ raw.reshape(3, -1) + matrix[:, 3:4]).clamp(0, 1).reshape_as(raw)
                restore_keyframe_colour(clone, row, torch)
                after = model.apply_compensation(clone, raw)
                regression.append({"name": row["name"], "is_test": row["is_test"], "loaded_pose_max_abs": pose_error,
                    "original_loaded_colour_max_abs": before_matrix, "restored_colour_max_abs": float((clone.colour_corr-kf.colour_corr).abs().max()),
                    "identity_vs_recorded_rgb_max_abs": float((before-manual).abs().max()),
                    "restored_vs_independent_rgb_max_abs": float((after-manual).abs().max()),
                    "official_metadata_has_colour_corr": "colour_corr" in kf.to_json(), "pixels_fitted": False})
        write(output / "exposure_regression.json", regression)
        return rows
    return events, exposure_regression


def run(case):
    criteria = read(BASE / "i3dgs_criteria.json")
    if criteria["sources"] != source_identity():
        raise ValueError("Predeclared diagnostic source changed")
    output = HOME / case
    manifest = read(output / "input_manifest.json")
    plan = read(BASE / "i3dgs_plan.json")
    planned = next(row for row in plan["cases"] if row["name"] == case)
    if (digest(output / "input_manifest.json") != planned["input_manifest_sha256"]
            or manifest["criteria_sha256"] != digest(BASE / "i3dgs_criteria.json")
            or sorted(p.name for p in (output / "input/images").iterdir()) != [r["name"] for r in manifest["input"]]):
        raise ValueError("Frozen input manifest or directory changed")
    if (output / "started.json").exists():
        raise FileExistsError("Retain prior partial diagnostics; no automatic overwrite/restart")
    if (output / "input/sparse").exists():
        raise ValueError("Reference/initialization pose metadata prohibited")
    for row in manifest["input"]:
        if digest(output / "input/images" / row["name"]) != row["sha256"]:
            raise ValueError("Frozen input changed")
    from p4.part2.assets import verify_assets, verify_environment, install_offline_routes
    from p4.part2.compatibility import install_bootstrap_shape_compatibility
    from scripts.part2_native import prepare_runtime
    assets = verify_assets()
    verify_environment()
    import torch
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("An allocated A40 job is required")
    if not (Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth").is_file():
        raise FileNotFoundError("Cached VGG is required; downloads prohibited")
    os.chdir(prepare_runtime(output / "runtime"))
    install_offline_routes()
    import urllib.request
    def no_network(*a, **kw):
        raise RuntimeError("No downloads permitted in foundation GPU replay")
    urllib.request.urlopen = no_network
    torch.hub.download_url_to_file = no_network
    install_bootstrap_shape_compatibility()
    events, exposure_regression = install_trace(output, manifest, torch)
    sys.argv = [str(VENDOR / "train.py"), "-s", str(output / "input"), "-m", str(output / "model"), "--downsampling", "1",
                "--test_hold", str(manifest["test_hold"]), "--viewer_mode", "none", "--save_every", "-1", "--num_iterations", "30",
                "--da3_model_dir", str(ROOT / "weights/i3dgs/da3-base")]
    write(output / "started.json", {"argv": sys.argv, "criteria_sha256": digest(BASE / "i3dgs_criteria.json"), "assets": assets,
                                    "diagnostic_only": True, "seed": 0, "job_id": os.environ["SLURM_JOB_ID"]})
    started, failure, rows = time.perf_counter(), None, []
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
        torch.cuda.synchronize()
        rows = exposure_regression()
    except Exception as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        write(output / "events.json", events)
        counts = {kind: sum(e["kind"] == kind for e in events) for kind in sorted({e["kind"] for e in events})}
        seen = [e["name"] for e in events if e["kind"] == "input_seen"]
        checks = {"input_seen_exactly_once": seen == [r["name"] for r in manifest["input"]],
                  "no_reference_poses": True,
                  "no_gaussian_update_on_test": not any(e.get("is_test") for e in events if e["kind"] == "gaussian_step"),
                  "strict_no_test_frames": manifest["test_hold"] > 0 or not any(e.get("is_test") for e in events)}
        if (output / "exposure_regression.json").exists():
            checks["exposure_sidecar_regression"] = all(
                row["loaded_pose_max_abs"] <= criteria["exposure"]["loaded_pose_max_abs"]
                and row["restored_colour_max_abs"] <= criteria["exposure"]["restored_matrix_max_abs"]
                and row["restored_vs_independent_rgb_max_abs"] <= criteria["exposure"]["restored_rgb_max_abs"]
                for row in read(output / "exposure_regression.json"))
            checks["native_test_exposure_mean"] = all(row["max_abs"] <= criteria["exposure"]["restored_rgb_max_abs"]
                                                       for row in read(output / "exposure_harmonization.json"))
        write(output / "summary.json", {"status": "FAILED" if failure else "COMPLETE", "failure": failure, "diagnostic_only": True,
              "elapsed_seconds_instrumented": time.perf_counter()-started, "counts": counts, "checks": checks,
              "optimization_loops": [e for e in events if e["kind"] == "optimization_loop_begin"],
              "retained_keyframes": len(rows), "input_seen_frames": len(seen), "native_test_pose_steps": sum(e["kind"] == "keyframe_step" and e["is_test"] for e in events),
              "native_train_pose_colour_steps": sum(e["kind"] == "keyframe_step" and not e["is_test"] for e in events),
              "criteria_sha256": digest(BASE / "i3dgs_criteria.json"), "events_sha256": digest(output / "events.json")})
    return read(output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run", "summary"), required=True)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare()
    elif args.mode == "run":
        if not args.case:
            parser.error("--case is required for run")
        result = run(args.case)
    else:
        result = {name: read(HOME / name / "summary.json") if (HOME / name / "summary.json").exists() else {"status": "PENDING"} for name in CASES}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
