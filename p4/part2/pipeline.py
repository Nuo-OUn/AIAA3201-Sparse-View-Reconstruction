from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.data import canonical_hash
from p4.geometry import ColmapCamera, ColmapImage, ColmapModel, ColmapPoint, write_colmap_text


def config():
    return load_json(ROOT / "configs/part2.json")


def scene_specs(cfg):
    return {**cfg["scenes"], **cfg.get("extra_scenes", {})}


def select_frames(manifest, setting, cfg=None):
    """Select against the ORIGINAL index, rejecting (never dropping) holdouts."""
    cfg = cfg or config()
    frames = manifest["frames"]
    indices = [f["original_index"] for f in frames]
    names = [f["image_name"] for f in frames]
    if len(set(indices)) != len(indices) or len(set(names)) != len(names):
        raise ValueError("Duplicate original frame indices or image names")
    if indices != sorted(indices) or any(i < 0 for i in indices):
        raise ValueError("Manifest must preserve sorted nonnegative original indices")
    if setting == "sparse":
        spec = scene_specs(cfg)[manifest["scene"]]
        stride, offset = spec["stride"], spec["offset"]
        if stride <= 0 or not 0 <= offset < stride:
            raise ValueError("Invalid original-index sampling rule")
        selected = [f for f in frames if f["original_index"] % stride == offset]
        if any(f["split"] != "train" for f in selected):
            raise ValueError("Sparse offset intersects held-out RGB; change and freeze protocol explicitly")
    elif setting in {"full", "smoke"}:
        selected = [f for f in frames if f["split"] == "train"]
        if setting == "smoke":
            selected = selected[:cfg["smoke"]["first_train_frames"]]
    else:
        raise ValueError("Unknown Part 2 setting")
    if not selected:
        raise ValueError("No allowed training frames")
    for frame in selected:
        name = frame["image_name"]
        if Path(name).name != name or "\\" in name or frame["processed_path"] != f"train/images/{name}":
            raise ValueError("Input RGB does not belong to the train-only flat image directory")
    return selected


def _copy_checked(source, target, digest):
    if sha256(source) != digest:
        raise ValueError(f"RGB hash mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != digest:
            raise ValueError(f"Previously prepared RGB changed: {target}")
    else:
        shutil.copy2(source, target)


def verify_input(output):
    output = Path(output)
    protocol = load_json(output / "input_manifest.json")
    inputs = output / "input"
    if {p.name for p in inputs.iterdir()} != {"images"}:
        raise ValueError("i3dgs source must contain only images/; camera/GT metadata is forbidden")
    names = {f["name"] for f in protocol["frames"]}
    found = {p.relative_to(inputs / "images").as_posix() for p in (inputs / "images").rglob("*") if p.is_file()}
    if found != names or len(names) != len(protocol["frames"]):
        raise ValueError("Unexpected/missing/duplicate images in Part 2 input")
    for f in protocol["frames"]:
        if f["split"] != "train" or sha256(inputs / "images" / f["name"]) != f["sha256"]:
            raise ValueError("Part 2 RGB integrity or split isolation failure")
    return protocol


def prepare(prepared, output, setting):
    """Copies only declared training RGB; never opens eval_reference.json."""
    prepared, output = Path(prepared).resolve(), Path(output).resolve()
    cfg, manifest = config(), load_json(prepared / "manifest.json")
    frames = select_frames(manifest, setting, cfg)
    sizes = {tuple(f["processed_size"]) for f in frames}
    if len(sizes) != 1:
        raise ValueError("Official i3dgs requires a common image size")
    receipt = {"schema_version": 1, "part": "part2", "scene": manifest["scene"], "setting": setting,
               "source_manifest_sha256": sha256(prepared / "manifest.json"),
               "data_protocol_hash": manifest["protocol_hash"], "config_sha256": sha256(ROOT / "configs/part2.json"),
               "split": "train", "reference_poses_used": False,
               "input_intrinsics": cfg["input_intrinsics"], "diagnostic": setting == "smoke",
               "selection": scene_specs(cfg)[manifest["scene"]] if setting == "sparse" else {"kind": setting},
               "frames": [{"name": f["image_name"], "original_index": f["original_index"], "split": "train",
                           "sha256": f["processed_sha256"], "size": f["processed_size"]} for f in frames]}
    receipt["protocol_hash"] = canonical_hash(receipt)
    receipt_path = output / "input_manifest.json"
    if receipt_path.exists() and load_json(receipt_path) != receipt:
        raise ValueError("Part 2 input differs from frozen protocol; use a fresh output directory")
    if (output / "input").exists() and any(p.name != "images" for p in (output / "input").iterdir()):
        raise ValueError("Unexpected files in training source")
    output.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        _copy_checked(prepared / frame["processed_path"], output / "input/images" / frame["image_name"], frame["processed_sha256"])
    atomic_json(receipt_path, receipt)
    verify_input(output)
    return receipt


def metadata_cameras(metadata, protocol):
    """Native metadata stores OpenCV W2C and integer-center principal points.

    Current official i3dgs estimates a shared focal, assumes fx=fy and centered
    principal point. We preserve that estimated K, not reference calibration.
    """
    width, height = int(metadata["config"]["width"]), int(metadata["config"]["height"])
    allowed = {f["name"]: f for f in protocol["frames"]}
    model = ColmapModel()
    seen = set()
    for i, keyframe in enumerate(metadata["keyframes"], 1):
        info, pose = keyframe["info"], np.asarray(keyframe["Rt"], dtype=np.float64)
        name = info["name"]
        if name not in allowed or name in seen or info.get("is_test") or "gt_Rt" in info:
            raise ValueError("Native keyframe contains unknown/held-out/duplicate/reference data")
        if allowed[name]["size"] != [width, height]:
            raise ValueError("Official i3dgs changed RGB resolution without a recorded transformation")
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("Invalid native W2C")
        if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=5e-5) or np.linalg.det(pose[:3, :3]) < 0:
            raise ValueError("Native camera is not a rigid right-handed pose")
        f = float(keyframe.get("f", metadata["config"]["f"]))
        if not np.isfinite(f) or f <= 0:
            raise ValueError("Invalid estimated focal")
        # Native centre ((w-1)/2,(h-1)/2) + COLMAP half-pixel conversion.
        k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
        model.cameras[i] = ColmapCamera(i, width, height, k)
        model.images[i] = ColmapImage(i, i, name, pose)
        seen.add(name)
    if not seen:
        raise ValueError("i3dgs produced no registered cameras (bootstrap/tracking failure)")
    return model


def leaf_points(points, fields, min_opacity=.05, max_points=250000, seed=2026):
    """Read true leaves, excluding hierarchy parents and unusable primitives."""
    points = np.asarray(points)
    child_names = [n for n in fields if n.startswith("child_")]
    if not child_names or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected the official hierarchy PLY with child fields")
    dc = np.stack([np.asarray(fields[f"f_dc_{i}"]).reshape(-1) for i in range(3)], axis=1)
    children = np.stack([np.asarray(fields[n]).reshape(-1) for n in child_names], axis=1)
    raw = np.asarray(fields["opacity"]).reshape(-1)
    if len(raw) != len(points) or dc.shape != points.shape:
        raise ValueError("Invalid hierarchy shape")
    opacity = 1 / (1 + np.exp(-np.clip(raw, -80, 80)))
    valid = np.all(children < 0, axis=1) & np.isfinite(points).all(axis=1) & np.isfinite(dc).all(axis=1)
    valid &= np.isfinite(raw) & (opacity >= min_opacity)
    indices = np.flatnonzero(valid)
    eligible = len(indices)
    if not eligible:
        raise ValueError("No valid opaque hierarchy leaves for the Part 3 bridge")
    if len(indices) > max_points:
        indices = np.sort(np.random.default_rng(seed).choice(indices, max_points, replace=False))
    rgb = np.clip(np.rint((.28209479177387814 * dc[indices] + .5) * 255), 0, 255).astype(np.uint8)
    return points[indices], rgb, {"hierarchy_nodes": len(points), "eligible_leaf_points": eligible,
                                "exported_points": len(indices), "min_opacity": min_opacity,
                                "max_points": max_points, "seed": seed,
                                "geometry_is_surface_ground_truth": False}


def validate_native(output):
    output = Path(output)
    protocol = verify_input(output)
    native = load_json(output / "native_complete.json")
    if native.get("status") != "complete" or native.get("protocol_hash") != protocol["protocol_hash"]:
        raise ValueError("Native i3dgs has not completed this exact protocol")
    for name, digest in native["model_sha256"].items():
        if sha256(output / "model" / name) != digest:
            raise ValueError("Native model changed since completion")
    return protocol, native


def export(output):
    """Export estimated train cameras and native leaf centers at original scale."""
    started, output = time.perf_counter(), Path(output).resolve()
    protocol, native = validate_native(output)
    dataset = output / "dataset"
    from p4.train import validate_training_dataset
    if (output / "part2_complete.json").exists():
        receipt = load_json(output / "part2_complete.json")
        _, fingerprint = validate_training_dataset(dataset)
        if receipt["protocol_hash"] != protocol["protocol_hash"] or receipt["dataset_fingerprint"] != fingerprint:
            raise ValueError("Completed Part 2 bridge was modified")
        return receipt
    if dataset.exists():
        raise FileExistsError("Partial bridge retained for inspection; do not silently overwrite it")
    model = metadata_cameras(load_json(output / "model/metadata.json"), protocol)
    import meshio
    hierarchy = meshio.read(output / "model/hierarchy.ply")
    settings = config()["bridge"]
    xyz, rgb, geometry = leaf_points(hierarchy.points, hierarchy.point_data, settings["min_opacity"], settings["max_points"], settings["seed"])
    for i, (point, color) in enumerate(zip(xyz, rgb), 1):
        model.points3D[i] = ColmapPoint(i, point, color)
    for frame in protocol["frames"]:
        _copy_checked(output / "input/images" / frame["name"], dataset / "images" / frame["name"], frame["sha256"])
    write_colmap_text(dataset / "sparse/0", model)
    attempted = [f["name"] for f in protocol["frames"]]
    registered = [im.name for im in model.images.values()]
    manifest = {"schema_version": 1, "part": "part2", "method": "i3dgs", "setting": protocol["setting"],
                "scene": protocol["scene"], "split": "train", "frames": protocol["frames"], "input_names": attempted,
                "source_manifest_sha256": protocol["source_manifest_sha256"], "source_part2_protocol_hash": protocol["protocol_hash"],
                "protocol_hash": protocol["protocol_hash"], "reference_poses_used": False,
                "pose_source": "i3dgs_estimated", "geometry_source": "i3dgs_hierarchy_leaf_centers",
                "input_intrinsics": "estimated_shared_focal_centered_principal_point", "pixel_coordinates": "colmap_first_center_0.5",
                "coordinate_convention": "OpenCV_world_to_camera_x_right_y_down_z_forward", "scale": "native_i3dgs_arbitrary_monocular",
                "native_model_sha256": native["model_sha256"], "registered_names": registered,
                "missing_names": sorted(set(attempted) - set(registered)), "geometry": geometry,
                "registration_definition": "exported_keyframes/input_RGB; redundant skipped frames are also absent; consult native.log for failure reasons",
                "diagnostic": protocol["diagnostic"]}
    atomic_json(dataset / "manifest.json", manifest)
    _, fingerprint = validate_training_dataset(dataset)
    receipt = {"status": "complete", "part": "part2", "method": "i3dgs", "setting": protocol["setting"],
               "protocol_hash": protocol["protocol_hash"], "dataset_fingerprint": fingerprint,
               "attempted_frames": len(attempted), "registered_frames": len(registered),
               "registration_rate": len(registered) / len(attempted), "missing_names": manifest["missing_names"],
               "registration_definition": manifest["registration_definition"],
               "diagnostic": protocol["diagnostic"], "reconstruction_seconds": native["elapsed_seconds"],
               "export_seconds": time.perf_counter() - started, "geometry": geometry,
               "held_out_evaluation": "separate_independent_evaluator", "resume_supported": False}
    atomic_json(output / "part2_complete.json", receipt)
    return receipt


def verify_smoke_gate():
    """Formal execution requires successful native reconstruction AND rendering."""
    smoke = ROOT / "runs/diagnostic/part2" / config()["smoke"]["scene"] / "smoke"
    gate_path = smoke / "gpu_smoke_verified.json"
    if not gate_path.is_file():
        raise RuntimeError("Part 2 GPU smoke validation is pending; run the bounded diagnostic and independent validation first")
    gate = load_json(gate_path)
    protocol, native = validate_native(smoke)
    summary_path = smoke / "evaluation/validation/summary.json"
    summary = load_json(summary_path)
    from .evaluation import evaluation_runtime_identity
    current_runtime = evaluation_runtime_identity()
    if (gate.get("status") != "verified" or gate.get("summary_sha256") != sha256(summary_path)
            or gate.get("protocol_hash") != protocol["protocol_hash"]
            or protocol.get("config_sha256") != sha256(ROOT / "configs/part2.json")
            or "A40" not in native.get("device", "") or summary.get("status") != "complete"
            or summary.get("diagnostic") is not True
            or any(summary.get("inputs", {}).get(key) != value for key, value in current_runtime.items())):
        raise ValueError("Part 2 GPU smoke gate is stale or inconsistent")
    return gate


def run(output):
    output = Path(output).resolve()
    protocol = verify_input(output)
    if (output / "native_complete.json").exists():
        return export(output)
    if (output / "native_started.json").exists() or (output / "model").exists():
        raise RuntimeError("Unfinished native run retained. Official i3dgs cannot resume full state; inspect failure, never auto-restart")
    from .assets import verify_assets, verify_environment
    verify_assets()
    verify_environment()
    if not protocol["diagnostic"]:
        verify_smoke_gate()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run GPU reconstruction only inside an allocated HPC Slurm job")
    atomic_json(output / "native_started.json", {"status": "started", "job_id": os.environ["SLURM_JOB_ID"], "resume_supported": False})
    log = output / "native.log"
    timed_out = threading.Event()
    timers = []
    with log.open("x", encoding="utf-8") as stream:
        command = [sys.executable, str(ROOT / "scripts/part2_native.py"), "--output", str(output)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                   start_new_session=True)
        def stop_child(sig):
            if process.poll() is None:
                try:
                    # This process group was created exclusively for this child.
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass
        def timeout_child():
            if process.poll() is None:
                timed_out.set()
                stop_child(signal.SIGTERM)
                kill_timer = threading.Timer(config()["smoke"]["termination_grace_seconds"], stop_child, args=(signal.SIGKILL,))
                kill_timer.daemon = True
                timers.append(kill_timer)
                kill_timer.start()
        if protocol["diagnostic"]:
            timer = threading.Timer(config()["smoke"]["max_seconds"], timeout_child)
            timer.daemon = True
            timers.append(timer)
            timer.start()
        try:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            code = process.wait()
        finally:
            for timer in timers:
                timer.cancel()
    if code or timed_out.is_set():
        atomic_json(output / "failure.json", {"status": "failed", "exit_code": code, "log": "native.log", "auto_retry": False,
                                              "diagnostic_time_limit": timed_out.is_set(), "resume_supported": False})
        raise RuntimeError(f"i3dgs failed with status {code}; logs and partial evidence retained")
    return export(output)


def build_stages(configuration=None, scenes=None):
    """Reviewable later-stage graph; this function never submits jobs."""
    cfg, stages = configuration or config(), []
    scenes = list(cfg["scenes"]) if scenes is None else list(scenes)
    if not set(scenes).issubset(scene_specs(cfg)) or len(set(scenes)) != len(scenes):
        raise ValueError("Requested Part 2 scenes are unknown or repeated")
    def artifact(path, field=None, value=None):
        return {"path": path, **({"field": field, "value": value} if field else {})}
    env = artifact("logs/part2_environment_ready.json", "status", "cpu_prepared_gpu_validation_pending")
    assets = artifact("weights/i3dgs/verified.json", "status", "verified")
    def add(name, args, outputs, depends=(), cpu=False, requires=(), **extra):
        stages.append({"name": name, "command": ["bash", "scripts/part2_run.sh", "-m", "p4.part2", *args],
                       "outputs": outputs, "requires": [env, *requires], "depends": list(depends), "cpu_only": cpu,
                       "time": "00:15:00" if cpu else "01:00:00", "cpus": 2 if cpu else 4,
                       "mem": "48G", "max_attempts": 1, "retry_statuses": [], **extra})
    smoke_scene = cfg["smoke"]["scene"]
    smoke = f"runs/diagnostic/part2/{smoke_scene}/smoke"
    smoke_gate = artifact(smoke + "/gpu_smoke_verified.json", "status", "verified")
    specs = [(smoke_scene, "smoke", smoke)] + [(scene, setting, f"runs/part2/{scene}/{setting}") for scene in scenes for setting in ("full", "sparse")]
    for scene, setting, out in specs:
        stem = scene.lower().replace("-", "") + "_" + setting
        add("p2_prepare_" + stem, ["prepare", "--prepared", f"data/prepared/{scene}", "--output", out, "--setting", setting],
            [artifact(out + "/input_manifest.json")], cpu=True, requires=[artifact(f"data/prepared/{scene}/manifest.json")])
        deps = ["p2_prepare_" + stem] + ([] if setting == "smoke" else ["p2_eval_" + smoke_scene.lower().replace("-", "") + "_smoke"])
        add("p2_run_" + stem, ["run", "--output", out], [artifact(out + "/part2_complete.json", "status", "complete")],
            deps, requires=[assets] + ([] if setting == "smoke" else [smoke_gate]),
            prefer_debug=setting == "smoke", formal=setting != "smoke", resume_supported=False,
            time=cfg["smoke"]["allocation_time"] if setting == "smoke" else "01:00:00")
        split = "validation" if setting == "smoke" else "test"
        add("p2_eval_" + stem, ["evaluate", "--prepared", f"data/prepared/{scene}", "--output", out, "--split", split],
            [artifact(out + f"/evaluation/{split}/summary.json", "status", "complete")] + ([smoke_gate] if setting == "smoke" else []), ["p2_run_" + stem],
            requires=[assets], prefer_debug=setting == "smoke", formal=setting != "smoke",
            time="00:15:00" if setting == "smoke" else "01:00:00")
    for scene in scenes:
        stem = scene.lower().replace("-", "")
        add("p2_compare_" + stem, ["compare", "--prepared", f"data/prepared/{scene}", "--output", f"runs/part2/{scene}"],
            [artifact(f"runs/part2/{scene}/paired_pose_metrics.json")], ["p2_eval_" + stem + "_full", "p2_eval_" + stem + "_sparse"], cpu=True)
    return stages
