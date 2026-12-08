"""Render one already-selected Stage 1 model, without any optimization.

Two training diagnostics answer different questions. `train_registered` uses
the estimated cameras actually retained by the algorithm. `train_input_reference`
also covers failed-to-register input photos, using the existing independent
reference-camera convention. Neither diagnostic is a held-out score or a lost
historical training-loss log. Sparse input membership stays sparse.
"""
import argparse
import copy
import gc
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.data import canonical_hash
from p4.evaluate import (NativeEvaluator, validate_snapshot, prepare_evaluation,
                         load_verified_reference, aggregate_metrics, _atomic_png)
from p4.geometry import Sim3, invert_pose, transform_w2c, projection_matrix_from_k
from p4.train import validate_training_dataset

OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def reference_target(frame, reference, similarity):
    """Use the unchanged evaluator's half-pixel and global-Sim3 conventions."""
    if frame["split"] != "train" or reference["split"] != "train":
        raise ValueError("Training diagnostic cannot include held-out RGB")
    if frame["processed_path"] != "train/images/" + frame["image_name"]:
        raise ValueError("Unexpected training-image path")
    if not np.allclose(reference.get("distortion_processed", [0] * 5), 0):
        raise ValueError("Expected already-undistorted RGB")
    k = np.asarray(reference["K_processed"], dtype=float).copy()
    k[0, 2] += .5
    k[1, 2] += .5
    width, height = frame["processed_size"]
    projection_matrix_from_k(k, width, height)
    return {"image_name": frame["image_name"], "processed_path": frame["processed_path"],
            "processed_sha256": frame["processed_sha256"], "width": width, "height": height,
            "K_colmap": k.tolist(),
            "model_w2c": transform_w2c(invert_pose(reference["c2w"]), similarity.inverse()).tolist()}


def render_set(evaluator, prepared, targets, destination, signature, scope):
    """Resume only verified saved frames. Metrics use float renders, not PNGs."""
    started = time.monotonic()
    receipt = {**signature, "targets_sha256": canonical_hash(targets), "scope": scope}
    names = [t["image_name"] for t in targets]
    if len(names) != len(set(names)) or not names:
        raise ValueError("Empty or duplicate target membership")
    if (destination / "inputs.json").exists():
        if load_json(destination / "inputs.json") != receipt:
            raise ValueError("Partial evidence belongs to different inputs")
    else:
        atomic_json(destination / "inputs.json", receipt)
    rows = load_json(destination / "per_frame.json") if (destination / "per_frame.json").exists() else []
    existing = {r["image_name"]: r for r in rows}
    if len(existing) != len(rows) or not set(existing) <= set(names):
        raise ValueError("Invalid cached frame membership")
    for target in targets:
        name = target["image_name"]
        path = prepared / target["processed_path"]
        if sha256(path) != target["processed_sha256"]:
            raise ValueError("Training RGB changed: " + name)
        if name in existing:
            row = existing[name]
            if (row["target_sha256"] != target["processed_sha256"] or
                    sha256(destination / row["render_path"]) != row["render_sha256"]):
                raise ValueError("Cached render or target changed")
            continue
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (target["width"], target["height"]):
                raise ValueError("Training RGB mode/resolution mismatch")
            rgb = np.asarray(image).copy()
        pixels, metrics = evaluator.frame(target, rgb)
        relative = "renders/" + name
        _atomic_png(destination / relative, pixels)
        rows.append({"image_name": name, "target_sha256": target["processed_sha256"],
                     "render_path": relative, "render_sha256": sha256(destination / relative), **metrics})
        atomic_json(destination / "per_frame.json", rows)
    result = {"status": "complete", "split": "train", "diagnostic": True,
              "inputs": receipt, "metrics": aggregate_metrics(rows, names),
              "per_frame_sha256": sha256(destination / "per_frame.json"),
              "evaluation_seconds_this_attempt": time.monotonic() - started,
              "reference_poses_used_only_for_render_evaluation": scope == "all_input_reference_cameras",
              "model_updated": False, "exposure_fit": False, "not_historical_loss": True,
              "not_a_generalization_score": True}
    if (destination / "summary.json").exists():
        prior = load_json(destination / "summary.json")
        if prior["inputs"] != receipt or prior["metrics"] != result["metrics"]:
            raise ValueError("Completed training evidence changed")
        return prior
    atomic_json(destination / "summary.json", result)
    return result


def native_shadow(base, destination):
    """The original evaluator writes under its model directory.

    Link immutable inputs into a new directory so that its unchanged entry point
    writes all new validation evidence here, never into the frozen native run.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("input", "model", "dataset", "input_manifest.json", "native_complete.json", "part2_complete.json"):
        link = destination / name
        if link.is_symlink():
            if link.resolve() != (base / name).resolve():
                raise ValueError("Shadow input points to the wrong model")
        elif link.exists():
            raise FileExistsError(str(link))
        else:
            link.symlink_to((base / name).resolve(), target_is_directory=(base / name).is_dir())


def run(case_id):
    started = time.monotonic()
    plan = load_json(OUT / "plan.json")
    for name, digest in plan["source_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError("Frozen scientific source changed: " + name)
    case = next(r for r in plan["cases"] if r["id"] == case_id)
    prepared, dataset, base = (Path(case[k]) for k in ("prepared", "dataset", "base"))
    destination = OUT / "cases" / case_id
    if sha256(prepared / "manifest.json") != case["manifest_sha256"]:
        raise ValueError("Prepared manifest changed")
    if sha256(dataset / "manifest.json") != case["dataset_manifest_sha256"]:
        raise ValueError("Initialization membership changed")
    cameras, fingerprint = validate_training_dataset(dataset)
    if case["native"]:
        from p4.part2.pipeline import validate_native
        from p4.part2.evaluation import I3DGSEvaluator, evaluate as native_evaluate
        _, receipt = validate_native(base)
        if receipt["model_sha256"] != case["model_hashes"]:
            raise ValueError("Native endpoint differs from frozen test model")
    else:
        ply, metadata, config = validate_snapshot(base, dataset, case["iteration"])
        if metadata["ply_sha256"] != case["model_hashes"]["point_cloud.ply"]:
            raise ValueError("PLY differs from frozen test model")

    # Call the existing held-out implementation; no pose, metric, or exposure
    # logic is reimplemented for the missing formal validation evidence.
    validation = case["previous_validation"]
    if case["needs_validation"]:
        if case["native"]:
            shadow = destination / "native_readonly_view"
            native_shadow(base, shadow)
            native_evaluate(prepared, shadow, "validation")
            source = shadow / "evaluation/validation"
        else:
            from p4.evaluate import evaluate
            source = destination / "validation_raw"
            evaluate(prepared, dataset, base, case["iteration"], "validation", output=source)
        # This is the same aggregation function used by p4.validation_results.
        # The CLI is also executed by the batch runner, with command evidence.
        validation = {"status": "RENDERED_AWAITING_CANONICAL_PUBLICATION", "source": str(source)}
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    manifest = load_json(prepared / "manifest.json")
    frames = {f["image_name"]: f for f in manifest["frames"]}
    registered = []
    for image in sorted(cameras.images.values(), key=lambda x: x.name):
        frame = frames[image.name]
        if frame["split"] != "train" or image.name not in case["input_names"]:
            raise ValueError("Camera outside originally attempted training set")
        camera = cameras.cameras[image.camera_id]
        if [camera.width, camera.height] != frame["processed_size"]:
            raise ValueError("Estimated training camera resolution changed")
        registered.append({"image_name": image.name, "processed_path": frame["processed_path"],
                           "processed_sha256": frame["processed_sha256"],
                           "width": camera.width, "height": camera.height,
                           "K_colmap": camera.K.tolist(), "model_w2c": image.w2c.tolist()})
    evaluator = I3DGSEvaluator(base / "model") if case["native"] else NativeEvaluator(ply, metadata, config)
    signature = {"plan_sha256": sha256(OUT / "plan.json"), "model_hashes": case["model_hashes"],
                 "script_sha256": sha256(Path(__file__)), "dataset_fingerprint": fingerprint,
                 "scene": case["scene"], "case": case_id, "metric_protocol": plan["metric_protocol"]}
    a = render_set(evaluator, prepared, registered, destination / "train_registered", signature, "registered_estimated_cameras")

    # Reference poses enter only after model loading, in this independent
    # evaluator. All-input train scores include missing registrations, with
    # one global training-side alignment and no per-frame pose correction.
    heldout_plan = prepare_evaluation(prepared, dataset, "validation")
    fit = heldout_plan["alignment"]["estimated_to_reference"]
    similarity = Sim3(fit["scale"], np.asarray(fit["rotation"]), np.asarray(fit["translation"]))
    reference, _ = load_verified_reference(prepared, manifest)
    references = {f["image_name"]: f for f in reference["frames"]}
    targets = [reference_target(frames[name], references[name], similarity) for name in case["input_names"]]
    atomic_json(destination / "training_reference_alignment.json", heldout_plan["alignment"])
    b = render_set(evaluator, prepared, targets, destination / "train_input_reference",
                   {**signature, "alignment": heldout_plan["alignment"], "reference_sha256": heldout_plan["reference_sha256"]},
                   "all_input_reference_cameras")
    completed = {"status": "complete", "id": case_id, "scene": case["scene"], "label": case["label"],
                 "model_hashes": case["model_hashes"], "selection_unchanged": True,
                 "train_registered": a["metrics"], "train_input_reference": b["metrics"],
                 "registered_frames": len(registered), "attempted_training_frames": len(targets),
                 "coverage": len(registered) / len(targets), "validation": validation,
                 "historical_loss": case["historical_loss"], "elapsed_seconds": time.monotonic() - started}
    atomic_json(destination / "complete.json", completed)
    print(case_id + " complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True)
    run(p.parse_args().case)
