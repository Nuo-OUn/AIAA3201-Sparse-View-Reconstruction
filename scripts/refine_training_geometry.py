"""Independent VGGT + SIFT-track bundle adjustment; never reads reference cameras.

The frozen candidate uses a shared, neural-initialized SIMPLE_PINHOLE camera.
It triangulates training-image matches before optimizing cameras and points.
The original neural cloud has no observation tracks and is not used for BA.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.geometry import (ColmapCamera, ColmapImage, ColmapModel, project_points,
                         read_colmap_text, write_colmap_text)
from p4.initialize import json_safe_options, select_training_images
from p4.train import validate_training_dataset


def configured_path(root, relative):
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Candidate paths must be relative paths within the project")
    return Path(root) / value


def verify_initializer(dataset, method, source_manifest, expected_frames):
    """Verify an immutable train-only initializer receipt and every source RGB."""
    manifest = load_json(dataset / "manifest.json")
    if (manifest.get("method") != method or manifest.get("diagnostic") is not False
            or manifest.get("split") != "train"
            or manifest.get("reference_pose_or_K_used") is not False
            or manifest.get("test_rgb_used_for_initialization") is not False
            or manifest.get("source_manifest_sha256") != sha256(source_manifest)):
        raise ValueError("Source must be a verified formal train-only initializer")
    if manifest.get("frames") != expected_frames:
        raise ValueError("Initializer RGB identity differs from the prepared training split")
    receipt = load_json(dataset.parent / "init_complete.json")
    if (receipt.get("status") != "complete" or receipt.get("diagnostic") is not False
            or receipt.get("dataset_manifest_sha256") != sha256(dataset / "manifest.json")):
        raise ValueError("Source initialization receipt is invalid")
    required = {f"dataset/sparse/0/{name}.txt" for name in ("cameras", "images", "points3D")}
    files = receipt.get("model_files", [])
    if {item["path"] for item in files} != required:
        raise ValueError("Source receipt must bind all three model files")
    for item in files:
        if sha256(dataset.parent / item["path"]) != item["sha256"]:
            raise ValueError("Source initialization geometry changed")
    model, fingerprint = validate_training_dataset(dataset)
    names = {item["name"] for item in expected_frames}
    if set(model.poses_by_name()) != names:
        raise ValueError("This refinement requires complete source camera coverage")
    return manifest, model, fingerprint


def inspect_database(path, names):
    """Read only SQLite metadata/keypoints; enforce exact RGB identity and no priors.

    Only a single-camera, one-image-per-frame database is supported. This keeps
    camera/rig associations explicit instead of guessing at multi-camera rigs.
    """
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Source matching database has an active transaction")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Source matching database is corrupt")
        if db.execute("SELECT COUNT(*) FROM pose_priors").fetchone()[0]:
            raise ValueError("Matching database contains pose priors")
        cameras = db.execute("SELECT camera_id,width,height FROM cameras").fetchall()
        if len(cameras) != 1:
            raise ValueError("Refinement supports exactly one source camera")
        camera_id, width, height = cameras[0]
        images = db.execute("SELECT image_id,name,camera_id FROM images ORDER BY image_id").fetchall()
        if len(images) != len(names) or {im[1] for im in images} != set(names):
            raise ValueError("Matching database names differ from the exact training set")
        if any(im[2] != camera_id for im in images):
            raise ValueError("Matching database camera association differs")
        rigs = db.execute("SELECT rig_id,ref_sensor_id,ref_sensor_type FROM rigs").fetchall()
        frames = dict(db.execute("SELECT frame_id,rig_id FROM frames").fetchall())
        data = db.execute("SELECT frame_id,data_id,sensor_id,sensor_type FROM frame_data").fetchall()
        if (len(rigs) != 1 or rigs[0][1:] != (camera_id, 0)
                or len(data) != len(images) or len(frames) != len(images)
                or set(frames) != {im[0] for im in images}
                or {(f, i, c, t) for f, i, c, t in data}
                != {(i, i, camera_id, 0) for i, _, _ in images}
                or any(rig != rigs[0][0] for rig in frames.values())):
            raise ValueError("Only trivial one-camera, one-image frames are supported")
        keypoints = {}
        for image_id, name, _ in images:
            row = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (image_id,)).fetchone()
            if row is None or row[0] < 6 or row[1] not in (2, 4, 6):
                raise ValueError(f"Insufficient or invalid SIFT features: {name}")
            points = np.frombuffer(row[2], dtype=np.float32).reshape(row[0], row[1])[:, :2].copy()
            if not np.isfinite(points).all():
                raise ValueError("Nonfinite source SIFT coordinates")
            keypoints[image_id] = points
        pairs = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15").fetchone()[0]
        if pairs < 2:
            raise ValueError("Insufficient verified training-image matches")
    return {"camera_id": camera_id, "width": width, "height": height,
            "images": images, "keypoints": keypoints, "verified_pairs": pairs}


def make_seed_model(source, database):
    """Map names to database IDs; initialize one focal from neural estimates only."""
    by_name = {im.name: im for im in source.images.values()}
    width, height, camera_id = (database[key] for key in ("width", "height", "camera_id"))
    for camera in source.cameras.values():
        if (camera.width, camera.height) != (width, height):
            raise ValueError("A shared camera requires identical source image sizes")
    f = float(np.median([source.cameras[im.camera_id].K[axis, axis]
                         for im in source.images.values() for axis in (0, 1)]))
    if not np.isfinite(f) or not 0.1 * max(width, height) < f < 10 * max(width, height):
        raise ValueError("Neural median focal length is invalid")
    k = np.array([[f, 0., width / 2], [0., f, height / 2], [0., 0., 1.]])
    model = ColmapModel(cameras={camera_id: ColmapCamera(camera_id, width, height, k)})
    for image_id, name, _ in database["images"]:
        xy = database["keypoints"][image_id]
        model.images[image_id] = ColmapImage(image_id, camera_id, name, by_name[name].w2c.copy(),
                                            xy, np.full(len(xy), -1, dtype=np.int64))
    return model, f


def write_simple_seed(path, model):
    write_colmap_text(path, model)
    camera = next(iter(model.cameras.values()))
    (path / "cameras.txt").write_text(
        "# CAMERA_ID MODEL WIDTH HEIGHT F CX CY\n"
        f"{camera.camera_id} SIMPLE_PINHOLE {camera.width} {camera.height} "
        f"{camera.K[0, 0]:.17g} {camera.K[0, 2]:.17g} {camera.K[1, 2]:.17g}\n",
        encoding="utf-8")


def reconstruction_stats(reconstruction):
    """Compute independent training-only reprojection statistics on stored tracks."""
    errors, observations = [], {}
    for image_id in sorted(reconstruction.reg_image_ids()):
        im = reconstruction.image(image_id)
        points = [point for point in im.points2D if point.has_point3D()]
        observations[im.name] = len(points)
        if not points:
            continue
        xyz = np.stack([reconstruction.point3D(point.point3D_id).xyz for point in points])
        xy, depth = project_points(xyz, im.cam_from_world().matrix(),
                                   reconstruction.camera(im.camera_id).calibration_matrix())
        if not np.isfinite(xy).all() or np.any(depth <= 0):
            raise ValueError("Bundle adjustment produced invalid or behind-camera observations")
        target = np.stack([point.xy for point in points])
        errors.extend(np.linalg.norm(xy - target, axis=1).tolist())
    if not errors:
        raise ValueError("Refinement has no triangulated training observations")
    lengths = [point.track.length() for point in reconstruction.points3D.values()]
    return {"registered_frames": reconstruction.num_reg_images(), "point_count": reconstruction.num_points3D(),
            "observation_count": len(errors), "observations_per_image": observations,
            "mean_track_length": float(np.mean(lengths)),
            "reprojection_rmse_px": float(np.sqrt(np.mean(np.square(errors)))),
            "reprojection_mean_px": float(np.mean(errors)), "reprojection_median_px": float(np.median(errors)),
            "reprojection_p95_px": float(np.quantile(errors, .95))}


def require_coverage(stats, names, minimum_observations):
    if set(stats["observations_per_image"]) != set(names):
        raise ValueError("Refinement dropped training cameras")
    if min(stats["observations_per_image"].values()) < minimum_observations:
        raise ValueError("A training camera has insufficient triangulated observations")
    if stats["point_count"] < 20:
        raise ValueError("Insufficient triangulated tracks for refinement")


def run_refinement(config_path, root=ROOT):
    config_path, root = Path(config_path), Path(root)
    config = load_json(config_path)
    if (config.get("schema_version") != 1 or config.get("method") != "vggt_ba"
            or config.get("camera_model") != "SIMPLE_PINHOLE"
            or config.get("focal_initialization") != "median_neural_fx_fy"
            or config.get("reference_pose_or_K_used") is not False):
        raise ValueError("Unsupported frozen geometry-refinement protocol")
    source = configured_path(root, config["source_dataset"])
    matching_run = configured_path(root, config["matching_run"])
    prepared = configured_path(root, config["prepared_root"])
    output = configured_path(root, config["output"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh candidate output; original and partial evidence must be preserved")
    if any(output.resolve() == path.resolve() or output.resolve() in path.resolve().parents
           or path.resolve() in output.resolve().parents for path in (source, matching_run)):
        raise ValueError("Candidate output overlaps an input")
    source_manifest, prepared_manifest, paths = select_training_images(prepared, config["scene"], False)
    frames = [{"name": path.name, "sha256": sha256(path)} for path in paths]
    manifest, source_model, source_fingerprint = verify_initializer(source, "vggt", source_manifest, frames)
    verify_initializer(matching_run / "dataset", "colmap", source_manifest, frames)
    names = [frame["name"] for frame in frames]
    database_path = matching_run / "colmap_work/database.db"
    database = inspect_database(database_path, names)
    source_db_hash = sha256(database_path)
    seed_model, initial_focal = make_seed_model(source_model, database)
    threads, max_iterations = int(config["threads"]), int(config["ba_max_iterations"])
    if not 1 <= threads <= 16 or not 1 <= max_iterations <= 200 or not 1 <= config["ba_max_seconds"] <= 600:
        raise ValueError("CPU refinement budgets are invalid")
    import pycolmap
    if pycolmap.__version__ != "3.13.0":
        raise RuntimeError("This candidate is validated only against pycolmap 3.13.0")
    pycolmap.set_random_seed(int(config["seed"]))
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    provenance = {"config_path": str(config_path), "config_sha256": sha256(config_path),
                  "script_sha256": sha256(Path(__file__)), "source_dataset": str(source),
                  "source_dataset_fingerprint": source_fingerprint,
                  "source_manifest_sha256": sha256(source / "manifest.json"),
                  "matching_database": str(database_path), "matching_database_sha256": source_db_hash,
                  "prepared_manifest_sha256": sha256(source_manifest), "pycolmap_version": pycolmap.__version__,
                  "method": "vggt_ba", "variant_of": "vggt", "seed": config["seed"],
                  "reference_pose_or_K_used": False, "test_rgb_used_for_initialization": False,
                  "camera_model": "SIMPLE_PINHOLE", "shared_camera": True,
                  "initial_focal_from_neural_median": initial_focal,
                  "initial_neural_point_cloud_used": False,
                  "matching_input": "training_RGB_SIFT_features_and_verified_pair_matches",
                  "verified_matching_pairs": database["verified_pairs"]}
    atomic_json(output / "refinement_provenance.json", provenance)
    try:
        work = output / "refinement_work"
        work.mkdir()
        copied_database = work / "database.db"
        shutil.copyfile(database_path, copied_database)
        if sha256(copied_database) != source_db_hash or sha256(database_path) != source_db_hash:
            raise ValueError("Matching database changed while creating an independent copy")
        # Only the private copy receives the neural camera prior.
        db = pycolmap.Database.open(str(copied_database))
        try:
            camera = next(iter(seed_model.cameras.values()))
            db.update_camera(pycolmap.Camera(camera_id=camera.camera_id, model="SIMPLE_PINHOLE",
                                             width=camera.width, height=camera.height,
                                             params=[initial_focal, camera.width / 2, camera.height / 2],
                                             has_prior_focal_length=False))
        finally:
            db.close()
        write_simple_seed(work / "seed", seed_model)
        reconstruction = pycolmap.Reconstruction(str(work / "seed"))
        options = pycolmap.IncrementalPipelineOptions()
        options.num_threads = threads
        options.random_seed = int(config["seed"])
        options.ba_use_gpu = False
        options.ba_global_max_num_iterations = 50
        options.ba_global_max_refinements = 2
        options.extract_colors = True
        options.triangulation.ignore_two_view_tracks = True
        t = time.perf_counter()
        reconstruction = pycolmap.triangulate_points(reconstruction, str(copied_database),
                            str(source / "images"), str(work / "triangulated"),
                            clear_points=True, options=options, refine_intrinsics=False)
        triangulation_seconds = time.perf_counter() - t
        before = reconstruction_stats(reconstruction)
        atomic_json(output / "triangulation_status.json", {"status": "complete", **before,
                    "seconds": triangulation_seconds, "camera_parameters_fixed": True})
        require_coverage(before, names, int(config["minimum_observations_per_image"]))
        # The same observation set is measured before/after BA; no score-based filtering.
        ba = pycolmap.BundleAdjustmentOptions()
        ba.refine_focal_length = True
        ba.refine_principal_point = False
        ba.refine_extra_params = False
        ba.refine_rig_from_world = True
        ba.refine_sensor_from_rig = False
        ba.use_gpu = False
        ba.loss_function_type = pycolmap.LossFunctionType.TRIVIAL
        ba.solver_options.num_threads = threads
        ba.solver_options.max_num_iterations = max_iterations
        ba.solver_options.max_solver_time_in_seconds = float(config["ba_max_seconds"])
        ba_config = pycolmap.BundleAdjustmentConfig()
        for image_id in sorted(reconstruction.reg_image_ids()):
            ba_config.add_image(image_id)
        ba_config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
        t = time.perf_counter()
        solver = pycolmap.create_default_bundle_adjuster(ba, ba_config, reconstruction).solve()
        ba_seconds = time.perf_counter() - t
        solver_data = json_safe_options(solver.todict())
        atomic_json(output / "solver_summary.json", solver_data)
        if not solver.IsSolutionUsable():
            raise RuntimeError("Ceres did not produce a usable bundle-adjustment solution")
        after = reconstruction_stats(reconstruction)
        atomic_json(output / "bundle_adjustment_status.json", {"status": "complete", **after,
                    "seconds": ba_seconds, "solver_solution_usable": True})
        require_coverage(after, names, int(config["minimum_observations_per_image"]))
        if after["observation_count"] != before["observation_count"]:
            raise RuntimeError("Bundle adjustment unexpectedly changed its observation set")
        if after["reprojection_rmse_px"] > before["reprojection_rmse_px"] + 1e-6:
            raise RuntimeError("Bundle adjustment increased its training reprojection objective")
        if sha256(database_path) != source_db_hash:
            raise RuntimeError("Source matching database was modified")
        final_native = work / "refined"
        final_native.mkdir()
        reconstruction.write_text(str(final_native))
        model = read_colmap_text(final_native)
        final_camera = next(iter(model.cameras.values()))
        if len(model.cameras) != 1 or not 0.1 * camera.width < final_camera.K[0, 0] < 10 * camera.width:
            raise ValueError("Refined shared camera is invalid")
        dataset = output / "dataset"
        (dataset / "images").mkdir(parents=True)
        for path in paths:
            shutil.copyfile(path, dataset / "images" / path.name)
        new_manifest = {**manifest, "method": "vggt_ba", "variant_of": "vggt",
                        "config_sha256": sha256(config_path), "frames": frames,
                        "registered_names": sorted(names), "registration_rate": 1.0,
                        "geometry_refinement_provenance_sha256": sha256(output / "refinement_provenance.json"),
                        "initialization_options": {"seed": config["seed"], "threads": threads,
                                                   "geometry_refinement": "shared_simple_pinhole_sift_ba_v1"}}
        atomic_json(dataset / "manifest.json", new_manifest)
        atomic_json(output / "manifest.json", new_manifest)
        write_colmap_text(dataset / "sparse/0", model)
        validate_training_dataset(dataset)
        details = {**provenance, "status": "complete", "before_ba": before, "after_ba": after,
                   "final_shared_focal": float(final_camera.K[0, 0]),
                   "triangulation_options": json_safe_options(options.todict()),
                   "bundle_adjustment_options": json_safe_options(ba.todict()),
                   "gauge": "TWO_CAMS_FROM_WORLD", "solver_summary_sha256": sha256(output / "solver_summary.json"),
                   "triangulation_seconds": triangulation_seconds, "bundle_adjustment_seconds": ba_seconds}
        atomic_json(output / "initialization_details.json", details)
        registration = {"input_frames": len(names), "registered_frames": len(names), "registration_rate": 1.0,
                        "registered_names": sorted(names), "missing_names": [], "point_count": len(model.points3D)}
        atomic_json(output / "registration.json", registration)
        atomic_json(output / "timing.json", {"unit": "seconds", "method": "vggt_ba", "status": "complete",
                    "total_wall_seconds": time.perf_counter() - started, "includes_source_neural_inference": False,
                    "timing_scope": "refinement_only; add retained source initializer time for end-to-end cost"})
        receipt = {"schema_version": 1, "status": "complete", "method": "vggt_ba", "scene": config["scene"],
                   "diagnostic": False, "independent_method_variant": True, "dataset": str(dataset),
                   **registration, "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
                   "initialization_details_sha256": sha256(output / "initialization_details.json"),
                   "model_files": [{"path": f"dataset/sparse/0/{name}.txt",
                                    "sha256": sha256(dataset / "sparse/0" / f"{name}.txt")}
                                   for name in ("cameras", "images", "points3D")]}
        atomic_json(output / "init_complete.json", receipt)
        return receipt
    except Exception as exc:
        atomic_json(output / "init_failed.json", {"status": "failed", "type": type(exc).__name__,
                    "message": str(exc), "traceback": traceback.format_exc(),
                    "total_wall_seconds": time.perf_counter() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/refine_vggt_ba.json")
    args = parser.parse_args()
    result = run_refinement(args.config)
    print(f"Independent VGGT+BA candidate complete: {result['registered_frames']} frames, "
          f"{result['point_count']} triangulated tracks")


if __name__ == "__main__":
    main()
