"""Read-only native COLMAP/export/registration/alignment foundation audit.

Only new audit evidence and temporary database copies are written. No fitting
uses test RGB, test scores or test cameras. No mapping/BA is rerun.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs/baseline_foundation_20261007/colmap"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in
            (Path(__file__), ROOT / "p4/geometry.py", ROOT / "p4/initialize.py", ROOT / "p4/evaluate.py")}


def prepare():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Retain existing evidence; output must be new")
    save(OUT / "criteria.json", {
        "declared_before_measurement": True, "source_sha256": sources(), "pycolmap_version": "3.13.0",
        "float64_roundtrip_scaled_tolerance": 2048 * np.finfo(np.float64).eps,
        "independent_projection_scaled_tolerance": 4096 * np.finfo(np.float64).eps,
        "alignment_relative_base_tolerance": 4096 * np.finfo(np.float64).eps,
        "alignment_tolerance_condition_scaling": "multiply by max(1, largest/second singular value of centered source and target trajectories)",
        "rationale": "17-digit export, float64 quaternion/eigendecomposition and reductions; epsilon-scaled numerical agreement, not a model-quality cutoff",
        "integer_id_colour_track_gate": "exact",
        "model_selection": "max registered count, then max 3D points; identify disk component by content, not returned mapping key",
        "alignment": "Independent SVD Umeyama on exact common TRAIN names; existing verified convention only; no alternative fit selected by heldout score",
        "geometry_quality": "focal ratios, reprojection, reference pose discrepancies and trajectory conditioning are descriptive; never use a low reprojection value alone to certify camera accuracy",
        "sqlite": "Copy frozen DB+WAL into disposable audit temp dir, open copy mode=ro and query_only; hash original DB+WAL before/after, never open originals in SQLite",
        "reference_poses_usage": "independent evaluator only; no training, initialization or model modification",
        "scope": "three existing COLMAP initializations; no GPU, no BA, no download"})


def pose(image):
    value = np.eye(4)
    value[:3] = image.cam_from_world().matrix()
    return value


def scaled_delta(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Array shapes differ")
    return 0.0 if not a.size else float(np.max(np.abs(a-b)) / max(1.0, float(np.max(np.abs(b)))))


def compare_native(a, b):
    result = {"camera_ids_equal": set(a.cameras) == set(b.cameras), "image_ids_equal": set(a.images) == set(b.images),
              "point_ids_equal": set(a.points3D) == set(b.points3D), "names_ids_dimensions_equal": True,
              "colour_tracks_ids_exact": True, "max_scaled_delta": 0.0}
    if not all(result[k] for k in ("camera_ids_equal", "image_ids_equal", "point_ids_equal")):
        return result
    for key, camera in a.cameras.items():
        other = b.cameras[key]
        result["names_ids_dimensions_equal"] &= (camera.model_name == other.model_name and camera.width == other.width and camera.height == other.height)
        result["max_scaled_delta"] = max(result["max_scaled_delta"], scaled_delta(camera.params, other.params))
    for key, image in a.images.items():
        other = b.images[key]
        result["names_ids_dimensions_equal"] &= (image.name == other.name and image.camera_id == other.camera_id)
        result["max_scaled_delta"] = max(result["max_scaled_delta"], scaled_delta(pose(image), pose(other)),
                                          scaled_delta(image.projection_center(), other.projection_center()))
        ap, bp = image.points2D, other.points2D
        result["colour_tracks_ids_exact"] &= [p.point3D_id for p in ap] == [p.point3D_id for p in bp]
        result["max_scaled_delta"] = max(result["max_scaled_delta"], scaled_delta([p.xy for p in ap], [p.xy for p in bp]))
    for key, point in a.points3D.items():
        other = b.points3D[key]
        result["max_scaled_delta"] = max(result["max_scaled_delta"], scaled_delta(point.xyz, other.xyz), scaled_delta(point.error, other.error))
        result["colour_tracks_ids_exact"] &= bool(np.array_equal(point.color, other.color)) and sorted((t.image_id, t.point2D_idx) for t in point.track.elements) == sorted((t.image_id, t.point2D_idx) for t in other.track.elements)
    return result


def database_snapshot(database, expected_names):
    files = [p for p in (database, Path(str(database)+"-wal")) if p.exists()]
    original = {p.name: sha(p) for p in files}
    with tempfile.TemporaryDirectory(prefix="sqlite_readonly_", dir=OUT) as temp:
        copied = Path(temp) / "database.db"
        for path in files:
            shutil.copyfile(path, Path(temp) / path.name)
        connection = sqlite3.connect(copied.as_uri()+"?mode=ro", uri=True)
        try:
            connection.execute("PRAGMA query_only=ON")
            images = connection.execute("SELECT image_id,name,camera_id FROM images ORDER BY name").fetchall()
            geometry = connection.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>0").fetchall()
            counts = {name: connection.execute("SELECT COUNT(*) FROM "+name).fetchone()[0]
                      for name in ("cameras", "images", "keypoints", "descriptors", "matches", "two_view_geometries")}
        finally:
            connection.close()
    after = {p.name: sha(p) for p in files}
    if original != after:
        raise RuntimeError("Original database changed during read-only snapshot audit")
    parent = {row[0]: row[0] for row in images}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for pair, count in geometry:
        right = pair % 2147483647
        left = (pair-right) // 2147483647
        if left in parent and right in parent:
            parent[find(left)] = find(right)
    groups = {}
    for key in parent:
        groups[find(key)] = groups.get(find(key), 0) + 1
    return {"source_sha256": original, "sources_unchanged": True, "query_only": True,
            "input_names_exact": [row[1] for row in images] == sorted(expected_names),
            "table_counts": counts, "verified_nonempty_pairs": len(geometry),
            "verified_match_graph_component_sizes": sorted(groups.values(), reverse=True)}


def independent_alignment(model, prepared, attempted, stored):
    manifest, reference = read(prepared / "manifest.json"), read(prepared / "eval_reference.json")
    if sha(prepared / "eval_reference.json") != manifest["eval_reference_sha256"]:
        raise ValueError("Frozen reference metadata changed")
    train = {r["image_name"] for r in manifest["frames"] if r["split"] == "train"}
    refs = {r["image_name"]: r for r in reference["frames"] if r["split"] == "train"}
    if not set(attempted).issubset(train):
        raise ValueError("Attempted names include heldout/reference-only input")
    convention, receipt_sha = "c2w", None
    if not reference.get("pose_convention_verified", False):
        receipt = read(prepared / "reference_verification.json")
        receipt_sha = sha(prepared / "reference_verification.json")
        if not receipt["verified"] or not receipt["train_rgb_only"] or receipt["reference_sha256"] != sha(prepared / "eval_reference.json"):
            raise ValueError("Reference convention must have existing training-only verified provenance")
        if any(not set(p["names"]).issubset(train) for p in receipt["evidence"]):
            raise ValueError("Convention evidence includes heldout frames")
        convention = receipt["selected_convention"]
    names = sorted(im.name for im in model.images.values())
    native = {im.name: im for im in model.images.values()}
    target_poses = []
    for name in names:
        frame = refs[name]
        c2w = np.asarray(frame.get("c2w", frame.get("candidate_c2w_unverified")), dtype=float)
        if "c2w" not in frame and convention == "w2c":
            c2w = np.linalg.inv(c2w)
        target_poses.append(c2w)
    target_poses = np.stack(target_poses)
    source = np.stack([native[n].projection_center() for n in names])
    target = target_poses[:, :3, 3]
    x, y = source-source.mean(0), target-target.mean(0)
    sx, sy = np.linalg.svd(x, compute_uv=False), np.linalg.svd(y, compute_uv=False)
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("Training trajectory has fewer than two independent directions")
    # Independent row-vector covariance, opposite convention from project fit_sim3.
    u, singular, vt = np.linalg.svd(x.T @ y)
    d = np.eye(3)
    d[-1, -1] = 1 if np.linalg.det(vt.T @ u.T) >= 0 else -1
    rotation = vt.T @ d @ u.T
    scale = float(np.sum(singular*np.diag(d))/np.sum(x*x))
    translation = target.mean(0) - scale*rotation@source.mean(0)
    aligned = source @ rotation.T * scale + translation
    errors = np.linalg.norm(aligned-target, axis=1)
    estimated_c2w_rot = np.stack([pose(native[n])[:3,:3].T for n in names])
    aligned_rot = rotation[None] @ estimated_c2w_rot
    relative_rot = aligned_rot @ np.transpose(target_poses[:,:3,:3], (0,2,1))
    angles = np.degrees(np.arccos(np.clip((np.trace(relative_rot,axis1=1,axis2=2)-1)/2,-1,1)))
    recorded = stored["estimated_to_reference"]
    return {"fit_names": names, "fit_names_match_stored": names == stored["fit_image_names"],
            "train_only": set(names).issubset(train), "test_scores_used": False,
            "reference_sha256": sha(prepared / "eval_reference.json"), "convention_receipt_sha256": receipt_sha,
            "scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
            "stored_transform_max_scaled_delta": max(scaled_delta(scale,recorded["scale"]),scaled_delta(rotation,recorded["rotation"]),scaled_delta(translation,recorded["translation"])),
            "source_singular_values": sx.tolist(), "target_singular_values": sy.tolist(),
            "source_rank": int(np.linalg.matrix_rank(x)), "target_rank": int(np.linalg.matrix_rank(y)),
            "conditioning_factor": float(max(1,sx[0]/sx[1],sy[0]/sy[1])),
            "source_minor_major_ratios": (sx[1:]/sx[0]).tolist(), "target_minor_major_ratios": (sy[1:]/sy[0]).tolist(),
            "ate_rmse": float(np.sqrt(np.mean(errors**2))), "rotation_mean_deg": float(angles.mean()),
            "rotation_median_deg": float(np.median(angles)), "registered_over_attempted": len(names)/len(attempted),
            "interpretation": "Reference disagreement is a measured discrepancy, not by itself an implementation bug or proof that either trajectory is correct"}


def scene_checks(scene, criteria, pycolmap):
    base = ROOT / "runs/part1" / scene / "colmap"
    work = base / "colmap_work"
    details, registration = read(base / "initialization_details.json"), read(base / "registration.json")
    manifest = read(base / "dataset/manifest.json")
    attempted = manifest.get("input_names", manifest.get("requested_names", manifest.get("train_names", [f["name"] for f in manifest["frames"]])))
    components = {p.name: pycolmap.Reconstruction(p) for p in sorted((work / "models").iterdir()) if p.is_dir()}
    selected = pycolmap.Reconstruction(work / "selected_text")
    exported = pycolmap.Reconstruction(base / "dataset/sparse/0")
    matched = [key for key, model in components.items() if set(model.images) == set(selected.images) and set(model.points3D) == set(selected.points3D)]
    if len(matched) != 1:
        raise ValueError("Disk component cannot be uniquely identified by image/point IDs")
    disk_id, native = matched[0], components[matched[0]]
    comparisons = {"native_to_selected_text": compare_native(native, selected), "selected_to_project_export": compare_native(selected, exported)}
    from p4.geometry import read_colmap_text
    project = read_colmap_text(base / "dataset/sparse/0")
    parser_delta = 0.0
    parser_discrete_equal = True
    for key, image in exported.images.items():
        parsed = project.images[key]
        parser_discrete_equal &= parsed.name == image.name and parsed.camera_id == image.camera_id
        parser_discrete_equal &= parsed.point3D_ids.tolist() == [int(p.point3D_id) if p.has_point3D() else -1 for p in image.points2D]
        parser_delta = max(parser_delta, scaled_delta(parsed.w2c, pose(image)),
                           scaled_delta(parsed.xys, [p.xy for p in image.points2D]),
                           scaled_delta(project.cameras[image.camera_id].K, exported.cameras[image.camera_id].calibration_matrix()))
    for key, point in exported.points3D.items():
        parsed = project.points3D[key]
        parser_delta = max(parser_delta, scaled_delta(parsed.xyz, point.xyz), scaled_delta(parsed.error, point.error))
        parser_discrete_equal &= bool(np.array_equal(parsed.rgb, point.color)) and sorted(map(tuple,parsed.track.tolist())) == sorted((t.image_id,t.point2D_idx) for t in point.track.elements)
    errors, point_errors, projection_delta = [], [], 0.0
    for image in native.images.values():
        observations = [p for p in image.points2D if p.has_point3D()]
        if not observations:
            continue
        xyz = np.stack([native.points3D[p.point3D_id].xyz for p in observations])
        xy = np.stack([p.xy for p in observations])
        camera = native.cameras[image.camera_id]
        mat = pose(image)
        cam = xyz @ mat[:3,:3].T + mat[:3,3]
        k = camera.calibration_matrix()
        manual = cam[:,:2]/cam[:,2:3]*np.array([k[0,0],k[1,1]]) + np.array([k[0,2],k[1,2]])
        official = camera.img_from_cam(cam)
        projection_delta = max(projection_delta, scaled_delta(manual,official))
        errors.extend(np.linalg.norm(manual-xy,axis=1).tolist())
    for point in native.points3D.values():
        point_errors.append(point.error)
    alignment = independent_alignment(native, ROOT / "data/prepared" / scene, attempted,
                                     read(base / "gs/evaluation/test/iteration_30000/alignment.json"))
    db = database_snapshot(work / "database.db", attempted)
    best_size = max((m.num_reg_images(),m.num_points3D()) for m in components.values())
    gates = {"native_component_selection": (native.num_reg_images(),native.num_points3D()) == best_size,
             "native_selected_export_agree": all(all(v for k,v in c.items() if k != "max_scaled_delta") and c["max_scaled_delta"] <= criteria["float64_roundtrip_scaled_tolerance"] for c in comparisons.values()),
             "project_parser_agrees": parser_discrete_equal and parser_delta <= criteria["float64_roundtrip_scaled_tolerance"],
             "manual_projection_agrees": projection_delta <= criteria["independent_projection_scaled_tolerance"],
             "train_database_only": db["input_names_exact"], "database_sources_unchanged": db["sources_unchanged"],
             "registration_receipt_agrees": sorted(im.name for im in native.images.values()) == registration["registered_names"],
             "training_alignment_agrees": alignment["fit_names_match_stored"] and alignment["train_only"] and alignment["stored_transform_max_scaled_delta"] <= criteria["alignment_relative_base_tolerance"]*alignment["conditioning_factor"]}
    report = {"scene": scene, "status": "PASS" if all(gates.values()) else "FAIL", "gates": gates,
       "components": {key:{"registered_images":m.num_reg_images(),"points3D":m.num_points3D(),"mean_reprojection_error":m.compute_mean_reprojection_error()} for key,m in components.items()},
       "returned_mapping_key": details["selected_model_id"], "content_matched_disk_component": disk_id,
       "mapping_key_is_not_disk_folder_id": details["selected_model_id"] != disk_id,
       "comparisons": comparisons, "project_parser_max_scaled_delta": parser_delta,
       "manual_projection_max_scaled_delta": projection_delta, "database": db, "alignment": alignment,
       "registration": {"attempted":len(attempted),"registered":native.num_reg_images(),"missing":sorted(set(attempted)-{im.name for im in native.images.values()})},
       "cameras": [{"camera_id":key,"model":cam.model_name,"width":cam.width,"height":cam.height,"params":cam.params.tolist(),"fx_fy_ratio":float(cam.params[0]/cam.params[1])} for key,cam in native.cameras.items()],
       "reprojection": {"observations":len(errors),"mean_all_observations":float(np.mean(errors)),"median_all_observations":float(np.median(errors)),"p95_all_observations":float(np.quantile(errors,.95)),"mean_stored_point_error":float(np.mean(point_errors)),"native_mean_point_error":native.compute_mean_reprojection_error(),"aggregation_note":"COLMAP mean point error is not observation-weighted mean"},
       "source_sha256": {str(p.relative_to(ROOT)):sha(p) for p in [base/"initialization_details.json",base/"registration.json",base/"dataset/manifest.json",*sorted((work/"selected_text").glob("*.txt")),*sorted((base/"dataset/sparse/0").glob("*.txt"))]},
       "limitations": ["No public benchmark reproduction", "Small internal reprojection error does not establish agreement with reference cameras", "Existing convention verification is provenance, not rerun or reselected using metrics"]}
    save(OUT / (scene+".json"), report)
    return {"scene":scene,"status":report["status"],"gates":gates,"registration":report["registration"],"reprojection":report["reprojection"],"alignment_delta":alignment["stored_transform_max_scaled_delta"],"rotation_mean_deg":alignment["rotation_mean_deg"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("prepare","run"),required=True)
    args=parser.parse_args()
    if args.mode == "prepare":
        prepare(); print("PREPARED"); return
    criteria=read(OUT/"criteria.json")
    if criteria["source_sha256"] != sources():
        raise ValueError("Source changed after criteria registration")
    import pycolmap
    if pycolmap.__version__ != criteria["pycolmap_version"]:
        raise ValueError("Expected pinned pycolmap 3.13.0")
    result=[scene_checks(s,criteria,pycolmap) for s in SCENES]
    save(OUT/"summary.json",{"status":"PASS" if all(r["status"]=="PASS" for r in result) else "FAIL", "scenes":result,"criteria_sha256":sha(OUT/"criteria.json")})
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
