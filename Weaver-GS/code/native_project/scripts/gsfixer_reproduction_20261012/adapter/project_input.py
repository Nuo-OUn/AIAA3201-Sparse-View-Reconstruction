"""Keep the frozen sparse initializer; change only its dataset interface.

The author COLMAP loader selects points through feature-observation tracks.
i3dgs leaf centres have no such tracks. Inventing observations would manufacture
evidence, so this adapter keeps the already frozen sparse cloud explicitly.
The training directory contains registered training RGB only. Held-out cameras,
RGB and reference poses are used only by the separate evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_once(path, value):
    """Identical restarts are safe; a changed input requires a new run directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != value:
            raise FileExistsError(f"Refuse to replace different evidence: {path}")
        return
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def validate_membership(spec):
    names = spec["registered_training_names"]
    if len(names) != len(set(names)) or len(names) < 3:
        raise ValueError("Need distinct registered training cameras")
    if any(Path(n).name != n or "\\" in n for n in names):
        raise ValueError("Only flat image names are allowed")
    if not set(names).issubset(spec["sparse_input_names"]):
        raise ValueError("Registered cameras exceed the frozen sparse inputs")
    blocked = set(spec["test_names"]) | set(spec["validation_names"])
    if set(spec["sparse_input_names"]) & blocked:
        raise ValueError("Held-out filename in sparse initialization inputs")
    if set(spec["test_names"]) & set(spec["validation_names"]):
        raise ValueError("Validation/test names overlap")


def prepare_project(scene, plan, output, source_override=None):
    """Copy only the locked registered images and the unchanged sparse model."""
    from p4.geometry import read_colmap_text

    spec = read_json(plan)[scene]
    validate_membership(spec)
    source = Path(source_override or spec["dataset"])
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new isolated dataset directory")
    source_manifest = read_json(source / "manifest.json")
    if source_manifest["protocol_hash"] != spec["dataset_protocol_hash"]:
        raise ValueError("Frozen sparse dataset protocol changed")
    frozen_fingerprint = None
    if spec.get("old_R0_checkpoint"):
        # R0 is provenance only, never used as a native model checkpoint. Its
        # saved dataset fingerprint also protects every original camera/point.
        from p4.train import validate_training_dataset
        old_protocol_path = Path(spec["old_R0_checkpoint"]).parent.parent / "training_protocol.json"
        old_protocol = read_json(old_protocol_path)
        _, frozen_fingerprint = validate_training_dataset(source)
        if frozen_fingerprint != old_protocol["dataset_fingerprint"]:
            raise ValueError("Sparse geometry/cameras/RGB differ from the frozen R0 inputs")
        if digest(source / "manifest.json") != old_protocol["dataset_manifest_sha256"]:
            raise ValueError("Sparse source manifest differs from the frozen R0 receipt")
    model = read_colmap_text(source / "sparse/0")
    names = sorted(model.poses_by_name())
    if names != sorted(spec["registered_training_names"]):
        raise ValueError("Actual registered cameras differ from approved inputs")
    if len(model.points3D) != spec["initialization_points"]:
        raise ValueError("Frozen initialization point count changed")
    expected = {r["name"]: r for r in spec["input_images"]}
    records = []
    by_name = {im.name: im for im in model.images.values()}
    for name in names:
        image_path = source / "images" / name
        row = expected[name]
        if digest(image_path) != row["sha256"]:
            raise ValueError(f"Training image hash changed: {name}")
        with Image.open(image_path) as image:
            cam = model.cameras[by_name[name].camera_id]
            if image.mode != "RGB" or list(image.size) != row["size"]:
                raise ValueError(f"RGB mode/dimensions changed: {name}")
            if image.size != (cam.width, cam.height):
                raise ValueError(f"Camera/RGB dimensions disagree: {name}")
        records.append(row)
    files = {f"sparse/0/{name}": digest(source / "sparse/0" / name)
             for name in ("cameras.txt", "images.txt", "points3D.txt")}
    output.mkdir(parents=True)
    (output / "images").mkdir()
    (output / "sparse/0").mkdir(parents=True)
    for name in names:
        shutil.copyfile(source / "images" / name, output / "images" / name)
    for rel in files:
        shutil.copyfile(source / rel, output / rel)
    # Preserve the original attempted-input count for registration-rate reporting.
    manifest = dict(source_manifest)
    manifest.update(frames=records, input_names=spec["sparse_input_names"],
                    train_names=names, adaptation="gsfixer_frozen_sparse_bridge_v1")
    save_once(output / "manifest.json", manifest)
    receipt = {
        "schema_version": 1, "scene": scene, "kind": "project_sparse_i3dgs_v1",
        "source": str(source), "source_manifest_sha256": digest(source / "manifest.json"),
        "frozen_R0_input_fingerprint_verified": frozen_fingerprint,
        "input_plan_sha256": digest(plan), "registered_training_names": names,
        "initialization_input_names": spec["sparse_input_names"],
        "registered_count": len(names), "attempted_count": len(spec["sparse_input_names"]),
        "initialization_points": len(model.points3D), "files_sha256": files,
        "images": records, "pose_source": spec["pose_source"],
        "geometry_source": spec["geometry_source"], "reference_poses_used": False,
        "held_out_rgb_access": False, "resize": "none", "crop": "none",
        "data_factor": 1, "pixel_coordinates": "colmap_first_center_0.5",
        "point_filter": "keep_frozen_sparse_cloud_no_observation_tracks_invented",
        "normalization": "native_similarity_from_cameras_then_align_principle_axes",
        "evaluation": "separate_process_reference_alignment_training_cameras_only",
    }
    save_once(output / "adapter_input.json", receipt)
    return receipt


def transform_camera_independent(w2c, transform):
    """Apply a positive Sim(3) independently of the author's camera transform."""
    w2c = np.asarray(w2c, dtype=np.float64)
    t = np.asarray(transform, dtype=np.float64)
    scale = np.cbrt(np.linalg.det(t[:3, :3]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite proper positive-scale similarity")
    rotation = t[:3, :3] / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8):
        raise ValueError("Normalization must not shear camera coordinates")
    c2w_rotation = w2c[:3, :3].T
    center = -c2w_rotation @ w2c[:3, 3]
    new_center = t[:3, :3] @ center + t[:3, 3]
    new_rotation = rotation @ c2w_rotation
    result = np.eye(4)
    result[:3, :3] = new_rotation.T
    result[:3, 3] = -new_rotation.T @ new_center
    return result


class ProjectParser:
    """Native Scene parser fields backed by a strictly train-only text model."""
    receipt_path = None

    def __init__(self, data_dir, factor=1, normalize=True, test_every=8):
        from p4.geometry import read_colmap_text
        from datasets.normalize import (similarity_from_cameras, transform_cameras,
                                        transform_points, align_principle_axes)
        self.data_dir = str(data_dir)
        self.factor, self.normalize, self.test_every = factor, normalize, test_every
        if factor != 1 or not normalize:
            raise ValueError("Project adapter fixes native normalization and no further resize")
        root = Path(data_dir)
        self.receipt = receipt = read_json(root / "adapter_input.json")
        if receipt["kind"] != "project_sparse_i3dgs_v1":
            raise ValueError("Wrong dataset adapter kind")
        for rel, expected in receipt["files_sha256"].items():
            if digest(root / rel) != expected:
                raise ValueError(f"Frozen sparse model changed: {rel}")
        self.image_names = receipt["registered_training_names"]
        if sorted(x.name for x in (root / "images").iterdir()) != sorted(self.image_names):
            raise ValueError("Dataset contains an extra/unregistered/held-out image")
        self.image_paths = [str(root / "images" / n) for n in self.image_names]
        expected_images = {r["name"]: r for r in receipt["images"]}
        for name, path in zip(self.image_names, self.image_paths):
            if digest(path) != expected_images[name]["sha256"]:
                raise ValueError(f"Training image changed: {name}")
        model = read_colmap_text(root / "sparse/0")
        by_name = {im.name: im for im in model.images.values()}
        if sorted(by_name) != sorted(self.image_names):
            raise ValueError("Sparse model membership changed")
        self.camera_ids = [by_name[n].camera_id for n in self.image_names]
        self.Ks_dict = {i: c.K.copy() for i, c in model.cameras.items()}
        self.imsize_dict = {i: (c.width, c.height) for i, c in model.cameras.items()}
        self.params_dict = {i: np.empty(0) for i in model.cameras}
        self.mask_dict = {i: None for i in model.cameras}
        self.point_indices = {}  # There are intentionally no SfM observations.
        self.mapx_dict, self.mapy_dict, self.roi_undist_dict = {}, {}, {}
        self.extconf = {"spiral_radius_scale": 1.0, "no_factor_suffix": False}
        self.bounds = np.array([0.01, 1.0])
        points = list(model.points3D.values())
        self.points = np.asarray([p.xyz for p in points], dtype=np.float32)
        self.points_rgb = np.asarray([p.rgb for p in points], dtype=np.uint8)
        self.points_err = np.asarray([p.error for p in points], dtype=np.float32)
        if len(points) != receipt["initialization_points"] or not np.isfinite(self.points).all():
            raise ValueError("Invalid frozen sparse pointcloud")
        raw_w2cs = np.stack([by_name[n].w2c for n in self.image_names])
        self.camtoworlds = np.linalg.inv(raw_w2cs)
        t1 = similarity_from_cameras(self.camtoworlds)
        self.camtoworlds = transform_cameras(t1, self.camtoworlds)
        self.points = transform_points(t1, self.points)
        t2 = align_principle_axes(self.points)
        self.camtoworlds = transform_cameras(t2, self.camtoworlds)
        self.points = transform_points(t2, self.points)
        self.transform = t2 @ t1
        independent = np.stack([transform_camera_independent(w, self.transform) for w in raw_w2cs])
        max_error = float(np.max(np.abs(independent - np.linalg.inv(self.camtoworlds))))
        if not np.isfinite(self.points).all() or max_error > 1e-8:
            raise ValueError("Native normalization failed independent Sim(3) check")
        centers = self.camtoworlds[:, :3, 3]
        self.scene_scale = float(np.max(np.linalg.norm(centers - centers.mean(0), axis=1)))
        if not np.isfinite(self.scene_scale) or self.scene_scale <= 0:
            raise ValueError("Degenerate camera extent")
        self.normalization_receipt = {
            "schema_version": 1, "dataset_receipt_sha256": digest(root / "adapter_input.json"),
            "estimated_world_to_normalized_world": self.transform.tolist(),
            "normalized_world_to_estimated_world": np.linalg.inv(self.transform).tolist(),
            "training_names": self.image_names, "points_retained": len(self.points),
            "source_w2cs": raw_w2cs.tolist(), "normalized_c2ws": self.camtoworlds.tolist(),
            "independent_camera_transform_max_abs_error": max_error,
            "reference_poses_used": False, "held_out_rgb_access": False,
            "native_normalization": "similarity_from_cameras + align_principle_axes",
        }
        if self.receipt_path:
            save_once(self.receipt_path, self.normalization_receipt)

    def filter_points(self, *unused):
        raise RuntimeError("Observation filtering/crop is not defined for frozen i3dgs leaf points")

    filter_points_sparse = filter_points


class ProjectDataset:
    """Exactly registered training images; native in-training valset stays empty."""
    def __init__(self, args, parser, split="train", patch_size=None, load_depths=False, sparse_view=0):
        import torch
        from utils.camera_utils import CameraInfo
        if patch_size:
            raise ValueError("Project adaptation does not authorize additional image crops")
        if split not in ("train", "val"):
            raise ValueError("Held-out datasets belong only in the independent evaluator")
        if sparse_view != len(parser.image_names):
            raise ValueError("sparse_view must equal the frozen registered-camera count")
        self.args, self.parser, self.split = args, parser, split
        self.patch_size, self.load_depths = [], load_depths
        self.indices = np.arange(len(parser.image_names)) if split == "train" else np.empty(0, dtype=int)
        self.data_list = []
        for index in self.indices:
            name, path = parser.image_names[index], parser.image_paths[index]
            with Image.open(path) as image:
                pixels = np.asarray(image).copy()
                if image.mode != "RGB":
                    raise ValueError("Training RGB mode changed")
            h, w = pixels.shape[:2]
            cid = parser.camera_ids[index]
            if (w, h) != parser.imsize_dict[cid]:
                raise ValueError("Camera intrinsics and RGB dimensions differ")
            info = CameraInfo(int(index), int(index), parser.Ks_dict[cid].copy(),
                              np.linalg.inv(parser.camtoworlds[index]), name, path, w, h)
            self.data_list.append({"cam_info": info, "image": torch.from_numpy(pixels) / 255.0,
                                   "image_name": name})

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.data_list[index]


def configure(native, args):
    """Runtime hook; patch only dataset interfaces before native Scene creation."""
    import datasets
    receipt = read_json(Path(args.dataset.data_dir) / "adapter_input.json")
    if args.dataset.data_factor != 1 or args.dataset.init_type != "sfm":
        raise ValueError("Project protocol needs unchanged processed RGB and frozen sparse cloud")
    if args.outpaint_type != "sparse" or args.dataset.patch_size:
        raise ValueError("Project protocol uses sparse outpaint without additional training crop")
    if args.dataset.sparse_view != receipt["registered_count"]:
        raise ValueError("Runtime registered-camera count differs from frozen data")
    ProjectParser.receipt_path = Path(args.model.model_path) / "adapter_normalization.json"
    datasets.Parser, datasets.Dataset = ProjectParser, ProjectDataset
    return {"adapter": __name__, "adapter_sha256": digest(__file__),
            "dataset_receipt_sha256": digest(Path(args.dataset.data_dir) / "adapter_input.json"),
            "normalization_receipt": str(ProjectParser.receipt_path),
            "points_policy": receipt["point_filter"], "training_only": True,
            "native_validation_empty": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    result = prepare_project(args.scene, args.plan, args.output, args.source)
    print(json.dumps({k: result[k] for k in ("scene", "registered_count", "attempted_count", "initialization_points")}))


if __name__ == "__main__":
    main()
