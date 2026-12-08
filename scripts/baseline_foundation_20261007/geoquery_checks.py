"""Pinned GeoQuery interface/geometry checks, not an official gsplat benchmark.

Uses one already saved R1 input per scene. The real project generate_round,
native GeoQuery.sample, and independently assembled forward inputs are checked
with identical seeds/model bytes. No external assets are downloaded.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / "runs/baseline_foundation_20261007/geoquery"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare():
    import numpy as np
    import torch
    source = ROOT / "vendor/geoquery/src/geometry_utils.py"
    parsed = ast.parse(source.read_text())
    function = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == "backproject_depth")
    env = {"torch": torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), env)
    criteria = {
        "scope": "pinned official inference API on fixed project inputs; no official benchmark or gsplat training equivalence",
        "official_backproject_pixel_frame_atol": 2e-5,
        "world_depth_simultaneous_scale_projection_atol": 2e-5,
        "project_vs_native_output_max_uint8": 1,
        "project_vs_native_output_mean_uint8": .001,
        "native_vs_manual_forward_max_uint8": 1,
        "native_vs_manual_forward_mean_uint8": .001,
        "valid_depth": "official sample valid mask is depth>0; zero stays invalid; current GS low-alpha pixels are not relabeled accurate depth",
        "fixed_seed": "2026 + round1*10000 + first_query_index0 = 12026",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [ROOT / "p4/part3/views.py", ROOT / "p4/part3/__init__.py", source, ROOT / "vendor/geoquery/src/model.py", ROOT / "vendor/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py"]},
    }
    save(BASE / "criteria.json", criteria)
    rows = []
    for scene in SCENES:
        folder = ROOT / "runs/part3" / scene / "seed2026/C1/R1/rendering"
        manifest = read(folder / "rendered.json")
        view = manifest["views"][0]
        ref = view["reference_views"][0 if view["fraction"] <= .5 else 1]
        depth = np.load(folder / (ref["prefix"] + "_depth.npy"), allow_pickle=False)
        alpha = np.load(folder / (ref["prefix"] + "_alpha.npy"), allow_pickle=False)
        k = np.asarray(view["K"], np.float32)
        integer_k = k.copy(); integer_k[:2, 2] -= .5
        native = env["backproject_depth"](torch.from_numpy(depth)[None, None], torch.from_numpy(integer_k)[None])[0].permute(1, 2, 0).numpy()
        yy, xx = np.indices(depth.shape, dtype=np.float64)
        boundary_pixels = np.stack([xx + .5, yy + .5, np.ones_like(xx)], -1)
        expected = (boundary_pixels @ np.linalg.inv(k.astype(float)).T) * depth[..., None]
        valid = depth > 0
        reference_pose = np.linalg.inv(np.asarray(ref["w2c"], float))
        target_pose = np.linalg.inv(np.asarray(view["w2c"], float))
        # Scale both camera translations and depth together; projection must be unchanged.
        points = expected @ reference_pose[:3, :3].T + reference_pose[:3, 3]
        target_w2c = np.linalg.inv(target_pose)
        camera = points @ target_w2c[:3, :3].T + target_w2c[:3, 3]
        factor = 3.7
        camera_scaled = (points * factor) @ target_w2c[:3, :3].T + target_w2c[:3, 3] * factor
        safe = valid & (camera[..., 2] > 1e-5)
        projected = camera @ integer_k.T; projected_scaled = camera_scaled @ integer_k.T
        error = np.max(np.abs(projected[safe, :2] / projected[safe, 2:] - projected_scaled[safe, :2] / projected_scaled[safe, 2:]))
        rows.append({"scene": scene, "query_id": view["id"], "reference": ref["name"],
                     "width": view["width"], "height": view["height"], "size_divisible_by_8": view["width"] % 8 == view["height"] % 8 == 0,
                     "depth_sha256": sha(folder / (ref["prefix"] + "_depth.npy")),
                     "depth_all_finite": bool(np.isfinite(depth).all()), "depth_negative_count": int((depth < 0).sum()),
                     "valid_depth_fraction": float(valid.mean()), "positive_depth_low_alpha_fraction": float((valid & (alpha < .5)).mean()),
                     "depth_proxy_not_accuracy_proof": True,
                     "official_backprojection_max_abs": float(np.max(np.abs(native - expected))),
                     "world_depth_scale_projection_max_abs": float(error),
                     "same_geometry_coordinate_units": "depth and estimated camera translations share scene reconstruction units, not assumed metres",
                     "K_boundary_to_integer_center": integer_k.tolist(), "w2c_to_c2w_method": "independent numpy.linalg.inv"})
    vendor = ROOT / "vendor/geoquery"
    payloads = [{"path": str(p.relative_to(vendor)), "bytes": p.stat().st_size} for p in vendor.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".npy", ".pfm", ".pt") and ".git" not in p.parts]
    reference = {"native_repository_commit": "8439c4ffdf87783c9dbc29329c72df77ab13e01d", "provided_payloads": payloads,
                 "official_example_bundled_scene": False, "official_example_bundled_numeric_expected_output": False,
                 "official_example_prerequisites": ["External sparse scene", "Initial gsplat checkpoint", "Precomputed reference depth maps", "Compatible gsplat environment"],
                 "downloaded": False, "new_required_download_bytes": "UNVERIFIED; no self-contained official reference pack is linked in pinned README",
                 "single_change_evidence_plan": [
                     {"axis": "inference_wrapper", "held_fixed": "existing project RGB/depth/K/c2w, weights, seed", "test": "native sample versus actual project generate_round and manually assembled forward", "claim": "interface equivalence only"},
                     {"axis": "backend", "held_fixed": "same Gaussians/cameras/SH and renderer controls", "test": "Graphdeco versus gsplat requires separate native package/control; not silently substituted", "status": "UNVERIFIED"},
                     {"axis": "depth", "held_fixed": "RGB/K/c2w/seed/backend", "test": "requires independent MVS/DA3 reference depth in matching estimated scale; existing GS expected-z is not that reference", "status": "UNVERIFIED"},
                     {"axis": "schedule", "held_fixed": "R0/real+pseudo images/optimizer", "test": "fusion_checks validates the project schedule and recovery, not official 0.7 real/novel sampling or its many fix_steps", "status": "distinct_project_protocol"}],
                 "source_evidence": ["vendor/geoquery/README.md", "vendor/geoquery/examples_geoquery/gsplat/train_geoquery_gsplat.py:938-968", "vendor/geoquery/src/model.py:352-448"]}
    save(BASE / "official_reference_inventory.json", reference)
    good = all(x["depth_all_finite"] and x["depth_negative_count"] == 0 and x["size_divisible_by_8"] and x["official_backprojection_max_abs"] <= 2e-5 and x["world_depth_scale_projection_max_abs"] <= 2e-5 for x in rows)
    save(BASE / "cpu_precheck.json", {"status": "PASS" if good else "FAIL", "criteria_sha256": sha(BASE / "criteria.json"), "rows": rows})
    print(json.dumps({"status": "PREPARED", "geometry_passed": good, "output": str(BASE)}))


def seed_all(torch, seed):
    import numpy as np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def gpu():
    import numpy as np
    from PIL import Image
    import torch
    from torchvision import transforms
    import p4.part3.views as views
    from p4.part3 import config
    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Allocated Slurm GPU required")
    criteria = read(BASE / "criteria.json")
    for rel, expected in criteria["source_sha256"].items():
        if sha(ROOT / rel) != expected:
            raise ValueError("Frozen source changed")
    out = BASE / "gpu_v1"; out.mkdir(parents=True, exist_ok=False)
    cfg = config()
    started = time.perf_counter()
    verified_root, asset_digest = views.verify_assets()
    geo = views.load_geoquery(cfg, verified_root)
    original_loader = views.load_geoquery
    views.load_geoquery = lambda cfg_, verified_root_=None: geo
    rows = []
    try:
        for scene in SCENES:
            source = ROOT / "runs/part3" / scene / "seed2026/C1/R1/rendering"
            manifest = read(source / "rendered.json")
            view = manifest["views"][0]
            mini = out / scene / "fixed_inputs"; mini.mkdir(parents=True)
            source_files = {p: d for p, d in manifest["files"].items() if p.startswith(view["id"] + "/")}
            for name in source_files:
                (mini / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, mini / name)
            save(mini / "rendered.json", {**manifest, "views": [view], "files": source_files, "actual_queries": 1})
            project_output = out / scene / "project"
            result = views.generate_round(SimpleNamespace(rendered=str(mini), output=str(project_output), branch="C1", round=1, seed=2026, max_seconds=600), cfg)
            ref = view["reference_views"][0 if view["fraction"] <= .5 else 1]
            target = Image.open(mini / view["rgb"]).convert("RGB")
            reference = Image.open(mini / (ref["prefix"] + ".png")).convert("RGB")
            depth = np.load(mini / (ref["prefix"] + "_depth.npy"), allow_pickle=False).astype(np.float32)
            k = np.asarray(view["K"], np.float32); k[:2, 2] -= .5
            reference_pose = np.linalg.inv(np.asarray(ref["w2c"], np.float64)).astype(np.float32)
            target_pose = np.linalg.inv(np.asarray(view["w2c"], np.float64)).astype(np.float32)
            seed_all(torch, 12026)
            native, native_seconds = geo.sample(target_image=target, reference_image=reference, reference_depth=depth, K=k,
                                               reference_pose=reference_pose, target_pose=target_pose, prompt=cfg["geoquery"]["prompt"])
            native.save(out / scene / "native.png")
            # Independent assembly at a pre-resized multiple-of-eight resolution;
            # this directly exercises the official forward instead of sample().
            def tensor(image):
                return torch.from_numpy(np.asarray(image, np.uint8).copy()).permute(2, 0, 1).float().cuda().div(255).sub(.5).div(.5)
            x = torch.stack([tensor(target), tensor(reference)])[None]
            z = torch.from_numpy(depth.copy()).cuda()[None, None]
            geometry = {"ref_depth": z * (z > 0), "K": torch.from_numpy(k.copy()).cuda()[None],
                        "ref_pose": torch.from_numpy(reference_pose.copy()).cuda()[None], "target_pose": torch.from_numpy(target_pose.copy()).cuda()[None]}
            seed_all(torch, 12026)
            with torch.no_grad():
                direct = geo.forward(x, prompt=cfg["geoquery"]["prompt"], geometry_inputs=geometry)
            manual = transforms.ToPILImage()((direct[0, 0].cpu() * .5 + .5).clamp(0, 1))
            manual.save(out / scene / "manual_forward.png")
            project = np.asarray(Image.open(project_output / result["views"][0]["rgb"]), dtype=np.int16)
            n, m = np.asarray(native, dtype=np.int16), np.asarray(manual, dtype=np.int16)
            pn, nm = np.abs(project - n), np.abs(n - m)
            rows.append({"scene": scene, "query": view["id"], "seed": 12026, "input_manifest_sha256": sha(mini / "rendered.json"),
                         "native_sample_seconds": native_seconds, "project_vs_native_max_uint8": int(pn.max()), "project_vs_native_mean_uint8": float(pn.mean()),
                         "native_vs_manual_max_uint8": int(nm.max()), "native_vs_manual_mean_uint8": float(nm.mean()),
                         "output_sha256": {"project": sha(project_output / result["views"][0]["rgb"]), "native": sha(out / scene / "native.png"), "manual": sha(out / scene / "manual_forward.png")},
                         "geometry": {"integer_pixel_center_K": k.tolist(), "reference_c2w": reference_pose.tolist(), "target_c2w": target_pose.tolist(), "depth_valid_pixels": int((depth > 0).sum()), "depth_zero_pixels": int((depth == 0).sum())}})
    finally:
        views.load_geoquery = original_loader
    passed = all(r["project_vs_native_max_uint8"] <= 1 and r["project_vs_native_mean_uint8"] <= .001 and r["native_vs_manual_max_uint8"] <= 1 and r["native_vs_manual_mean_uint8"] <= .001 for r in rows)
    save(out / "summary.json", {"status": "PASS" if passed else "FAIL", "valid_scope": "official inference interface on three fixed project inputs only",
                               "official_benchmark_status": "UNVERIFIED", "criteria_sha256": sha(BASE / "criteria.json"), "asset_digest": asset_digest,
                               "rows": rows, "slurm_job_id": os.environ["SLURM_JOB_ID"], "seconds": time.perf_counter() - started,
                               "backend_depth_schedule_equivalence": "UNVERIFIED; separately enumerated in official_reference_inventory.json"})
    print(json.dumps({"status": "PASS" if passed else "FAIL", "output": str(out), "seconds": time.perf_counter() - started}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "gpu"), required=True)
    args = parser.parse_args()
    prepare() if args.mode == "prepare" else gpu()
