"""Read-only parity check of native training and render-only 3DGS cameras.

Uses one fixed registered training view per selected run. No reference pose,
held-out RGB, optimizer step or formal output is read or changed. A second
comparison uses the native camera's float32 W2C verbatim to distinguish loader
roundoff from camera-adapter differences. This is diagnostic evidence only.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.evaluate import validate_snapshot
from p4.geometry import read_colmap_text
from p4.train import (
    build_render_camera, default_pipeline, full_k_camera_adapter, load_backend,
)


def difference(torch, left, right):
    delta = (left - right).double()
    return {"max_abs": float(delta.abs().max().item()),
            "mean_abs": float(delta.abs().mean().item()),
            "rmse": float(delta.square().mean().sqrt().item()),
            "exact_equal": bool(torch.equal(left, right))}


def audit(args):
    if not args.output.resolve().is_relative_to((ROOT / "runs/diagnostic").resolve()):
        raise ValueError("Parity output must be under runs/diagnostic")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose a fresh diagnostic namespace; prior evidence is retained")
    backend = load_backend(args.vendor)
    torch = backend.torch
    readers = importlib.import_module("scene.dataset_readers")
    loader = importlib.import_module("scene.colmap_loader")
    receipt = {
        "schema_version": 1, "diagnostic": True, "model_updated": False,
        "held_out_rgb_accessed": False, "reference_poses_accessed": False,
        "rgb_scope": "one_fixed_registered_training_view_per_run",
        "script_sha256": sha256(__file__),
        "implementation_sha256": {name: sha256(ROOT / name)
                                  for name in ("p4/train.py", "p4/geometry.py")},
        "vendor_commit": backend.commit,
        "tolerances": {"canonical_camera_max_abs": 1e-6,
                       "source_camera_rmse": 5e-5, "source_camera_max_abs": 5e-3},
    }
    report = {**receipt, "status": "running", "cases": []}
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "summary.json", report)
    try:
        for scene in args.scenes:
            for method in args.methods:
                base = args.runs_root / scene / method
                dataset, model_path = base / "dataset", base / "gs"
                ply, metadata, config = validate_snapshot(model_path, dataset, args.iteration)
                model = read_colmap_text(dataset / "sparse/0")
                manifest = load_json(dataset / "manifest.json")
                if manifest["split"] != "train":
                    raise ValueError("Expected an explicitly train-only dataset")
                names = sorted(image.name for image in model.images.values())
                selected = names[len(names) // 2]
                images = {image.name: image for image in model.images.values()}
                image = images[selected]
                intrinsics = model.cameras[image.camera_id]
                extrinsics = loader.read_extrinsics_text(str(dataset / "sparse/0/images.txt"))
                native_intrinsics = loader.read_intrinsics_text(str(dataset / "sparse/0/cameras.txt"))
                extrinsics = {key: value for key, value in extrinsics.items() if value.name == selected}
                infos = readers.readColmapCameras(extrinsics, native_intrinsics, None,
                                                str(dataset / "images"), "", [])
                if len(infos) != 1 or infos[0].is_test:
                    raise ValueError("Native camera selection is not one training image")
                camera_args = SimpleNamespace(resolution=1, data_device="cpu", train_test_exp=False)
                with full_k_camera_adapter(backend, model):
                    native = backend.camera_utils.loadCam(camera_args, 0, infos[0], 1.0, False, False)
                source = build_render_camera(image.w2c, intrinsics.K,
                                             intrinsics.width, intrinsics.height, torch)
                canonical_w2c = native.world_view_transform.transpose(0, 1).cpu().numpy()
                canonical = build_render_camera(canonical_w2c, native.K,
                                                native.image_width, native.image_height, torch)
                gaussians = backend.GaussianModel(3)
                gaussians.load_ply(str(ply), use_train_test_exp=False)
                gaussians.active_sh_degree = metadata["active_sh_degree"]
                bg = torch.full((3,), 1.0 if config.get("white_background") else 0.0,
                                dtype=torch.float32, device="cuda")
                with torch.no_grad():
                    render = lambda camera: backend.render(camera, gaussians, default_pipeline(), bg,
                                                            use_trained_exp=False)["render"]
                    native_rgb, source_rgb, canonical_rgb = render(native), render(source), render(canonical)
                    if not all(torch.isfinite(rgb).all().item()
                               for rgb in (native_rgb, source_rgb, canonical_rgb)):
                        raise ValueError("Nonfinite parity render")
                    canonical_diff = difference(torch, native_rgb, canonical_rgb)
                    source_diff = difference(torch, native_rgb, source_rgb)
                    target = native.original_image.to("cuda")
                    mse = float((native_rgb - target).square().mean().item())
                    training_ssim = float(backend.losses.ssim(native_rgb, target).item())
                tolerances = receipt["tolerances"]
                passed = (canonical_diff["max_abs"] <= tolerances["canonical_camera_max_abs"]
                          and source_diff["rmse"] <= tolerances["source_camera_rmse"]
                          and source_diff["max_abs"] <= tolerances["source_camera_max_abs"])
                case = {
                    "scene": scene, "method": method, "image_name": selected,
                    "iteration": args.iteration, "passed": passed,
                    "ply_sha256": metadata["ply_sha256"],
                    "training_protocol_hash": metadata["protocol_hash"],
                    "K": intrinsics.K.tolist(),
                    "native_vs_canonical_pixels": canonical_diff,
                    "native_vs_source_pixels": source_diff,
                    "native_vs_source_world_view": difference(torch, native.world_view_transform,
                                                              source.world_view_transform),
                    "native_vs_source_full_projection": difference(torch, native.full_proj_transform,
                                                                   source.full_proj_transform),
                    "native_vs_source_camera_center": difference(torch, native.camera_center,
                                                                 source.camera_center),
                    "training_view_diagnostic": {"mse": mse,
                        "psnr_db": -10.0 * math.log10(mse) if mse > 0 else None,
                        "psnr_infinite": mse == 0, "ssim": training_ssim},
                }
                atomic_json(args.output / scene / method / "summary.json", {**receipt, **case})
                report["cases"].append(case)
                atomic_json(args.output / "summary.json", report)
                print(scene, method, "passed=", passed, "canonical=", canonical_diff,
                      "source=", source_diff, flush=True)
                del gaussians, native, source, canonical, native_rgb, source_rgb, canonical_rgb, target
                gc.collect()
                torch.cuda.empty_cache()
        report.update(status="complete", all_passed=all(row["passed"] for row in report["cases"]),
                      wall_seconds=time.perf_counter() - started)
        atomic_json(args.output / "summary.json", report)
        if not report["all_passed"]:
            raise RuntimeError("Camera parity tolerance failed; review retained per-case differences")
        return report
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error),
                      wall_seconds=time.perf_counter() - started)
        atomic_json(args.output / "summary.json", report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/diagnostic/renderer_parity_20261007")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs/part1")
    parser.add_argument("--scenes", nargs="+", default=["Waymo-405841", "DL3DV-2", "Re10k-1"])
    parser.add_argument("--methods", nargs="+", default=["colmap", "vggt", "vggt_omega"])
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/gaussian-splatting")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
