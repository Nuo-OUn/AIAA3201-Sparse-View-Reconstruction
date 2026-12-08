# 初学者注释镜像｜原始文件：p4/evaluate.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 独立评价入口：只用训练相机拟合全局对齐，在固定参考测试/验证相机上渲染并记录逐帧指标。

"""Independent held-out evaluation of native 3DGS snapshots.

Fit exactly one Sim3 on registered training cameras before opening held-out
RGBs. Reference cameras are transformed into the unchanged Gaussian model's
world. Evaluation never optimizes poses, exposure, intrinsics, or the model.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.data import canonical_hash, require_verified_reference
from p4.geometry import (
    align_poses, camera_centers, invert_pose, projection_matrix_from_k,
    read_colmap_text, transform_w2c,
)


# 参考位姿只有通过训练 RGB 的独立方向核验后才能解锁；原始参考文件及修正收据均以哈希绑定。
def load_verified_reference(prepared: Path, manifest: dict) -> tuple[dict, dict]:
    """Apply only a hash-bound, training-RGB-only convention verification.

    The course reference remains immutable. A successful independent geometric
    verification may resolve its candidate direction without changing its hash.
    """
    path = Path(prepared) / "eval_reference.json"
    digest = sha256(path)
    if digest != manifest.get("eval_reference_sha256"):
        raise ValueError("Reference hash differs from the prepared-data manifest")
    reference = load_json(path)
    if reference.get("protocol_hash") != manifest.get("protocol_hash"):
        raise ValueError("Reference and RGB preprocessing protocols differ")
    provenance = {"reference_sha256": digest, "verification_override": None}
    if reference.get("pose_convention_unverified", True) or not reference.get("pose_convention_verified", False):
        receipt_path = Path(prepared) / "reference_verification.json"
        if not receipt_path.is_file():
            require_verified_reference(reference)  # Fail closed with the shared guard.
        receipt = load_json(receipt_path)
        if (receipt.get("schema_version") != 1 or receipt.get("verified") is not True
                or receipt.get("train_rgb_only") is not True
                or receipt.get("reference_sha256") != digest
                or receipt.get("selected_convention") not in ("c2w", "w2c")
                or receipt.get("method") != "independent_SIFT_RANSAC_Sampson_and_cheirality_v1"
                or not receipt.get("evidence")):
            raise ValueError("Reference verification receipt is missing, invalid, or for different source poses")
        train_names = {frame["image_name"] for frame in manifest["frames"] if frame["split"] == "train"}
        if any(not set(pair.get("names", [])).issubset(train_names)
               or len(pair.get("names", [])) != 2 or len(set(pair.get("names", []))) != 2
               for pair in receipt["evidence"]):
            raise ValueError("Reference verification evidence contains a held-out or unknown image")
        pairs = [tuple(sorted(pair["names"])) for pair in receipt["evidence"]]
        if len(set(pairs)) != len(pairs):
            raise ValueError("Reference verification receipt repeats a pair")
        from p4.verify_reference import summarize_verification
        aggregate, selected = summarize_verification(receipt["evidence"])
        if selected != receipt["selected_convention"] or aggregate != receipt.get("aggregate"):
            raise ValueError("Reference verification receipt does not satisfy its geometric evidence")
        reference = copy.deepcopy(reference)
        for frame in reference["frames"]:
            candidate = np.asarray(frame["candidate_c2w_unverified"], dtype=float)
            frame["c2w"] = (candidate if receipt["selected_convention"] == "c2w"
                            else invert_pose(candidate)).tolist()
        reference.update(pose_convention_verified=True, pose_convention_unverified=False,
                         pose_convention="camera_to_world_opencv")
        provenance["verification_override"] = {"sha256": sha256(receipt_path), **receipt}
    if reference.get("pose_convention") != "camera_to_world_opencv":
        raise ValueError("Evaluation requires explicitly verified OpenCV camera-to-world poses")
    return require_verified_reference(reference), provenance


def _unique_frames(frames: list[dict]) -> dict:
    result = {frame["image_name"]: frame for frame in frames}
    if len(result) != len(frames):
        raise ValueError("Duplicate image names in evaluation metadata")
    return result


# 先核对名单、RGB、分辨率和训练相机，再计算全局坐标对齐。测试图此时尚未加载。
def prepare_evaluation(prepared: Path, dataset: Path, split="test") -> dict:
    """Validate splits and fit one training-only transform without reading test RGB."""
    if split not in ("test", "validation"):
        raise ValueError("Held-out split must be test or validation")
    prepared, dataset = Path(prepared), Path(dataset)
    manifest = load_json(prepared / "manifest.json")
    reference, provenance = load_verified_reference(prepared, manifest)
    frames = _unique_frames(manifest["frames"])
    references = _unique_frames(reference["frames"])
    if set(frames) != set(references):
        raise ValueError("Reference and processed RGB image names differ")
    for name, frame in frames.items():
        ref = references[name]
        if ref["split"] != frame["split"] or ref["processed_path"] != frame["processed_path"]:
            raise ValueError("Reference split or RGB path differs from the manifest")
        if Path(name).name != name or "\\" in name:
            raise ValueError("Only flat, exact image names are supported")
        if frame["processed_path"] != f"{frame['split']}/images/{name}":
            raise ValueError("Processed RGB path does not belong to its declared split")
    model = read_colmap_text(dataset / "sparse/0")
    estimated = model.poses_by_name()
    if not estimated:
        raise ValueError("No registered training cameras")
    train_names = {name for name, frame in frames.items() if frame["split"] == "train"}
    if not set(estimated).issubset(train_names):
        raise ValueError("Initialization contains a held-out or unknown camera")
    # Initialization may fail to register some inputs. Its manifest preserves
    # attempted names; use these as the registration-rate denominator.
    initialization_path = dataset / "manifest.json"
    initialization = load_json(initialization_path) if initialization_path.exists() else {}
    declared = [frame["name"] for frame in initialization.get("frames", [])]
    attempted = initialization.get("input_names", initialization.get("requested_names",
                    initialization.get("train_names", declared or sorted(train_names))))
    if initialization.get("source_manifest_sha256") not in (None, sha256(prepared / "manifest.json")):
        raise ValueError("Initialization was prepared from a different RGB manifest")
    if len(set(attempted)) != len(attempted) or not set(attempted).issubset(train_names):
        raise ValueError("Initialization input names include duplicate, held-out or unknown images")
    if not set(estimated).issubset(attempted):
        raise ValueError("Registered cameras were not declared as initialization inputs")
    for image in model.images.values():
        frame = frames[image.name]
        camera = model.cameras[image.camera_id]
        if [camera.width, camera.height] != frame["processed_size"]:
            raise ValueError("Initialization and evaluation RGB resolutions differ")
        if sha256(dataset / "images" / image.name) != frame["processed_sha256"]:
            raise ValueError("Training RGB differs from the locked processed RGB")
    # 只从参与初始化的训练帧拟合 Sim(3)；留出相机后续复用该变换，不按测试画质重新选择尺度或方向。
    train_reference = {name: invert_pose(references[name]["c2w"]) for name in attempted}
    # Critical ordering: no held-out RGB loading, metric calculation or pose
    # fitting has happened before this training-only alignment.
    alignment, fitted_names, metrics = align_poses(estimated, train_reference)
    pixel_coordinates = reference.get("pixel_coordinates")
    if pixel_coordinates != "integer_pixel_centers":
        raise ValueError("Reference K pixel-coordinate convention must be integer_pixel_centers")
    targets = []
    for name in sorted(frames, key=lambda n: frames[n]["original_index"]):
        frame, ref = frames[name], references[name]
        if frame["split"] != split:
            continue
        if not np.allclose(ref.get("distortion_processed", [0] * 5), 0):
            raise ValueError("Native 3DGS evaluation requires undistorted target RGB")
        # 数据参考 K 用整数像素中心，渲染器用 COLMAP 的 0.5 中心，所以给 cx、cy 加 0.5。
        # 这里不再缩图；目标分辨率与数据准备阶段冻结的尺寸相同。
        k = np.asarray(ref["K_processed"], dtype=float).copy()
        # data.py uses array-index centers (first pixel 0); the GS adapter uses
        # COLMAP boundary coordinates (first pixel .5). No resize is performed.
        k[0, 2] += .5
        k[1, 2] += .5
        width, height = frame["processed_size"]
        projection_matrix_from_k(k, width, height)  # Validate full pinhole K.
        # 把参考相机移到估计模型所在世界系；不能把参考位姿直接放进一个尚未对齐的模型。
        w2c = transform_w2c(invert_pose(ref["c2w"]), alignment.inverse())
        targets.append({"image_name": name, "processed_path": frame["processed_path"],
                        "processed_sha256": frame["processed_sha256"], "width": width, "height": height,
                        "K_colmap": k.tolist(), "model_w2c": w2c.tolist(),
                        "reference_c2w": ref["c2w"]})
    if not targets:
        raise ValueError("Held-out split is empty")
    trajectories = []
    for name in attempted:
        raw = estimated.get(name)
        aligned = transform_w2c(raw, alignment) if raw is not None else None
        trajectories.append({"image_name": name, "registered": raw is not None,
                             "reference_c2w": references[name]["c2w"],
                             "estimated_c2w": invert_pose(raw).tolist() if raw is not None else None,
                             "aligned_estimated_c2w": invert_pose(aligned).tolist() if aligned is not None else None})
    metrics.update(reference_kind=reference.get("reference_kind", "unknown_reference"),
                   translation_units="reference_trajectory_units", attempted_frames=len(attempted),
                   missing_names=sorted(set(attempted) - set(estimated)))
    return {"schema_version": 1, "scene": manifest["scene"], "split": split,
            "data_protocol_hash": manifest["protocol_hash"], "manifest_sha256": sha256(prepared / "manifest.json"),
            **provenance, "alignment": {"kind": "single_training_only_sim3", "estimated_to_reference": alignment.as_dict(),
                                       "fit_image_names": fitted_names, "test_rgb_used_for_fitting": False},
            "pose_metrics": metrics, "training_trajectory": trajectories, "targets": targets,
            "target_camera_source": "verified_reference_cameras_transformed_to_model_world",
            "pixel_coordinates": "colmap_first_center_0.5", "per_frame_alignment": False}


# RGB 已归一化到 [0,1]，所以 PSNR = −10 log10(MSE)；MSE 为 0 时是正无穷，需要显式处理。
def psnr_from_mse(mse: float) -> float:
    if not math.isfinite(mse) or mse < 0:
        raise ValueError("MSE must be finite and nonnegative")
    return math.inf if mse == 0 else -10 * math.log10(mse)


# 先按每张图算 PSNR/SSIM/LPIPS，再对图像取算术平均；这与先平均 MSE 再转 PSNR 不同。
# 完整覆盖检查防止只保留好看的帧，或用重复帧悄悄改变均值。
def aggregate_metrics(rows: list[dict], expected_names: list[str]) -> dict:
    """Require complete coverage; main metrics are arithmetic means per image."""
    names = [row["image_name"] for row in rows]
    if len(names) != len(set(names)) or set(names) != set(expected_names):
        raise ValueError("Incomplete or duplicate evaluation frame coverage")
    if not rows:
        raise ValueError("No evaluation frames")
    for row in rows:
        for key in ("mse", "ssim", "lpips_alex"):
            if not math.isfinite(float(row[key])):
                raise ValueError("Nonfinite held-out metric")
    psnrs = [psnr_from_mse(row["mse"]) for row in rows]
    infinite = any(math.isinf(value) for value in psnrs)
    return {"frames": len(rows), "aggregation": "arithmetic_mean_per_image",
            "psnr_db": None if infinite else float(np.mean(psnrs)), "psnr_infinite": infinite,
            "ssim": float(np.mean([row["ssim"] for row in rows])),
            "lpips_alex": float(np.mean([row["lpips_alex"] for row in rows]))}


# 模型快照必须匹配其 PLY 哈希、训练数据指纹和协议；文件名 iteration_30000 本身不是完成证据。
def validate_snapshot(model: Path, dataset: Path, iteration: int) -> tuple[Path, dict, dict]:
    """Validate an atomically completed native snapshot and its training source."""
    from p4.train import validate_training_dataset
    model = Path(model)
    config = load_json(model / "run_config.json")
    folder = model / "point_cloud" / f"iteration_{iteration}"
    ply = folder / "point_cloud.ply"
    metadata = load_json(folder / "metadata.json")
    if metadata.get("iteration") != iteration or metadata.get("ply_sha256") != sha256(ply):
        raise ValueError("Snapshot iteration or PLY checksum differs from its completion receipt")
    _, fingerprint = validate_training_dataset(dataset)
    if config.get("dataset_fingerprint") != fingerprint:
        raise ValueError("Snapshot was trained on a different or modified dataset")
    if not 0 <= metadata.get("active_sh_degree", -1) <= 3:
        raise ValueError("Snapshot SH degree is missing or invalid")
    if config.get("exposure") or config.get("depth_supervision") or config.get("antialiasing"):
        raise ValueError("This evaluator requires the locked baseline renderer settings")
    training_protocol = load_json(model / "training_protocol.json")
    if metadata.get("protocol_hash") != training_protocol.get("protocol_hash"):
        raise ValueError("Snapshot and training protocol differ")
    return ply, metadata, config


# 此类只在实际渲染时导入 GPU 依赖，几何/汇总的 CPU 单元测试不必安装 CUDA。
class NativeEvaluator:
    """GPU implementation; imports are delayed so geometry tests need no CUDA."""

    def __init__(self, ply: Path, metadata: dict, config: dict, vendor=None):
        import torch
        # LPIPS may otherwise silently download on the GPU allocation. The CPU
        # preparation stage must place torchvision's standard AlexNet weights here.
        alexnet = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        if not alexnet.is_file():
            raise FileNotFoundError(f"CPU preparation must cache LPIPS AlexNet weights first: {alexnet}")
        from p4.train import load_backend
        import lpips
        self.backend = load_backend(vendor)
        self.gaussians = self.backend.GaussianModel(3)
        self.gaussians.load_ply(str(ply), use_train_test_exp=False)
        self.gaussians.active_sh_degree = metadata["active_sh_degree"]
        # 项目主表固定 LPIPS-Alex v0.1；LPIPS-VGG 是不同指标，不能混写成一个 LPIPS 数字比较。
        self.lpips = lpips.LPIPS(net="alex", version="0.1", eval_mode=True, verbose=False).to("cuda").eval()
        self.white_background = bool(config.get("white_background", False))

    def frame(self, target: dict, rgb: np.ndarray) -> tuple[np.ndarray, dict]:
        from p4.train import render_view
        torch = self.backend.torch
        # 参考图从 uint8 转为 RGB float [0,1]；LPIPS 调用时再映射到 [-1,1]。
        ground_truth = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(device="cuda", dtype=torch.float32) / 255.
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            prediction = render_view(self.backend, self.gaussians, target["model_w2c"], target["K_colmap"],
                                     target["width"], target["height"], self.white_background).clamp(0, 1)
            torch.cuda.synchronize()
            render_seconds = time.perf_counter() - started
            if prediction.shape != ground_truth.shape or not torch.isfinite(prediction).all().item():
                raise ValueError("Renderer output shape or finite-value contract failed")
            # 主指标直接对浮点预测计算，之后才转 8 位 PNG 供查看。
            # 重新读取 PNG 算分会有量化差异，不能无说明地替换原始浮点指标。
            mse = float(torch.mean((prediction - ground_truth) ** 2).item())
            structural = float(self.backend.losses.ssim(prediction[None], ground_truth[None]).item())
            perceptual = float(self.lpips(prediction[None] * 2 - 1, ground_truth[None] * 2 - 1).item())
        value = psnr_from_mse(mse)
        pixels = np.rint(prediction.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        return pixels, {"mse": mse, "psnr_db": None if math.isinf(value) else value,
                        "psnr_infinite": math.isinf(value), "ssim": structural,
                        "lpips_alex": perceptual, "render_seconds": render_seconds}


def _atomic_png(path: Path, pixels: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem + ".", suffix=".partial.png", dir=path.parent)
    os.close(descriptor)
    try:
        Image.fromarray(pixels).save(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# 缓存不仅绑定模型，还绑定坐标、渲染和指标源码；生产文件不能靠“只改注释”绕过签名约束。
def evaluation_source_hashes() -> dict:
    """Bind cached renders to the local geometry, renderer and metric adapters."""
    package = Path(__file__).resolve().parent
    return {f"p4/{name}": sha256(package / name)
            for name in ("evaluate.py", "geometry.py", "train.py", "verify_reference.py")}


# 评估不会更新模型，不拟合目标图曝光，也不做逐帧坐标对齐；只有整套目标全部成功才发布 summary.json。
def evaluate(prepared: Path, dataset: Path, model: Path, iteration: int, split="test", output=None,
             vendor=None, diagnostic=False, evaluator_factory=NativeEvaluator) -> dict:
    """Render every held-out frame and publish summary.json only on full success."""
    started = time.perf_counter()
    prepared, dataset, model = Path(prepared), Path(dataset), Path(model)
    output = Path(output) if output else model / "evaluation" / split / f"iteration_{iteration}"
    plan = prepare_evaluation(prepared, dataset, split)
    ply, metadata, config = validate_snapshot(model, dataset, iteration)
    is_diagnostic = bool(diagnostic or config.get("diagnostic", False))
    # PLY bytes alone do not capture active SH degree, background or diagnostic
    # labeling. Source identity also prevents repaired evaluators from silently
    # returning metrics produced by a previous implementation. Old evidence is
    # retained: a different receipt requires a new output directory.
    receipt = {"schema_version": 2, "plan_hash": canonical_hash(plan),
               "ply_sha256": metadata["ply_sha256"],
               "training_protocol_hash": metadata["protocol_hash"], "iteration": iteration,
               "snapshot_metadata_hash": canonical_hash(metadata),
               "run_config_hash": canonical_hash(config), "diagnostic": is_diagnostic,
               "implementation_sha256": evaluation_source_hashes()}
    # 已有结果会校验来源和每张预测图哈希；不匹配就要求新目录，保留旧结果用于追踪。
    if (output / "summary.json").exists():
        prior = load_json(output / "summary.json")
        if (prior.get("inputs") != receipt or prior.get("status") != "complete"
                or prior.get("diagnostic") is not is_diagnostic):
            raise ValueError("Evaluation output belongs to different inputs; select a new output directory")
        if prior.get("per_frame_sha256") != sha256(output / "per_frame.json"):
            raise ValueError("Previously evaluated metrics were modified")
        prior_rows = load_json(output / "per_frame.json")
        if aggregate_metrics(prior_rows, [target["image_name"] for target in plan["targets"]]) != prior.get("metrics"):
            raise ValueError("Previously evaluated aggregate does not match per-frame metrics")
        for target in plan["targets"]:
            if sha256(prepared / target["processed_path"]) != target["processed_sha256"]:
                raise ValueError("Previously evaluated held-out RGB was modified")
        for row in prior_rows:
            if sha256(output / row["render_path"]) != row["render_sha256"]:
                raise ValueError("A previously evaluated render was modified")
        return prior
    if (output / "inputs.json").exists() and load_json(output / "inputs.json") != receipt:
        raise ValueError("Partial evaluation belongs to different inputs")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "inputs.json", receipt)
    atomic_json(output / "alignment.json", {**plan["alignment"], "provenance": {
        "reference_sha256": plan["reference_sha256"], "verification_override": plan["verification_override"]}})
    atomic_json(output / "pose_metrics.json", plan["pose_metrics"])
    atomic_json(output / "trajectory.json", {"training": plan["training_trajectory"], "held_out": plan["targets"]})
    rows = []
    try:
        evaluator = evaluator_factory(ply, metadata, config, vendor)
        for target in plan["targets"]:
            path = prepared / target["processed_path"]
            if sha256(path) != target["processed_sha256"]:
                raise ValueError(f"Held-out processed RGB changed: {target['image_name']}")
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (target["width"], target["height"]):
                    raise ValueError("Held-out RGB mode or size differs from locked preprocessing")
                rgb = np.asarray(image).copy()
            pixels, metrics = evaluator.frame(target, rgb)
            if pixels.shape != rgb.shape or pixels.dtype != np.uint8:
                raise ValueError("Saved render must match processed RGB dimensions")
            relative = "renders/" + target["image_name"]
            _atomic_png(output / relative, pixels)
            # per_frame.json 保存图像名、参考/预测哈希、预测路径和各指标，是最终均值可以复核的依据。
            rows.append({"image_name": target["image_name"], "width": target["width"], "height": target["height"],
                         "target_sha256": target["processed_sha256"], "render_path": relative,
                         "render_sha256": sha256(output / relative), **metrics})
            atomic_json(output / "per_frame.json", rows)
        # 这里汇总的是原评估器加载的 split；正式表还需 baseline_results / validation_results 按获准内容去重名单筛选。
        aggregate = aggregate_metrics(rows, [target["image_name"] for target in plan["targets"]])
        summary = {"status": "complete", "schema_version": 1, "scene": plan["scene"], "split": split,
                   "iteration": iteration, "diagnostic": is_diagnostic, "inputs": receipt,
                   "data_protocol_hash": plan["data_protocol_hash"], "metrics": aggregate,
                   "per_frame_sha256": sha256(output / "per_frame.json"),
                   "pose_metrics": plan["pose_metrics"], "alignment": plan["alignment"],
                   "reference_provenance": {"reference_sha256": plan["reference_sha256"],
                                            "verification_override": plan["verification_override"]},
                   "training_elapsed_seconds": metadata.get("training_elapsed_seconds", metadata.get("training_seconds")),
                   "evaluation_seconds": time.perf_counter() - started,
                   "metric_protocol": {"rgb": "processed_RGB_float_0_to_1_no_extra_resize_no_mask_no_exposure_fit",
                                       "psnr": "-10log10_RGB_MSE_per_image", "ssim": "pinned_3DGS_Gaussian11_sigma1.5_zero_padding",
                                       "lpips": "AlexNet_v0.1_RGB_minus1_to1", "main_metrics_before_PNG_quantization": True},
                   "per_frame_alignment": False, "model_updated": False}
        atomic_json(output / "summary.json", summary)
        return summary
    except Exception as error:
        atomic_json(output / "failure.json", {"status": "failed", "inputs": receipt, "completed_frames": len(rows),
                                             "expected_frames": len(plan["targets"]), "error": str(error),
                                             "error_type": type(error).__name__})
        raise


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnostic", action="store_true", help="Force diagnostic labeling; training diagnostics always retain it")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/gaussian-splatting")
    args = parser.parse_args(argv)
    if args.iteration < 1:
        parser.error("--iteration must be positive")
    print(json.dumps(evaluate(**vars(args)), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
