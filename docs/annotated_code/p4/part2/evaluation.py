# 初学者注释镜像｜原始文件：p4/part2/evaluation.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# Part 2 独立评估：加载原生 i3dgs 层级模型，统一图像指标与相机投影，同时报告有效轨迹覆盖率。

"""Independent evaluation of the ORIGINAL i3dgs hierarchy, with one global Sim3."""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.data import canonical_hash
from p4.evaluate import prepare_evaluation, load_verified_reference, aggregate_metrics, psnr_from_mse, _atomic_png
from p4.geometry import projection_matrix_from_k, read_colmap_text, invert_pose, align_poses
from .pipeline import config, select_frames, validate_native


# 渲染缓存绑定真实后端及协议，防止用旧实现的缓存掩盖后来代码变更。
def evaluation_runtime_identity():
    """Bind cached pixels and the smoke gate to the actual renderer protocol."""
    return {"config_sha256": sha256(ROOT / "configs/part2.json"),
            "evaluation_config": config()["evaluation"],
            "implementation_sha256": {name: sha256(ROOT / name) for name in (
                "p4/part2/evaluation.py", "p4/part2/pipeline.py", "p4/part2/assets.py",
                "p4/part2/compatibility.py", "scripts/part2_native.py",
                "p4/evaluate.py", "p4/geometry.py", "p4/train.py", "p4/verify_reference.py")}}


# 复写锁定 3DGS 的 11×11、sigma=1.5、零填充 SSIM 公式，是为了避免在 i3dgs 环境导入另一套冲突光栅器。
def ssim_3dgs(prediction, target):
    """Same 11x11/sigma1.5 Gaussian, zero padding as pinned standard 3DGS.

    Kept here to avoid importing a second, incompatible rasterizer/scene package
    into the native i3dgs environment. This metric uses torch only.
    """
    import torch
    import torch.nn.functional as functional
    gaussian = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)], dtype=prediction.dtype, device=prediction.device)
    gaussian /= gaussian.sum()
    kernel = (gaussian[:, None] @ gaussian[None, :])[None, None].expand(3, 1, 11, 11).contiguous()
    a, b = prediction[None], target[None]
    mu_a, mu_b = functional.conv2d(a, kernel, padding=5, groups=3), functional.conv2d(b, kernel, padding=5, groups=3)
    var_a = functional.conv2d(a * a, kernel, padding=5, groups=3) - mu_a * mu_a
    var_b = functional.conv2d(b * b, kernel, padding=5, groups=3) - mu_b * mu_b
    covariance = functional.conv2d(a * b, kernel, padding=5, groups=3) - mu_a * mu_b
    return (((2 * mu_a * mu_b + .01 ** 2) * (2 * covariance + .03 ** 2)) /
            ((mu_a ** 2 + mu_b ** 2 + .01 ** 2) * (var_a + var_b + .03 ** 2))).mean()


# 这里加载的是 SceneModel 的原生层级模型，不是 Part 3 导出的普通点云。
class I3DGSEvaluator:
    def __init__(self, model):
        from .assets import verify_assets, verify_environment, install_offline_routes
        verify_assets()
        verify_environment()
        import torch
        if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Native model evaluation requires an allocated HPC A40 GPU")
        alexnet = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
        if not alexnet.is_file():
            raise FileNotFoundError("CPU setup must cache pretrained LPIPS AlexNet weights")
        install_offline_routes()
        from scene.scene_model import SceneModel
        import lpips
        self.torch = torch
        self.scene = SceneModel.from_scene(str(model), SimpleNamespace(render_tau=config()["evaluation"]["render_tau"]))
        self.perceptual = lpips.LPIPS(net="alex", version="0.1", eval_mode=True, verbose=False).to("cuda").eval()

    def frame(self, target, rgb):
        torch = self.torch
        k = np.asarray(target["K_colmap"], dtype=np.float64)
        width, height = target["width"], target["height"]
        # Official _render uses these values when no alternate focal is passed.
        # Independent fx/fy enter covariance through tanfov; off-center cx/cy
        # enter the projection matrix. The hierarchy/SH/rasterizer stay native.
        # 保持原生层级/SH/光栅化器，只把独立目标相机的完整 fx、fy、cx、cy 正确送入投影。
        self.scene.tanfovx = width / (2 * k[0, 0])
        self.scene.tanfovy = height / (2 * k[1, 1])
        projection = projection_matrix_from_k(k, width, height, near=.01, far=10000.)
        self.scene.projection_matrix = torch.tensor(projection, dtype=torch.float32, device="cuda").T.contiguous()
        pose = torch.tensor(target["model_w2c"], dtype=torch.float32, device="cuda").T.contiguous()
        truth = torch.from_numpy(rgb.copy()).to(device="cuda", dtype=torch.float32).permute(2, 0, 1) / 255
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            # 固定曝光因子为 1.0；不利用测试 RGB 拟合曝光，从而遵守本项目严格隔离协议。
            prediction = self.scene.render(width, height, pose, 1.0)["render"].clamp(0, 1)
            torch.cuda.synchronize()
            render_seconds = time.perf_counter() - started
            if prediction.shape != truth.shape or not torch.isfinite(prediction).all().item():
                raise ValueError("Native i3dgs render failed the finite RGB/shape contract")
            # 和主表一致：浮点 RGB PSNR、指定 SSIM、LPIPS-Alex。PNG 仅作为可视化与复核文件。
            mse = float(((prediction - truth) ** 2).mean().item())
            ssim = float(ssim_3dgs(prediction, truth).item())
            lpips = float(self.perceptual(prediction[None] * 2 - 1, truth[None] * 2 - 1).item())
        psnr = psnr_from_mse(mse)
        pixels = np.rint(prediction.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return pixels, {"mse": mse, "psnr_db": None if math.isinf(psnr) else psnr, "psnr_infinite": math.isinf(psnr),
                        "ssim": ssim, "lpips_alex": lpips, "render_seconds": render_seconds}


# 先验证原生模型与桥的哈希，再用训练相机拟合全局对齐；评估阶段不优化层级模型。
def evaluate(prepared, output, split="test", evaluator_factory=I3DGSEvaluator):
    started, prepared, output = time.perf_counter(), Path(prepared), Path(output)
    protocol, native = validate_native(output)
    complete = load_json(output / "part2_complete.json")
    if complete["protocol_hash"] != protocol["protocol_hash"]:
        raise ValueError("Native model and bridge protocol differ")
    from p4.train import validate_training_dataset
    _, fingerprint = validate_training_dataset(output / "dataset")
    if fingerprint != complete["dataset_fingerprint"]:
        raise ValueError("Exported training geometry changed")
    # This call is the first place that reference cameras are made available.
    # It fits a single transform using registered training cameras only.
    plan = prepare_evaluation(prepared, output / "dataset", split)
    destination = output / "evaluation" / split
    signature = {"schema_version": 2, "plan_hash": canonical_hash(plan), "native_model_sha256": native["model_sha256"],
                 "part2_protocol_hash": protocol["protocol_hash"], "renderer": "native_i3dgs_hierarchy_full_K_v1",
                 "diagnostic": bool(protocol["diagnostic"]), **evaluation_runtime_identity()}
    if (destination / "summary.json").exists():
        previous = load_json(destination / "summary.json")
        if (previous["inputs"] != signature or previous["status"] != "complete"
                or previous.get("diagnostic") != signature["diagnostic"]):
            raise ValueError("Completed evaluation belongs to different inputs")
        rows = load_json(destination / "per_frame.json")
        if sha256(destination / "per_frame.json") != previous["per_frame_sha256"] or aggregate_metrics(rows, [t["image_name"] for t in plan["targets"]]) != previous["metrics"]:
            raise ValueError("Completed metric evidence changed")
        for row in rows:
            if sha256(destination / row["render_path"]) != row["render_sha256"]:
                raise ValueError("Completed evaluation render changed")
        for target in plan["targets"]:
            if sha256(prepared / target["processed_path"]) != target["processed_sha256"]:
                raise ValueError("Held-out RGB changed")
        return previous
    if (destination / "inputs.json").exists() and load_json(destination / "inputs.json") != signature:
        raise ValueError("Partial evaluation belongs to different inputs")
    atomic_json(destination / "inputs.json", signature)
    atomic_json(destination / "alignment.json", plan["alignment"])
    atomic_json(destination / "trajectory.json", {"training": plan["training_trajectory"], "held_out": plan["targets"]})
    atomic_json(destination / "pose_metrics.json", plan["pose_metrics"])
    rows = []
    try:
        evaluator = evaluator_factory(output / "model")
        for target in plan["targets"]:
            path = prepared / target["processed_path"]
            if sha256(path) != target["processed_sha256"]:
                raise ValueError("Held-out RGB hash mismatch")
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (target["width"], target["height"]):
                    raise ValueError("Held-out RGB mode/size mismatch")
                rgb = np.asarray(image).copy()
            pixels, metrics = evaluator.frame(target, rgb)
            if pixels.dtype != np.uint8 or pixels.shape != rgb.shape:
                raise ValueError("Native evaluator returned invalid saved RGB")
            relative = "renders/" + target["image_name"]
            _atomic_png(destination / relative, pixels)
            rows.append({"image_name": target["image_name"], "target_sha256": target["processed_sha256"],
                         "render_path": relative, "render_sha256": sha256(destination / relative), **metrics})
            atomic_json(destination / "per_frame.json", rows)
        summary = {"status": "complete", "part": "part2", "method": "i3dgs", "setting": protocol["setting"],
                   "scene": protocol["scene"], "split": split, "diagnostic": protocol["diagnostic"], "inputs": signature,
                   "metrics": aggregate_metrics(rows, [t["image_name"] for t in plan["targets"]]),
                   "per_frame_sha256": sha256(destination / "per_frame.json"), "alignment": plan["alignment"],
                   "pose_metrics": plan["pose_metrics"], "reference_sha256": plan["reference_sha256"],
                   "reference_verification_override": plan["verification_override"], "evaluation_seconds": time.perf_counter() - started,
                   "reconstruction_seconds": native["elapsed_seconds"], "peak_allocated_bytes": native.get("peak_allocated_bytes"),
                   "registration": {key: complete[key] for key in ("attempted_frames", "registered_frames", "registration_rate", "missing_names", "registration_definition")},
                   "rendered_model": "original_i3dgs_hierarchy", "part3_bridge_model_used": False,
                   "metric_protocol": "PSNR_float_RGB; standard_3DGS_SSIM_11_sigma1.5_zero_padding; LPIPS_AlexNet_v0.1",
                   "projection": "full_fx_fy_cx_cy_COLMAP_centers", "per_frame_alignment": False,
                   "model_updated": False, "held_out_exposure_fit": False}
        atomic_json(destination / "summary.json", summary)
        if protocol["setting"] == "smoke" and evaluator_factory is I3DGSEvaluator:
            if "A40" not in native.get("device", ""):
                raise ValueError("GPU smoke reconstruction did not certify an A40 execution")
            atomic_json(output / "gpu_smoke_verified.json", {"status": "verified", "protocol_hash": protocol["protocol_hash"],
                        "summary_sha256": sha256(destination / "summary.json"), "device": native["device"],
                        "native_reconstruction_and_full_K_global_Sim3_render_verified": True, "diagnostic": True,
                        "resume_supported": False, "automatic_continuation_validated": False})
        return summary
    except Exception as error:
        atomic_json(destination / "failure.json", {"status": "failed", "inputs": signature, "completed_frames": len(rows),
                                                  "expected_frames": len(plan["targets"]), "error_type": type(error).__name__, "error": str(error)})
        raise


# full/sparse 的共同帧 ATE 只能在同一批真正注册成功的稀疏帧上计算。
# 交集不足或轨迹退化时输出 unavailable，而不是补 0；这与方法性能差是不同问题。
def compare(prepared, output):
    """ATE of full and sparse on exactly the same registered sparse frame set."""
    prepared, output = Path(prepared), Path(output)
    manifest = load_json(prepared / "manifest.json")
    reference, provenance = load_verified_reference(prepared, manifest)
    selected = [f["image_name"] for f in select_frames(manifest, "sparse")]
    estimated = {}
    for setting in ("full", "sparse"):
        protocol, _ = validate_native(output / setting)
        if protocol["source_manifest_sha256"] != sha256(prepared / "manifest.json") or protocol["setting"] != setting:
            raise ValueError("Paired full/sparse runs must use the same prepared scene")
        estimated[setting] = read_colmap_text(output / setting / "dataset/sparse/0").poses_by_name()
    references = {f["image_name"]: invert_pose(f["c2w"]) for f in reference["frames"]}
    common = [name for name in selected if name in estimated["full"] and name in estimated["sparse"]]
    result = {"schema_version": 1, "part": "part2", "scene": manifest["scene"], "status": "complete",
              "comparison": "same_original_sparse_frame_correspondences", "requested_sparse_names": selected,
              "common_registered_names": common, "common_coverage": len(common) / len(selected), "provenance": provenance,
              "missing_by_setting": {setting: sorted(set(selected) - set(poses)) for setting, poses in estimated.items()},
              "metrics": {}, "translation_units": "reference_trajectory_units", "alignment": "one_Sim3_per_setting_fit_on_identical_common_sparse_training_frames"}
    for setting, poses in estimated.items():
        try:
            similarity, names, metrics = align_poses({n: poses[n] for n in common}, {n: references[n] for n in common})
            result["metrics"][setting] = {"status": "available", **metrics, "fit_names": names, "sim3": similarity.as_dict()}
        except ValueError as error:
            result["metrics"][setting] = {"status": "unavailable", "reason": str(error), "ate_rmse": None}
    atomic_json(output / "paired_pose_metrics.json", result)
    return result
