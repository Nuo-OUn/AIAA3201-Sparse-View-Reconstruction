# 初学者注释镜像｜原始文件：p4/initialize.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 初始化入口：COLMAP / VGGT / VGGT-Ω 从同一组训练 RGB 产生相机和点云，再导出统一格式。

"""Train-only COLMAP/VGGT/VGGT-Omega initialization and common COLMAP export.

Neural inference uses every selected view jointly. An OOM is a recorded failure,
never permission to silently change the image count or model resolution.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from enum import Enum
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.data import resize_affine
from p4.geometry import (ColmapCamera, ColmapImage, ColmapModel, ColmapPoint,
                         as_homogeneous, intrinsics_before_affine,
                         read_colmap_text, unproject_depth, write_colmap_text)

METHODS = ("colmap", "vggt", "vggt_omega")
COLMAP_CAMERA_MODELS = ("PINHOLE", "SIMPLE_PINHOLE")


def json_safe_options(value):
    """Preserve nested native options, including pybind enums, as strict JSON.

    pycolmap.todict() leaves C++ enum objects inside its dictionaries. Record
    both their symbolic and underlying values rather than silently stringify
    the entire options object. Explicit tags preserve nonfinite option bounds.
    """
    if isinstance(value, Enum) or (not isinstance(value, type) and hasattr(value, "name") and hasattr(value, "value")):
        return {"enum_type": f"{type(value).__module__}.{type(value).__name__}",
                "name": str(value.name), "value": json_safe_options(value.value)}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"nonfinite_float": "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf"}
    if isinstance(value, np.generic):
        return json_safe_options(value.item())
    if isinstance(value, np.ndarray):
        return json_safe_options(value.tolist())
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Native option dictionary keys must be strings")
        return {key: json_safe_options(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_options(item) for item in value]
    if isinstance(value, (set, frozenset)):
        # Native mapping options expose image_names as a set. Canonical JSON
        # ordering also handles heterogeneous supported element types safely.
        return sorted((json_safe_options(item) for item in value),
                      key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False))
    if callable(getattr(value, "todict", None)):
        return json_safe_options(value.todict())
    raise TypeError(f"Unsupported native option value: {type(value).__module__}.{type(value).__name__}")


def canonical_scene(scene: str) -> str:
    aliases = {"dl3dv-2": "DL3DV-2", "waymo-405841": "Waymo-405841", "re10k-1": "Re10k-1",
               "room": "room", "garden": "garden", "mipnerf360-room": "room", "mipnerf360-garden": "garden"}
    if scene.lower() not in aliases:
        raise ValueError(f"Unknown scene: {scene}")
    return aliases[scene.lower()]


# 只按 manifest 中 train 行取图并验哈希；不打开独立参考相机文件。
# “输入图片数”与后面“成功注册相机数”分别记录，不能把失败帧悄悄从分母中删掉。
def select_training_images(prepared_root: Path, scene: str, diagnostic: bool = False) -> tuple[Path, dict, list[Path]]:
    """Use only audited train records, without opening eval_reference.json."""
    folder = Path(prepared_root) / canonical_scene(scene)
    source_path = folder / "manifest.json"
    manifest = load_json(source_path)
    if canonical_scene(manifest["scene"]) != canonical_scene(scene):
        raise ValueError("Source manifest scene mismatch")
    train = [frame for frame in manifest["frames"] if frame["split"] == "train"]
    if len({frame["image_name"] for frame in train}) != len(train):
        raise ValueError("Duplicate training image names")
    selected = set(manifest["smoke8_images"]) if diagnostic else {frame["image_name"] for frame in train}
    if not selected <= {frame["image_name"] for frame in train}:
        raise ValueError("Smoke manifest contains a held-out or missing image")
    paths = []
    for frame in train:
        name = frame["image_name"]
        if name not in selected:
            continue
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Training names must be plain basenames")
        if frame["processed_path"] != f"train/images/{name}":
            raise ValueError("A training record points outside train/images")
        path = folder / "train/images" / name
        if sha256(path) != frame["processed_sha256"]:
            raise ValueError(f"Training image hash mismatch: {name}")
        paths.append(path)
    if len(paths) < 3:
        raise ValueError("Initialization requires at least three training images")
    return source_path, manifest, paths


# 网络各自使用官方图像预处理；这份 trace 独立记录裁剪、缩放、填边的几何映射。
# 网络预测的 K 位于处理后的图像上，导出前必须逆变换回本项目训练图的尺寸。
def preprocessing_trace(sizes: list[tuple[int, int]], method: str, resolution: int | None = None) -> list[dict]:
    """Audit the exact official crop/resize/pad geometry in integer-center pixels.

    The vendor loader performs image processing. This independent trace follows
    its published dimensions and refuses any inconsistent runtime output.
    """
    if method not in ("vggt", "vggt_omega"):
        raise ValueError("Preprocessing traces are only defined for neural methods")
    resolution = resolution or (518 if method == "vggt" else 416)
    if resolution != (518 if method == "vggt" else 416):
        raise ValueError("Locked benchmark resolution is VGGT 518 / Omega reproduction 416")
    traces = []
    for width, height in sizes:
        if min(width, height) <= 0:
            raise ValueError("Invalid image dimensions")
        left = top = 0
        cw, ch = width, height
        if method == "vggt":
            rw = 518
            rh = round(height * (rw / width) / 14) * 14
            if rh < 14:
                raise ValueError("Aspect ratio is too extreme for the official VGGT crop loader")
            crop_after = max(0, (rh - 518) // 2)
            ow, oh = rw, min(rh, 518)
        else:
            ratio = height / width
            if ratio < 0.5:
                cw = min(width, max(1, int(round(height / 0.5))))
                left = (width-cw) // 2
            elif ratio > 2.0:
                ch = min(height, max(1, int(round(width * 2))))
                top = (height-ch) // 2
            ratio = ch/cw
            tokens = (416 // 16)**2
            wp = np.sqrt(tokens / ratio)
            hp = tokens / wp
            rw, rh = max(1, int(np.round(wp)))*16, max(1, int(np.round(hp)))*16
            crop_after = 0
            ow, oh = rw, rh
        crop = np.eye(3)
        crop[:2, 2] = [-left, -top]
        after = np.eye(3)
        after[1, 2] = -crop_after
        affine = after @ resize_affine((cw, ch), (rw, rh)) @ crop
        traces.append({"source_size": [width, height], "crop_before_xywh": [left, top, cw, ch],
                       "resized_size": [rw, rh], "crop_after_top": crop_after,
                       "unpadded_size": [ow, oh], "affine_integer_centers": affine.tolist()})
    max_w = max(t["unpadded_size"][0] for t in traces)
    max_h = max(t["unpadded_size"][1] for t in traces)
    for trace in traces:
        ow, oh = trace["unpadded_size"]
        px, py = (max_w-ow)//2, (max_h-oh)//2
        affine = np.asarray(trace["affine_integer_centers"])
        affine[:2, 2] += [px, py]
        trace.update({"pad_left_top": [px, py], "model_size": [max_w, max_h],
                      "valid_model_rect_xywh": [px, py, ow, oh],
                      "affine_integer_centers": affine.tolist()})
    return traces


# 先用 A 的逆矩阵恢复原图 K，再把主点从整数像素中心切换为 COLMAP 的 0.5 像素中心。
def restore_intrinsics(model_k: np.ndarray, trace: dict) -> np.ndarray:
    """Undo the official transform, then convert integer-center K to COLMAP."""
    k = intrinsics_before_affine(model_k, trace["affine_integer_centers"]).copy()
    k[:2, 2] += 0.5
    return k


# 输入是逐帧位姿、深度、置信度和 RGB；输出是统一 ColmapModel 与点筛选统计。
# 深度必须是相机 z 深度；填边区、非有限值、非正深度都不能成为初始三维点。
def dense_predictions_to_model(names: list[str], traces: list[dict], w2c: np.ndarray,
                               intrinsics: np.ndarray, depth: np.ndarray, confidence: np.ndarray,
                               rgb: np.ndarray, percentile: float = 50.0,
                               max_points: int = 250000, seed: int = 2026) -> tuple[ColmapModel, dict]:
    """Unproject selected positive depths, excluding padding and nonfinite values.

    Confidence uses a global percentile over valid observed pixels. Uniform
    sampling without replacement is allocated across frames by a hypergeometric
    draw, keeping the exported cloud bounded without dropping input cameras.
    """
    if not 0 <= percentile <= 100 or max_points <= 0:
        raise ValueError("Invalid point filtering settings")
    depth, confidence, intrinsics = np.asarray(depth), np.asarray(confidence), np.asarray(intrinsics)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    n = len(names)
    if depth.ndim != 3 or confidence.shape != depth.shape or len(depth) != n or len(traces) != n:
        raise ValueError("Depth/confidence/frame shape mismatch")
    if rgb.shape != (*depth.shape, 3) or intrinsics.shape != (n, 3, 3):
        raise ValueError("RGB or intrinsics shape mismatch")
    poses = as_homogeneous(w2c)
    if poses.shape != (n, 4, 4):
        raise ValueError("Pose/frame count mismatch")
    masks = []
    for index, trace in enumerate(traces):
        width, height = trace["model_size"]
        if depth[index].shape != (height, width):
            raise ValueError("Official loader output disagrees with preprocessing trace")
        mask = np.zeros((height, width), dtype=bool)
        x, y, w, h = trace["valid_model_rect_xywh"]
        mask[y:y+h, x:x+w] = True
        mask &= (depth[index] > 0) & np.isfinite(depth[index]) & np.isfinite(confidence[index])
        masks.append(mask)
    values = np.concatenate([confidence[i][mask] for i, mask in enumerate(masks)])
    if not len(values):
        raise ValueError("No finite positive predicted depths")
    # 阈值在所有有效帧像素上统一取分位数，并非每帧各留一半；所以不同帧贡献点数可以不同。
    threshold = float(np.percentile(values, percentile))
    del values
    masks = [mask & (confidence[i] >= threshold) for i, mask in enumerate(masks)]
    counts = [int(mask.sum()) for mask in masks]
    remaining_total, remaining_sample = sum(counts), min(max_points, sum(counts))
    if remaining_sample == 0:
        raise ValueError("Confidence filtering removed every point")
    rng = np.random.default_rng(seed)
    model = ColmapModel()
    next_id = 1
    allocated = []
    # 超出点数上限时做有种子的全局均匀无放回抽样。某帧抽到 0 点仍保留其相机和训练 RGB。
    # 因此 points_per_frame=0 本身不等于“这张图片从训练中消失”。
    for i, (name, trace, count) in enumerate(zip(names, traces, counts)):
        take = remaining_sample if i == n-1 else (int(rng.hypergeometric(count, remaining_total-count, remaining_sample)) if remaining_sample else 0)
        remaining_total -= count
        remaining_sample -= take
        allocated.append(take)
        width, height = trace["source_size"]
        model.cameras[i+1] = ColmapCamera(i+1, width, height, restore_intrinsics(intrinsics[i], trace))
        model.images[i+1] = ColmapImage(i+1, i+1, name, poses[i])
        if not take:
            continue
        selected = np.flatnonzero(masks[i])
        if take < len(selected):
            selected = np.sort(rng.choice(selected, take, replace=False))
        model_k = intrinsics[i].astype(np.float64).copy()
        model_k[:2, 2] += 0.5  # geometry.unproject_depth uses COLMAP pixel centers.
        xyz = unproject_depth(depth[i], poses[i], model_k).reshape(-1, 3)[selected]
        colors = np.clip(np.rint(rgb[i].reshape(-1, 3)[selected] * 255), 0, 255).astype(np.uint8)
        for point, color in zip(xyz, colors):
            model.points3D[next_id] = ColmapPoint(next_id, point, color)
            next_id += 1
    return model, {"confidence_percentile": percentile, "confidence_scope": "global_valid_observed_pixels",
                   "confidence_threshold": threshold, "eligible_points": sum(counts),
                   "exported_points": len(model.points3D), "points_per_frame": allocated, "seed": seed}


def _vendor(name: str, root: Path) -> dict:
    path = (root / "vendor" / name).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Missing vendor source: {path}; run scripts/fetch_vendor.py")
    lock_path = root / "configs/vendor-lock.json"
    if not lock_path.is_file():
        raise RuntimeError("Neural source requires configs/vendor-lock.json")
    info = load_json(lock_path).get(name, {})
    if not info.get("commit"):
        raise RuntimeError(f"No locked source commit for {name}")
    current = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if current != info["commit"]:
        raise RuntimeError(f"Vendor commit drift for {name}: {current} != {info['commit']}")
    modified = subprocess.check_output(
        ["git", "-C", str(path), "diff", "--name-only", "HEAD", "--", "*.py"], text=True
    ).strip()
    if modified:
        raise RuntimeError(f"Tracked vendor Python source is modified: {name}: {modified}")
    package = name.replace("-", "_")
    loaded = sys.modules.get(package)
    origin = getattr(loaded, "__file__", None)
    if origin and not Path(origin).resolve().is_relative_to(path):
        raise RuntimeError(f"Conflicting imported {package}; use a fresh Python process")
    sys.path.insert(0, str(path))
    return {"path": str(path), **info}


# 这里加载已缓存的官方权重并严格匹配模型参数；GPU 阶段不会顺便下载权重。
# Ω 必须使用 416 Reproduction；其他权重不是本次冻结比较的替代品。
def initialize_neural(method: str, paths: list[Path], config: dict, root: Path,
                      timing: dict) -> tuple[ColmapModel, dict]:
    checkpoint = root / config[method]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {checkpoint}; no automatic weight download")
    if method == "vggt_omega" and "416_reproduce" not in checkpoint.name:
        raise ValueError("Only the VGGT-Omega 416 Reproduction checkpoint is allowed")
    start = time.perf_counter()
    digest = sha256(checkpoint)
    if config[method].get("sha256") and digest != config[method]["sha256"]:
        raise ValueError("Checkpoint SHA-256 mismatch")
    info = _vendor("vggt" if method == "vggt" else "vggt-omega", root)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Neural initialization requires a scheduler-allocated CUDA GPU")
    seed = int(config.get("seed", 2026))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    if method == "vggt":
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode
        model = VGGT()
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera as decode
        model = VGGTOmega()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    # 只禁用未使用的点头/跟踪头，保留官方相机与深度预测；本项目导出使用预测深度反投影。
    if method == "vggt":
        # Depth/camera-only official demo path; do not compute the unused point head.
        model.point_head = None
        model.track_head = None
    model.eval().to("cuda")
    torch.cuda.synchronize()
    timing["checkpoint_and_model_seconds"] = time.perf_counter()-start
    start = time.perf_counter()
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            sizes.append(image.size)
    traces = preprocessing_trace(sizes, method, config[method]["resolution"])
    # VGGT 的 crop 与 Ω 的 balanced 是两种明确的官方输入路径，不可混称为完全相同预处理。
    if method == "vggt":
        images = load_and_preprocess_images([str(p) for p in paths], mode="crop")
    else:
        images = load_and_preprocess_images([str(p) for p in paths], mode="balanced", image_resolution=416, patch_size=16)
    if tuple(images.shape) != (len(paths), 3, traces[0]["model_size"][1], traces[0]["model_size"][0]):
        raise ValueError("Vendor preprocessing changed; review trace before running")
    colors = images.permute(0, 2, 3, 1).numpy()  # View of the CPU image tensor.
    images_gpu = images.to("cuda")
    torch.cuda.synchronize()
    timing["preprocessing_seconds"] = time.perf_counter()-start
    start = time.perf_counter()
    # 推理不计算反向梯度。VGGT 使用官方支持的自动混合精度；Ω 由模型内部处理精度。
    with torch.inference_mode():
        if method == "vggt":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=dtype):
                predictions = model(images_gpu)
        else:
            predictions = model(images_gpu)  # Official model controls autocast internally.
        extrinsics, intrinsics = decode(predictions["pose_enc"], images_gpu.shape[-2:])
    torch.cuda.synchronize()
    timing["inference_seconds"] = time.perf_counter()-start
    timing["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
    timing["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
    arrays = [v.detach().float().squeeze(0).cpu().numpy() for v in
              (extrinsics, intrinsics, predictions["depth"], predictions["depth_conf"])]
    del predictions, model, images_gpu, extrinsics, intrinsics
    torch.cuda.empty_cache()
    start = time.perf_counter()
    # 项目适配从这里开始：置信度筛选和最多 25 万点控制导出规模。
    # 这是“完整初始化流程”的比较；它并没有把三种方法的初始点数强行设为相同。
    point_filter = config.get("point_filter", {})
    result, filtering = dense_predictions_to_model([p.name for p in paths], traces, *arrays, colors,
                           percentile=point_filter.get("confidence_percentile", 50),
                           max_points=point_filter.get("max_points", 250000), seed=seed)
    timing["point_unprojection_seconds"] = time.perf_counter()-start
    return result, {"vendor": info, "checkpoint_sha256": digest, "checkpoint": str(checkpoint),
                    "checkpoint_stat": {"bytes": checkpoint.stat().st_size, "mtime_ns": checkpoint.stat().st_mtime_ns},
                    "model_resolution": config[method]["resolution"], "preprocessing_traces": traces,
                    "pixel_convention": "model_integer_centers_to_export_COLMAP_half_pixel_centers",
                    "point_filter": filtering, "bundle_adjustment": False,
                    "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__}


# COLMAP 原生特征提取、匹配与增量重建均走 CPU；相机内参从 RGB/EXIF/默认值估计，未注入参考 K。
def initialize_colmap(image_dir: Path, work: Path, threads: int, timing: dict,
                      matching: str = "exhaustive", seed: int = 2026,
                      camera_model: str = "PINHOLE") -> tuple[ColmapModel, dict]:
    if camera_model not in COLMAP_CAMERA_MODELS:
        raise ValueError("COLMAP initialization requires PINHOLE or SIMPLE_PINHOLE")
    pycolmap = importlib.import_module("pycolmap")
    version = tuple(int(v) for v in pycolmap.__version__.split(".")[:2])
    if not (3, 12) <= version < (4, 0):
        raise RuntimeError(f"Unsupported pycolmap version: {pycolmap.__version__}")
    if hasattr(pycolmap, "set_random_seed"):
        pycolmap.set_random_seed(seed)
    work.mkdir(parents=True, exist_ok=False)
    database = work / "database.db"
    image_names = sorted(p.name for p in image_dir.glob("*.png"))
    kwargs = {"database_path": str(database), "image_path": str(image_dir), "image_names": image_names,
              "camera_model": camera_model, "camera_mode": pycolmap.CameraMode.SINGLE,
              "device": pycolmap.Device.cpu}
    newer = hasattr(pycolmap, "FeatureExtractionOptions")
    extraction = pycolmap.FeatureExtractionOptions() if newer else pycolmap.SiftExtractionOptions()
    extraction.num_threads = threads
    extraction.use_gpu = False
    kwargs["extraction_options" if newer else "sift_options"] = extraction
    start = time.perf_counter()
    pycolmap.extract_features(**kwargs)
    timing["feature_extraction_seconds"] = time.perf_counter()-start
    match_options = pycolmap.FeatureMatchingOptions() if newer else pycolmap.SiftMatchingOptions()
    match_options.num_threads = threads
    match_options.use_gpu = False
    match_kwargs = {"database_path": str(database), "device": pycolmap.Device.cpu,
                    "matching_options" if newer else "sift_options": match_options}
    start = time.perf_counter()
    if matching == "sequential":
        pairing = pycolmap.SequentialPairingOptions() if newer else pycolmap.SequentialMatchingOptions()
        pairing.overlap = 20
        pairing.loop_detection = False
        match_kwargs["pairing_options" if newer else "matching_options"] = pairing
        pycolmap.match_sequential(**match_kwargs)
    elif matching == "exhaustive":
        pycolmap.match_exhaustive(**match_kwargs)
    else:
        raise ValueError("Unknown COLMAP matching strategy")
    timing["matching_seconds"] = time.perf_counter()-start
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    if hasattr(options, "random_seed"):
        options.random_seed = seed
    elif not hasattr(pycolmap, "set_random_seed"):
        raise RuntimeError("pycolmap lacks a supported seed interface")
    if hasattr(options, "ba_use_gpu"):
        options.ba_use_gpu = False
    start = time.perf_counter()
    models = pycolmap.incremental_mapping(database_path=str(database), image_path=str(image_dir),
                                          output_path=str(work / "models"), options=options)
    timing["mapping_seconds"] = time.perf_counter()-start
    if not models:
        raise RuntimeError("COLMAP could not initialize a connected reconstruction")
    counts = {str(key): int(value.num_reg_images()) for key, value in models.items()}
    # 按注册相机数、点数及固定编号选连通分量，不依据测试 PSNR 挑选重建结果。
    best_key = max(models, key=lambda key: (models[key].num_reg_images(), models[key].num_points3D(), -int(key)))
    exported = work / "selected_text"
    exported.mkdir()
    models[best_key].write_text(str(exported))
    result = read_colmap_text(exported)
    return result, {"pycolmap_version": pycolmap.__version__, "device": "cpu", "threads": threads, "seed": seed,
                    "seed_interfaces": {"global": hasattr(pycolmap, "set_random_seed"), "mapper": hasattr(options, "random_seed")},
                    "matching": matching, "camera_mode": "SINGLE", "camera_model": camera_model,
                    "model_registered_counts": counts, "selected_model_id": str(best_key),
                    "input_intrinsics": "estimated_from_RGB_exif_or_default_not_reference",
                    "extraction_options": json_safe_options(extraction.todict()),
                    "matching_options": json_safe_options(match_options.todict()),
                    "mapping_options": json_safe_options(options.todict())}


# 总入口先冻结配置、训练图和权重来源，再写出 dataset/ 与初始化完成收据。
# 输出目录不匹配时直接拒绝复用，避免不同设置的模型被当作同一次实验。
def run_initialization(method: str, scene: str, output: Path, prepared_root: Path | None = None,
                       diagnostic: bool = False, root: Path = ROOT, threads: int = 4,
                       colmap_matching: str = "exhaustive", config_path: Path | None = None,
                       colmap_camera_model: str | None = None) -> dict:
    if method not in METHODS or threads < 1:
        raise ValueError("Invalid method or thread budget")
    scene = canonical_scene(scene)
    root, output = Path(root), Path(output)
    prepared_root = Path(prepared_root) if prepared_root else root / "data/prepared"
    config_path = Path(config_path) if config_path is not None else root / "configs/part1.json"
    config = load_json(config_path)
    config_hash = sha256(config_path)
    camera_model = colmap_camera_model or config.get("colmap", {}).get("camera_model", "PINHOLE")
    if camera_model not in COLMAP_CAMERA_MODELS:
        raise ValueError("COLMAP initialization requires PINHOLE or SIMPLE_PINHOLE")
    if colmap_camera_model is not None and method != "colmap":
        raise ValueError("--colmap-camera-model only applies to COLMAP initialization")
    options = {"threads": threads, "seed": int(config.get("seed", 2026)),
               "colmap_matching": colmap_matching if method == "colmap" else None,
               "colmap_camera_model": camera_model if method == "colmap" else None}
    source_path, source_manifest, paths = select_training_images(prepared_root, scene, diagnostic)
    if output.exists() and any(output.iterdir()):
        complete_path = output / "init_complete.json"
        if complete_path.exists():
            complete = load_json(complete_path)
            saved = load_json(output / "dataset/manifest.json")
            if (saved["method"] == method and saved["scene"] == scene and saved["diagnostic"] == diagnostic and
                    saved["source_manifest_sha256"] == sha256(source_path)):
                if saved.get("config_sha256") != config_hash:
                    raise ValueError("Completed initialization config SHA-256 differs; use a fresh output directory")
                saved_options = dict(saved.get("initialization_options", {}))
                # Earlier receipts predate this explicit option and always used PINHOLE.
                saved_options.setdefault("colmap_camera_model", "PINHOLE" if method == "colmap" else None)
                if saved_options != options:
                    raise ValueError("Completed initialization matching/threads/seed/camera-model options differ")
                if complete.get("status") != "complete" or complete.get("dataset_manifest_sha256") != sha256(output / "dataset/manifest.json"):
                    raise ValueError("Completed initialization manifest receipt is missing or changed")
                image_dir = output / "dataset/images"
                actual_names = {p.relative_to(image_dir).as_posix() for p in image_dir.rglob("*") if p.is_file()}
                expected_frames = [{"name": path.name, "sha256": sha256(path)} for path in paths]
                if saved.get("frames") != expected_frames or actual_names != {p.name for p in paths}:
                    raise ValueError("Completed initialization RGB membership changed")
                for frame in expected_frames:
                    if sha256(image_dir / frame["name"]) != frame["sha256"]:
                        raise ValueError(f"Completed initialization RGB hash mismatch: {frame['name']}")
                for item in complete["model_files"]:
                    if sha256(output / item["path"]) != item["sha256"]:
                        raise ValueError("Completed initializer output changed")
                details_path = output / "initialization_details.json"
                if complete.get("initialization_details_sha256") != sha256(details_path):
                    raise ValueError("Completed initialization provenance receipt changed")
                if method != "colmap":
                    details = load_json(details_path)
                    vendor = _vendor("vggt" if method == "vggt" else "vggt-omega", root)
                    if vendor["commit"] != details.get("vendor", {}).get("commit"):
                        raise ValueError("Completed initialization uses a different vendor commit")
                    checkpoint = root / config[method]["checkpoint"]
                    metadata = {"bytes": checkpoint.stat().st_size, "mtime_ns": checkpoint.stat().st_mtime_ns}
                    if details.get("checkpoint_stat") != metadata:
                        raise ValueError("Checkpoint file metadata changed; select a fresh initialization output")
                    if config[method].get("sha256") and config[method]["sha256"] != details.get("checkpoint_sha256"):
                        raise ValueError("Completed initialization uses a different checkpoint digest")
                return complete
        raise FileExistsError(f"Use a fresh output directory; incomplete/different run exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    timing = {"unit": "seconds", "method": method, "status": "running"}
    started = time.perf_counter()
    try:
        image_dir = output / "dataset/images"
        image_dir.mkdir(parents=True)
        for path in paths:
            try:
                os.link(path, image_dir / path.name)
            except OSError:
                shutil.copyfile(path, image_dir / path.name)
        manifest = {"schema_version": 1, "split": "train", "diagnostic": bool(diagnostic),
                    "diagnostic_name": "smoke8" if diagnostic else None, "scene": scene, "method": method,
                    "frames": [{"name": path.name, "sha256": sha256(path)} for path in paths],
                    "input_names": [path.name for path in paths],
                    "source_manifest_sha256": sha256(source_path), "protocol_hash": source_manifest["protocol_hash"],
                    "config_sha256": config_hash, "seed": options["seed"], "initialization_options": options,
                    "test_rgb_used_for_initialization": False, "reference_pose_or_K_used": False}
        atomic_json(output / "dataset/manifest.json", manifest)
        atomic_json(output / "manifest.json", manifest)
        if method == "colmap":
            model, details = initialize_colmap(image_dir, output / "colmap_work", threads, timing, colmap_matching,
                                                seed=options["seed"], camera_model=camera_model)
        else:
            model, details = initialize_neural(method, [image_dir / p.name for p in paths], config, root, timing)
        registered = sorted(model.poses_by_name())
        if not set(registered) <= {p.name for p in paths}:
            raise ValueError("Initializer returned an unselected/held-out camera")
        atomic_json(output / "initialization_details.json", details)
        # 覆盖率保留 attempted 与 registered 两种集合。注册失败也是结果，不能只报告成功部分的比例。
        coverage = {"input_frames": len(paths), "registered_frames": len(registered),
                    "registration_rate": len(registered)/len(paths), "registered_names": registered,
                    "missing_names": sorted({p.name for p in paths}-set(registered)), "point_count": len(model.points3D)}
        atomic_json(output / "registration.json", coverage)
        if len(registered) < 3 or not model.points3D:
            raise RuntimeError("Initializer requires >=3 registered cameras and a nonempty point cloud for training")
        # Preserve every attempted RGB; native COLMAP/3DGS readers use registered
        # images from the sparse model. Missing registration stays visible.
        dataset_manifest = {**manifest, "registered_names": registered,
                            "registration_rate": coverage["registration_rate"]}
        atomic_json(output / "dataset/manifest.json", dataset_manifest)
        start = time.perf_counter()
        # 三路都导出 cameras/images/points3D.txt，供同一个标准 3DGS 训练适配器读取。
        # 重新读回检查数量只是接口检查，不能替代独立的相机投影/官方复现验证。
        sparse = output / "dataset/sparse/0"
        write_colmap_text(sparse, model)
        # Re-read exported camera/point counts to catch malformed handoffs.
        check = read_colmap_text(sparse)
        if len(check.images) != len(model.images) or len(check.points3D) != len(model.points3D):
            raise RuntimeError("COLMAP text export verification failed")
        timing["export_seconds"] = time.perf_counter()-start
        timing.update({"status": "complete", "total_wall_seconds": time.perf_counter()-started})
        atomic_json(output / "timing.json", timing)
        complete = {"schema_version": 1, "status": "complete", "method": method, "scene": scene,
                    "diagnostic": bool(diagnostic), "dataset": str(output / "dataset"), **coverage,
                    "dataset_manifest_sha256": sha256(output / "dataset/manifest.json"),
                    "initialization_details_sha256": sha256(output / "initialization_details.json"),
                    "model_files": [{"path": (Path("dataset/sparse/0") / name).as_posix(), "sha256": sha256(sparse / name)}
                                    for name in ("cameras.txt", "images.txt", "points3D.txt")]}
        atomic_json(output / "init_complete.json", complete)
        return complete
    except Exception as exc:
        message = str(exc)
        timing.update({"status": "failed", "total_wall_seconds": time.perf_counter()-started})
        atomic_json(output / "timing.json", timing)
        atomic_json(output / "init_failed.json", {"type": type(exc).__name__, "message": message,
                    "out_of_memory": "out of memory" in message.lower(), "input_frames": len(paths),
                    "frames_were_automatically_reduced": False, "traceback": traceback.format_exc()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--diagnostic", nargs="?", const="smoke8", choices=["smoke8"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepared-root", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--colmap-matching", choices=["exhaustive", "sequential"], default="exhaustive")
    parser.add_argument("--colmap-camera-model", choices=COLMAP_CAMERA_MODELS,
                        help="Explicit calibration prior; defaults to config colmap.camera_model, then PINHOLE. "
                             "Changing this requires a fresh output and separate experiment identity.")
    parser.add_argument("--config", type=Path, help="Explicit frozen initializer config; defaults to configs/part1.json")
    args = parser.parse_args(argv)
    output = args.output or ROOT / "runs" / canonical_scene(args.scene) / args.method
    result = run_initialization(args.method, args.scene, output, args.prepared_root,
                                bool(args.diagnostic), threads=args.threads, colmap_matching=args.colmap_matching,
                                config_path=args.config, colmap_camera_model=args.colmap_camera_model)
    print(f"Initialization complete: {result['registered_frames']}/{result['input_frames']} cameras, {result['point_count']} points")


if __name__ == "__main__":
    main()
