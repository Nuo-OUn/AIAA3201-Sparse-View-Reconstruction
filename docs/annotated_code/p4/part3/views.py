# 初学者注释镜像｜原始文件：p4/part3/views.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 闭环生成接口：从指定父 GS 渲染 RGB/深度，调用 GeoQuery，再记录生成图、置信度与完整来源。

"""Fresh per-round standard-GS rendering and pinned official GeoQuery inference."""
from __future__ import annotations

import contextlib
import importlib
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.geometry import invert_pose
from p4.part3 import (GEOQUERY_COMMIT, GEOQUERY_FILE, GEOQUERY_SHA256, SD_REVISION, check_files,
                     checkpoint_info, digest, immutable_inputs, query_views, supported_confidence,
                     validate_round_parent, validate_sparse)


def save_rgb(path, rgb):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    temporary = path.with_suffix(".partial.png")
    Image.fromarray(pixels).save(temporary)
    temporary.replace(path)


def save_array(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, array, allow_pickle=False)
    temporary.replace(path)


# 把同一真实相机的 RGB 重采样到统一 K；OpenCV 用整数像素中心，所以投影前后要与 COLMAP 的 0.5 约定换算。
# 越界黑边有单独 valid mask，不能被当作有效参考观测。
def warp_reference(rgb, source_k, target_k, width, height):
    """Resample real RGB at the same pose into a common full K for GeoQuery.

    OpenCV remap uses integer pixel centers; all stored K use COLMAP centers.
    Pixels outside the real photograph are masked out of geometry/confidence.
    """
    import cv2
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.stack([x + .5, y + .5, np.ones_like(x)], -1)
    source = pixels @ (np.asarray(source_k) @ np.linalg.inv(target_k)).T
    u, v = source[..., 0] - .5, source[..., 1] - .5
    valid = (u >= 0) & (u <= rgb.shape[1] - 1) & (v >= 0) & (v <= rgb.shape[0] - 1)
    image = cv2.remap(rgb, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return image, valid


# 这里显式计算相机 z 深度：先渲染 opacity 与加权 z，再用 alpha 归一化。
# 不能把原生光栅器叫 depth 的逆深度输出直接当 GeoQuery 的相机 z 输入。
def render_geometry(backend, gaussians, view):
    """Render RGB, accumulated opacity and opacity-normalized expected camera-z.

    Native rasterizer 'depth' is inverse depth and is deliberately not treated
    as metric camera-z. Two override-color passes compute alpha and E[z].
    Normalize z before rendering because native render clamps colors to [0,1].
    """
    from p4.train import build_render_camera, default_pipeline
    torch = backend.torch
    camera = build_render_camera(view["w2c"], view["K"], view["width"], view["height"], torch)
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        rgb = backend.render(camera, gaussians, default_pipeline(), background, use_trained_exp=False)["render"]
        alpha = backend.render(camera, gaussians, default_pipeline(), background,
                               override_color=torch.ones_like(gaussians.get_xyz), use_trained_exp=False)["render"][0]
        pose = torch.as_tensor(view["w2c"], device="cuda", dtype=torch.float32)
        z = (gaussians.get_xyz @ pose[:3, :3].T + pose[:3, 3])[:, 2].clamp_min(0)
        # override_color 被渲染器截断到 [0,1]；先将 z 除以最大值，渲染后再乘回，避免远点全部被截为 1。
        scale = z.max().clamp_min(1e-6)
        colors = (z / scale)[:, None].repeat(1, 3).contiguous()
        numerator = backend.render(camera, gaussians, default_pipeline(), background,
                                   override_color=colors, use_trained_exp=False)["render"][0] * scale
        depth = torch.where(alpha > 1e-6, numerator / alpha.clamp_min(1e-6), 0)
        arrays = [rgb.permute(1, 2, 0), depth, alpha]
        result = [value.detach().cpu().numpy() for value in arrays]
    if not all(np.isfinite(value).all() for value in result):
        raise FloatingPointError("Nonfinite current-model render")
    return result


# 生成阶段的父模型必须是完成且哈希匹配的稀疏场景 checkpoint；查询视角仅由估计训练相机插值。
def render_round(args, cfg):
    from p4.train import load_backend, _restore_gaussian_parameters
    started = time.perf_counter()
    dataset, output, parent = Path(args.dataset), Path(args.output), Path(args.parent)
    model, fingerprint, manifest = validate_sparse(dataset)
    receipt = checkpoint_info(parent)
    validate_round_parent(args.round, args.branch, receipt["iteration"], cfg)
    if receipt["dataset_fingerprint"] != fingerprint:
        raise ValueError("Generation parent belongs to different sparse data")
    max_candidates = (3 if args.round == 1 else 4) * (len(model.images) - 1)
    queries = query_views(model, manifest, min(cfg["queries_per_round"], max_candidates), args.round)
    inputs = {"dataset_fingerprint": fingerprint, "source_part2_protocol_hash": manifest["source_part2_protocol_hash"],
              "parent_checkpoint_sha256": sha256(parent), "parent_iteration": receipt["iteration"],
              "parent": str(parent.resolve()), "round": args.round, "branch": args.branch,
              "seed": args.seed, "config_hash": digest(cfg), "implementation_sha256": sha256(Path(__file__)),
              "target_source": "estimated_sparse_training_camera_interpolation", "reference_poses_used": False}
    immutable_inputs(output, inputs)
    if (output / "rendered.json").is_file():
        result = load_json(output / "rendered.json")
        check_files(output, result["files"])
        return result
    backend = load_backend()
    torch = backend.torch
    payload = torch.load(parent, map_location="cpu", weights_only=False)
    gaussians = backend.GaussianModel(3)
    # Rendering requires model parameters only; optimizer/RNG remain in parent.
    captured = _restore_gaussian_parameters(torch, payload["gaussians"])
    (gaussians.active_sh_degree, gaussians._xyz, gaussians._features_dc, gaussians._features_rest,
     gaussians._scaling, gaussians._rotation, gaussians._opacity) = captured[:7]
    by_name = {im.name: im for im in model.images.values()}
    entries, files = [], {}
    for query in queries:
        row_path = output / query["id"] / "render.json"
        if row_path.is_file():
            row = load_json(row_path)
            check_files(output, row["files"])
            entries.append(row["view"])
            files.update(row["files"])
            continue
        # 先把输出尺寸变为 8 的倍数并同步缩放 K，避免 GeoQuery 内部隐式 resize 改变投影关系。
        # Avoid hidden GeoQuery.sample resizing, and transform K at the same time.
        width, height = query["width"], query["height"]
        qw, qh = width - width % 8, height - height % 8
        if min(qw, qh) < 64:
            raise ValueError("GeoQuery requires at least 64 pixels on each axis")
        query = {**query, "width": qw, "height": qh,
                 "K": (np.diag([qw / width, qh / height, 1]) @ query["K"]).tolist()}
        local_files, references = {}, []
        rgb, depth, alpha = render_geometry(backend, gaussians, query)
        prefix = query["id"]
        save_rgb(output / prefix / "render.png", rgb)
        for name, value in (("depth", depth), ("alpha", alpha)):
            save_array(output / prefix / f"{name}.npy", value)
        # 参考 RGB 来自真实训练图；参考深度则来自当前父 GS 在同一估计相机上的渲染。
        # 这是已声明的项目适配，不等价于官方示例的预计算参考深度来源。
        for i, name in enumerate(query["references"]):
            image = by_name[name]
            source_camera = model.cameras[image.camera_id]
            reference_view = {**query, "w2c": image.w2c.tolist()}
            _, ref_depth, ref_alpha = render_geometry(backend, gaussians, reference_view)
            real = np.asarray(Image.open(dataset / "images" / name).convert("RGB"), dtype=np.float32) / 255.
            real, valid = warp_reference(real, source_camera.K, query["K"], qw, qh)
            ref_depth, ref_alpha = ref_depth * valid, ref_alpha * valid
            save_rgb(output / prefix / f"ref{i}.png", real)
            save_array(output / prefix / f"ref{i}_depth.npy", ref_depth)
            save_array(output / prefix / f"ref{i}_alpha.npy", ref_alpha)
            references.append({"name": name, "source_rgb_sha256": sha256(dataset / "images" / name),
                               "w2c": image.w2c.tolist(), "K": query["K"], "prefix": f"{prefix}/ref{i}"})
        for path in (output / prefix).iterdir():
            if path.suffix in (".png", ".npy"):
                local_files[path.relative_to(output).as_posix()] = sha256(path)
        view = {**query, "reference_views": references, "rgb": f"{prefix}/render.png",
                "depth": f"{prefix}/depth.npy", "alpha": f"{prefix}/alpha.npy"}
        atomic_json(row_path, {"view": view, "files": local_files})
        entries.append(view)
        files.update(local_files)
        # 渲染按完整视图收据接续，时间用尽时在视图边界暂停；半个视图不作为已完成证据。
        if len(entries) < len(queries) and time.perf_counter() - started >= args.max_seconds:
            atomic_json(output / "render_status.json", {"status": "paused_at_safe_boundary", "views": len(entries), "expected": len(queries)})
            return {"status": "paused_at_safe_boundary"}
    result = {"status": "complete", "inputs": inputs, "views": entries, "files": files,
              "requested_queries": cfg["queries_per_round"], "actual_queries": len(entries),
              "depth_convention": "current_GS_opacity_normalized_expected_camera_z_same_estimated_scale",
              "process_seconds": time.perf_counter() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated()}
    atomic_json(output / "rendered.json", result)
    return result


# 在生成前核验本地权重/源码来源；CPU 准备阶段应先下载好资产，GPU 任务不应等待下载。
def verify_assets():
    root = ROOT / "weights/geoquery"
    receipt = load_json(root / "verified.json")
    if receipt.get("status") != "verified":
        raise ValueError("Public diffusion weights require a successful CPU verification receipt")
    files = receipt["files"]
    if isinstance(files, list):
        if receipt.get("asset_lock_sha256") != sha256(ROOT / "configs/later_assets.lock.json"):
            raise ValueError("GeoQuery asset receipt is for a different frozen asset lock")
        for item in files:
            path = ROOT / item["path"]
            if not path.resolve().is_relative_to(root.resolve()) or sha256(path) != item["sha256"]:
                raise ValueError("Changed GeoQuery asset")
            if item["repo"] == "stabilityai/sd-turbo" and item["revision"] != SD_REVISION:
                raise ValueError("SD-Turbo base revision differs from the pinned protocol")
    else:
        check_files(root, files)
    if sha256(root / GEOQUERY_FILE) != GEOQUERY_SHA256:
        raise ValueError("Official GeoQuery checkpoint hash mismatch")
    # The verification timestamp may change during a read-only CPU recheck;
    # bind provenance to asset bytes/revisions, not that administrative field.
    return root, digest({"files": files, "asset_lock_sha256": receipt.get("asset_lock_sha256"),
                         "geoquery_sha256": GEOQUERY_SHA256, "sd_turbo_revision": SD_REVISION})


# 调用锁定的上游 GeoQuery，模型 ID 重定向至核验过的本地缓存；重定向不代表重新实现生成器。
def load_geoquery(cfg, verified_root=None):
    """Run the real upstream model, redirecting hardcoded public model ids locally."""
    root = verified_root
    if root is None:
        root, _ = verify_assets()
    vendor = ROOT / cfg["geoquery"]["vendor"]
    commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(vendor), "diff", "--name-only", "HEAD"], text=True).strip()
    if commit != GEOQUERY_COMMIT or changed:
        raise ValueError("GeoQuery vendor must match the pristine pinned source")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(vendor / "src"))
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires an allocated HPC CUDA GPU")
    model = importlib.import_module("model")
    unet = importlib.import_module("geoquery_unet")
    classes = [model.AutoTokenizer, model.CLIPTextModel, model.AutoencoderKL,
               model.DDPMScheduler, unet.UNet2DConditionModel]
    patches = []
    for cls in classes:
        original = cls.from_pretrained
        own = cls.__dict__.get("from_pretrained")
        def local_loader(cls_, identifier, *args, _original=original, **kwargs):
            if identifier != "stabilityai/sd-turbo":
                raise ValueError("Unexpected model requested by GeoQuery")
            return _original(str(root / "sd-turbo"), *args, local_files_only=True, **kwargs)
        cls.from_pretrained = classmethod(local_loader)
        patches.append((cls, own))
    original_load = torch.load
    def trusted_load(filename, *args, **kwargs):
        if Path(filename).resolve() != (root / GEOQUERY_FILE).resolve():
            return original_load(filename, *args, **kwargs)
        kwargs["weights_only"] = False  # trusted public bytes verified above, PyTorch >=2.6
        state = original_load(filename, *args, **kwargs)
        if "state_dict_geo_modules" not in state:
            raise ValueError("Checkpoint lacks trained geometry modules; random fallback forbidden")
        return state
    torch.load = trusted_load
    try:
        geo = model.GeoQuery(pretrained_path=str(root / GEOQUERY_FILE), timestep=cfg["geoquery"]["timestep"],
                             neighborhood_size=cfg["geoquery"]["neighborhood_size"],
                             low_res_only=cfg["geoquery"]["low_res_only"])
        geo.set_eval()
        return geo
    finally:
        torch.load = original_load
        for cls, own in patches:
            if own is None:
                delattr(cls, "from_pretrained")
            else:
                cls.from_pretrained = own


# 生成输入包含父模型和渲染清单哈希。每轮输出独立目录，不能把上一轮图当新一轮闭环产物。
def generate_round(args, cfg):
    started = time.perf_counter()
    rendered, output = Path(args.rendered), Path(args.output)
    source = load_json(rendered / "rendered.json")
    if source["status"] != "complete":
        raise ValueError("Generation requires complete current-round rendering")
    if source["inputs"]["config_hash"] != digest(cfg) or source["inputs"]["seed"] != args.seed:
        raise ValueError("Generation seed/config differs from its immutable rendering protocol")
    check_files(rendered, source["files"])
    inputs = {**source["inputs"], "rendered_manifest_sha256": sha256(rendered / "rendered.json"),
              "generation_seed": args.seed, "generator": "self_render" if args.branch == "C5" else "GeoQuery",
              "generation_implementation_sha256": sha256(Path(__file__))}
    if args.branch != source["inputs"]["branch"] or args.round != source["inputs"]["round"]:
        raise ValueError("Branch/round differs from the render inputs")
    if args.branch != "C5":
        verified_root, inputs["asset_receipt_sha256"] = verify_assets()
    immutable_inputs(output, inputs)
    if (output / "generated.json").exists():
        result = load_json(output / "generated.json")
        check_files(output, result["files"])
        return result
    geo, torch = None, None
    entries, files = [], {}
    settings = cfg["confidence"]
    for index, view in enumerate(source["views"]):
        receipt_path = output / view["id"] / "generated.json"
        if receipt_path.exists():
            item = load_json(receipt_path)
            check_files(output, item["files"])
            entries.append(item["view"])
            files.update(item["files"])
            continue
        row_started = time.perf_counter()
        rgb = Image.open(rendered / view["rgb"]).convert("RGB")
        references = []
        for ref in view["reference_views"]:
            references.append({**ref, "rgb": np.asarray(Image.open(rendered / f"{ref['prefix']}.png"), dtype=float) / 255,
                               "depth": np.load(rendered / f"{ref['prefix']}_depth.npy", allow_pickle=False),
                               "alpha": np.load(rendered / f"{ref['prefix']}_alpha.npy", allow_pickle=False)})
        reference = references[0 if view["fraction"] <= .5 else 1]
        if not np.any(reference["depth"] > 0):
            raise ValueError(f"Missing valid reference depth for {view['id']}; unchanged-image fallback forbidden")
        # 每张查询图的种子由实验 seed、轮次和编号决定；按视图恢复时仍会生成同一约定的随机输入。
        seed = int(args.seed + args.round * 10000 + index)
        if args.branch == "C5":
            restored, diffusion_seconds = rgb.copy(), 0.
        else:
            if geo is None:
                geo = load_geoquery(cfg, verified_root)
                torch = importlib.import_module("torch")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # GeoQuery 原生接口使用整数中心 K 与 c2w；本项目保存的是 COLMAP 中心 K 与 w2c，因此两处显式转换。
            k = np.array(view["K"], dtype=np.float32)
            k[:2, 2] -= .5  # official GeoQuery uses integer-centered meshgrid
            restored, diffusion_seconds = geo.sample(
                target_image=rgb, reference_image=Image.fromarray(np.rint(reference["rgb"] * 255).astype(np.uint8)),
                reference_depth=reference["depth"].astype(np.float32), K=k,
                reference_pose=invert_pose(reference["w2c"]).astype(np.float32),
                target_pose=invert_pose(view["w2c"]).astype(np.float32), prompt=cfg["geoquery"]["prompt"])
            if restored.size != rgb.size or np.array_equal(np.asarray(restored), np.asarray(rgb)):
                raise ValueError("GeoQuery returned unchanged RGB or an invalid shape; not a valid restoration")
        pixels = np.asarray(restored, dtype=np.float32) / 255
        # 用当前几何和真实 RGB 计算支持度。C1 保留全一权重；C2 使用支持度并可能整张拒绝。
        # shared R1 的配对来源由已批准修复流程另行固化，不能仅从本通用生成函数推断两分支图片天然相同。
        confidence = supported_confidence(pixels, np.load(rendered / view["depth"], allow_pickle=False),
                                          np.load(rendered / view["alpha"], allow_pickle=False), view["K"], view["w2c"],
                                          references, settings["depth_tolerance"], settings["color_sigma"], settings["minimum_alpha"])
        accepted = (float(confidence.mean()) >= settings["minimum_mean"] and
                    float(np.mean(confidence > 0)) >= settings["minimum_supported_fraction"])
        # C1 is deliberately uniform. C3 controls C2's loop with the same filter.
        use_confidence = args.branch in ("C2", "C3", "C4")
        accepted = accepted if use_confidence else True
        weights = confidence if use_confidence else np.ones_like(confidence)
        if not accepted:
            weights = np.zeros_like(weights)
        prefix = view["id"]
        save_rgb(output / prefix / "pseudo.png", pixels)
        save_array(output / prefix / "confidence.npy", confidence)
        save_array(output / prefix / "weights.npy", weights)
        local_files = {f"{prefix}/{name}": sha256(output / prefix / name)
                       for name in ("pseudo.png", "confidence.npy", "weights.npy")}
        # 每张图记录参考名称、种子、耗时和父 checkpoint 哈希，用于追踪后续 loss 到底用了哪次生成。
        entry = {"id": view["id"], "w2c": view["w2c"], "K": view["K"], "width": view["width"], "height": view["height"],
                 "rgb": f"{prefix}/pseudo.png", "weights": f"{prefix}/weights.npy", "accepted": accepted,
                 "confidence_mean": float(confidence.mean()), "supported_fraction": float(np.mean(confidence > 0)),
                 "seed": seed, "diffusion_seconds": float(diffusion_seconds), "process_seconds": time.perf_counter() - row_started,
                 "reference_names": view["references"], "conditioning_reference": reference["name"],
                 "parent_checkpoint_sha256": inputs["parent_checkpoint_sha256"]}
        atomic_json(receipt_path, {"view": entry, "files": local_files})
        entries.append(entry)
        files.update(local_files)
        if len(entries) < len(source["views"]) and time.perf_counter() - started >= args.max_seconds:
            atomic_json(output / "generation_status.json", {"status": "paused_at_safe_boundary", "views": len(entries), "expected": len(source["views"])})
            return {"status": "paused_at_safe_boundary"}
    result = {"status": "complete", "inputs": inputs, "views": entries, "files": files,
              "generated_count": len(entries), "accepted_count": sum(row["accepted"] for row in entries),
              "all_rejected": not any(row["accepted"] for row in entries),
              "diffusion_seconds": sum(row["diffusion_seconds"] for row in entries),
              "process_seconds": time.perf_counter() - started,
              "peak_gpu_bytes": None if torch is None else torch.cuda.max_memory_allocated()}
    atomic_json(output / "generated.json", result)
    return result
