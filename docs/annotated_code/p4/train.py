# 初学者注释镜像｜原始文件：p4/train.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# Part 1 训练适配层：调用锁定版本的官方 3DGS，保留完整 K，并保存可安全恢复的作业状态。

"""Train the pinned reference 3DGS with full intrinsics and resumable state.

The renderer, Gaussian representation, losses, optimizer, learning-rate
schedule and density-control functions come from the original implementation.
This adapter supplies a train-only dataset and records job-boundary state.
Exposure compensation, depth supervision, anti-aliasing and GUI are disabled.
No training-set metric is labelled as a held-out evaluation metric.

Run ``python -m p4.train --help`` for command-line arguments. Checkpoints are
trusted local artifacts and must never be loaded from an untrusted party.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from p4.common import ROOT, atomic_json, sha256
from p4.geometry import (
    as_homogeneous, image_affine, intrinsics_after_affine,
    projection_matrix_from_k, read_colmap_text,
)

GS_COMMIT = "54c035f7834b564019656c3e3fcc3646292f727d"
CHECKPOINT_VERSION = 1


# 真正的高斯表示、光栅化器、损失、Adam 和增密来自 vendor 官方代码；这里负责数据接口和安全恢复。
# 核验 commit 且拒绝已改动 vendor 源码，防止环境里同名 utils/scene 包被误导入。
def load_backend(vendor=None):
    """Import the exact reference implementation without modifying vendor files.

    Returns modules plus GaussianModel/render/Scene for reuse by independent
    held-out evaluation. Call in a fresh process to avoid top-level ``utils``
    packages from other geometry repositories shadowing the GS implementation.
    """
    vendor = Path(vendor or ROOT / "vendor/gaussian-splatting").resolve()
    if not (vendor / "scene/gaussian_model.py").is_file():
        raise FileNotFoundError(f"3DGS vendor is missing: {vendor}")
    commit = subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
    if commit != GS_COMMIT:
        raise RuntimeError(f"3DGS commit must be {GS_COMMIT}, found {commit}")
    changes = subprocess.check_output(
        ["git", "-C", str(vendor), "diff", "--name-only", "HEAD", "--", "*.py", "*.cu", "*.h"], text=True
    ).strip()
    if changes:
        raise RuntimeError("Vendor source has modifications; retain the pinned source and use runtime adapters")
    for name in ("scene", "utils", "arguments", "gaussian_renderer"):
        existing = sys.modules.get(name)
        source = getattr(existing, "__file__", None)
        if source and not Path(source).resolve().is_relative_to(vendor):
            raise RuntimeError(f"Conflicting imported module {name}; train/evaluate in a fresh Python process")
    sys.path.insert(0, str(vendor))
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("The original 3DGS backend requires an allocated CUDA GPU")
    arguments = importlib.import_module("arguments")
    scene = importlib.import_module("scene")
    renderer = importlib.import_module("gaussian_renderer")
    camera_utils = importlib.import_module("utils.camera_utils")
    losses = importlib.import_module("utils.loss_utils")
    return SimpleNamespace(
        torch=torch, arguments=arguments, scene_module=scene, camera_utils=camera_utils,
        Scene=scene.Scene, GaussianModel=scene.GaussianModel, render=renderer.render,
        losses=losses, vendor=vendor, commit=commit,
    )


# 训练图片缩放后必须同步更新完整 K；仅改 FoV 会漏掉偏心主点造成的投影偏差。
def set_camera_intrinsics(camera, intrinsics, torch_module=None):
    """Replace an existing reference Camera's projection with a complete K.

    K is for the Camera's current resolution and uses first pixel center 0.5.
    Focal lengths are also reflected in FoV, needed by CUDA covariance projection.
    """
    torch = torch_module or importlib.import_module("torch")
    k = np.asarray(intrinsics, dtype=float)
    width, height = camera.image_width, camera.image_height
    camera.FoVx = 2 * math.atan(width / (2 * k[0, 0]))
    camera.FoVy = 2 * math.atan(height / (2 * k[1, 1]))
    camera.K = k.copy()
    projection = projection_matrix_from_k(k, width, height, camera.znear, camera.zfar)
    camera.projection_matrix = torch.as_tensor(
        projection, dtype=camera.world_view_transform.dtype, device=camera.world_view_transform.device
    ).transpose(0, 1).contiguous()
    camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
    return camera


@contextlib.contextmanager
# 临时替换官方 loadCam，仅在创建 Scene 时提供完整 K，离开 with 块就恢复原函数。
def full_k_camera_adapter(backend, model):
    """Patch native loadCam during Scene creation to retain full K at every scale."""
    by_name = {image.name: model.cameras[image.camera_id] for image in model.images.values()}
    original_load = backend.camera_utils.loadCam
    original_json = backend.scene_module.camera_to_JSON

    def load_cam(args, camera_id, cam_info, resolution_scale, is_nerf_synthetic, is_test_dataset):
        if is_nerf_synthetic or is_test_dataset or cam_info.is_test:
            raise ValueError("Part 1 training adapter accepts train-only COLMAP images")
        if cam_info.image_name not in by_name:
            raise ValueError("Native loader attempted to use an image outside the training model")
        camera = original_load(args, camera_id, cam_info, resolution_scale, False, False)
        source = by_name[cam_info.image_name]
        affine = image_affine((camera.image_width / source.width, camera.image_height / source.height))
        k = intrinsics_after_affine(source.K, affine)
        return set_camera_intrinsics(camera, k, backend.torch)

    def camera_json(camera_id, cam_info):
        info = original_json(camera_id, cam_info)
        source = by_name[cam_info.image_name]
        info.update({"fx": float(source.K[0, 0]), "fy": float(source.K[1, 1]),
                     "cx": float(source.K[0, 2]), "cy": float(source.K[1, 2]),
                     "K": source.K.tolist(), "pixel_center_convention": "colmap_0.5"})
        return info

    backend.camera_utils.loadCam = load_cam
    backend.scene_module.camera_to_JSON = camera_json
    try:
        yield
    finally:
        backend.camera_utils.loadCam = original_load
        backend.scene_module.camera_to_JSON = original_json


# 评价相机构造只需要位姿、K 和尺寸，不加载目标 RGB；因此渲染路径本身不能拟合测试曝光。
def build_render_camera(w2c, intrinsics, width, height, torch_module=None, near=0.01, far=100.0):
    """Build a full-K render-only camera without reading any target RGB image."""
    torch = torch_module or importlib.import_module("torch")
    pose = as_homogeneous(w2c)
    if pose.ndim != 2:
        raise ValueError("build_render_camera expects one pose")
    camera = SimpleNamespace(
        image_width=int(width), image_height=int(height), znear=float(near), zfar=float(far),
        world_view_transform=torch.as_tensor(pose, dtype=torch.float32, device="cuda").transpose(0, 1).contiguous(),
        image_name="held_out", alpha_mask=None,
    )
    camera.camera_center = camera.world_view_transform.inverse()[3, :3]
    return set_camera_intrinsics(camera, intrinsics, torch)


def default_pipeline():
    """Return baseline renderer options, shared by training and held-out rendering."""
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)


def render_view(backend, gaussians, w2c, intrinsics, width, height, white_background=False):
    """Render a single target camera into a CUDA CHW tensor without exposure fitting."""
    torch = backend.torch
    camera = build_render_camera(w2c, intrinsics, width, height, torch)
    color = 1.0 if white_background else 0.0
    background = torch.full((3,), color, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        return backend.render(camera, gaussians, default_pipeline(), background, use_trained_exp=False)["render"]


# 正式训练前逐张验 RGB，并将相机、点云和名单合成 dataset_fingerprint。
# 相同名字不保证图片相同，所以同时检查内容 SHA256；任何改变都阻止旧断点继续跑。
def validate_training_dataset(dataset):
    """Read a train-only text export and fingerprint its geometry and exact RGBs.

    The image directory must contain exactly the attempted training image names
    in the schema-1 manifest. Registered cameras may be a subset when COLMAP
    fails on some frames; native Scene only loads that registered subset. All
    manifest RGB SHA256s are checked. No other split is mixed into training.
    """
    dataset = Path(dataset).resolve()
    sparse = dataset / "sparse/0"
    if any((sparse / name).exists() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        raise ValueError("Training adapter requires an unambiguous COLMAP text export without binary siblings")
    model = read_colmap_text(sparse)
    if not model.images or not model.points3D:
        raise ValueError("Training requires registered cameras and a nonempty initialization point cloud")
    expected = {im.name for im in model.images.values()}
    if len(expected) != len(model.images):
        raise ValueError("Training image names must be unique")
    image_root = dataset / "images"
    found = {path.relative_to(image_root).as_posix() for path in image_root.rglob("*") if path.is_file()}
    metadata = dataset / "manifest.json"
    if not metadata.is_file():
        raise ValueError("Training dataset requires its schema-1 train manifest.json")
    manifest = json.loads(metadata.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("split") != "train":
        raise ValueError("Training manifest must have schema_version=1 and split=train")
    frames = manifest.get("frames", [])
    named_frames = {frame["name"]: frame for frame in frames}
    attempted = set(named_frames)
    if len(named_frames) != len(frames) or not expected <= attempted:
        raise ValueError("Registered image names are outside manifest training frames or manifest names duplicate")
    if attempted != found:
        raise ValueError(f"Train-only image mismatch: missing={sorted(attempted - found)[:5]}, extra={sorted(found - attempted)[:5]}")
    if attempted.intersection(manifest.get("test_names", [])):
        raise ValueError("A held-out test image is present in the training input")
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(sha256(metadata)))
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        digest.update(name.encode())
        digest.update(bytes.fromhex(sha256(sparse / name)))
    registered_images = {image.name: image for image in model.images.values()}
    for name in sorted(attempted):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("COLMAP image names must remain within the images directory")
        file = image_root / relative
        digest.update(name.encode("utf-8"))
        image_hash = sha256(file)
        if named_frames[name].get("sha256") != image_hash:
            raise ValueError(f"Training image SHA256 does not match manifest: {name}")
        digest.update(bytes.fromhex(image_hash))
        # PIL only loads image metadata here; no additional GPU memory is needed.
        from PIL import Image
        with Image.open(file) as rgb:
            if name in registered_images:
                camera = model.cameras[registered_images[name].camera_id]
                if rgb.size != (camera.width, camera.height):
                    raise ValueError(f"K/image dimensions do not match: {name}")
    # points3D.ply is a derivative, always rebuilt from authoritative text before
    # Scene creation. It must not change the fingerprint on the next job.
    return model, digest.hexdigest()


# points3D.ply 是从文本点云生成的派生缓存；文本文件和其哈希才是训练输入的权威来源。
def _prepare_native_point_cache(model, dataset):
    """Rebuild the native PLY cache atomically from the validated text point cloud."""
    readers = importlib.import_module("scene.dataset_readers")
    points = [point for _, point in sorted(model.points3D.items())]
    xyz = np.stack([point.xyz for point in points])
    rgb = np.stack([point.rgb for point in points])
    path = Path(dataset) / "sparse/0/points3D.ply"
    fd, temporary = tempfile.mkstemp(prefix="points3D.", suffix=".partial.ply", dir=path.parent)
    os.close(fd)
    try:
        readers.storePly(temporary, xyz, rgb)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# 恢复后的张量必须重新成为叶子 Parameter，官方 Adam 才能正确持有和更新这些可训练参数。
def _restore_gaussian_parameters(torch, captured, device="cuda"):
    """Move captured parameters to a device as leaf Parameters, preserving Adam compatibility."""
    captured = list(captured)
    for i in range(1, 7):
        captured[i] = torch.nn.Parameter(captured[i].detach().to(device), requires_grad=True)
    for i in range(7, 10):
        captured[i] = captured[i].to(device)
    return tuple(captured)


# 先完整写临时文件并 fsync，再原子替换 latest.pth；中途退出时保留上一份完整断点。
def _atomic_torch_save(torch, payload, path):
    """Write a checkpoint beside its target, fsync it, then atomically replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_ply(gaussians, path):
    """Save a native reference-3DGS PLY snapshot with atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="point_cloud.", suffix=".partial.ply", dir=path.parent)
    os.close(fd)
    try:
        gaussians.save_ply(temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


# 种子只决定起点；续跑还必须保存当前随机状态。这里同时覆盖 Python、NumPy、Torch 和 CUDA。
def capture_rng(torch):
    """Capture all random streams used by reference camera sampling and densification."""
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(torch, state):
    """Restore RNG streams after Scene construction and optimizer restoration."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


# 无放回相机抽样：每一轮先用完队列中的相机再补满。保存剩余队列才能延续同一张图的采样次序。
def next_camera_index(remaining, count):
    """Match the reference algorithm's random-without-replacement camera sampling."""
    if not remaining:
        remaining.extend(range(count))
    return remaining.pop(random.randint(0, len(remaining) - 1))


# 先读取锁定官方参数默认值，再只设置项目明确声明的输入、迭代预算和禁用项。
# 深度监督、曝光拟合和抗锯齿均关闭；其他学习率/增密参数沿用该版本的默认值。
def _reference_options(backend, args):
    parser = argparse.ArgumentParser(add_help=False)
    model_group = backend.arguments.ModelParams(parser)
    optimization_group = backend.arguments.OptimizationParams(parser)
    defaults = parser.parse_args([])
    defaults.source_path = str(args.dataset)
    defaults.model_path = str(args.output)
    defaults.images = "images"
    defaults.depths = ""
    defaults.resolution = 1
    defaults.data_device = "cpu"
    defaults.eval = False
    defaults.train_test_exp = False
    defaults.white_background = args.white_background
    defaults.iterations = args.iterations
    defaults.depth_l1_weight_init = defaults.depth_l1_weight_final = 0.0
    defaults.exposure_lr_init = defaults.exposure_lr_final = 0.0
    defaults.optimizer_type = "default"
    # All other optimization parameters retain the pinned reference defaults,
    # including position_lr_max_steps=30000 and density-control thresholds.
    return model_group.extract(defaults), optimization_group.extract(defaults)


# 签名包括源文件字节哈希。即便只给生产文件加注释，也会使旧断点签名变化。
# 因此本中文注释版只能阅读，训练和恢复继续运行项目根目录下的原文件。
def _checkpoint_signature(args, fingerprint, backend, optimization):
    return {
        "dataset_fingerprint": fingerprint, "iterations": args.iterations, "seed": args.seed,
        "diagnostic": args.diagnostic, "white_background": args.white_background,
        "vendor_commit": backend.commit, "optimizer": vars(optimization),
        "implementation_sha256": {name: sha256(Path(__file__).with_name(name)) for name in ("train.py", "geometry.py")},
        "torch_version": str(backend.torch.__version__), "cuda_runtime": backend.torch.version.cuda,
        "pixel_center_convention": "colmap_0.5", "loss": "reference_l1_plus_ssim",
        "exposure": False, "depth_supervision": False, "antialiasing": False,
        "snapshot_boundary": "after_backward_before_density_control_and_optimizer",
    }


# “存在 latest.pth”不代表能续跑；配置、帧顺序和剩余相机队列全部一致才允许恢复。
def _assert_resume_compatible(payload, signature, camera_order):
    if payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version; native incomplete checkpoints cannot be resumed here")
    if payload.get("signature") != signature:
        raise ValueError("Resume requires unchanged dataset, seed, total iteration budget and training protocol")
    if payload.get("camera_order") != camera_order:
        raise ValueError("Camera order changed; refusing to resume with a different random sampling stream")
    remaining = payload.get("remaining_camera_indices")
    if not isinstance(remaining, list) or len(set(remaining)) != len(remaining):
        raise ValueError("Checkpoint camera sampling state is invalid")
    if any(not isinstance(i, int) or not 0 <= i < len(camera_order) for i in remaining):
        raise ValueError("Checkpoint contains an invalid camera index")


def train(args):
    """Run native optimization with explicit safe boundaries and complete continuation state."""
    process_start = time.perf_counter()
    args.dataset, args.output = Path(args.dataset).resolve(), Path(args.output).resolve()
    if args.iterations < 1 or args.checkpoint_every < 1 or (args.max_seconds is not None and args.max_seconds <= 0):
        raise ValueError("Iterations, checkpoint interval and max-seconds must be positive")
    if args.iterations < 7000 and not args.diagnostic:
        raise ValueError("Runs shorter than 7000 iterations must explicitly use --diagnostic")
    checkpoints = set(args.checkpoint_iterations or [1000, 3000, 7000, 15000, 30000])
    if any(i < 1 for i in checkpoints):
        raise ValueError("Snapshot iteration numbers must be positive")
    checkpoints = {i for i in checkpoints if i <= args.iterations} | {args.iterations}
    latest = args.output / "checkpoints/latest.pth"
    if args.resume and not latest.is_file():
        raise FileNotFoundError(f"No adapter checkpoint to resume: {latest}")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output is nonempty; use --resume for this experiment or select a fresh output")
    model, fingerprint = validate_training_dataset(args.dataset)
    dataset_manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest.get("diagnostic", False) and not args.diagnostic:
        raise ValueError("A diagnostic initialization cannot be labelled a formal comparison")
    backend = load_backend(args.vendor)
    torch = backend.torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    args.output.mkdir(parents=True, exist_ok=True)
    dataset, optimization = _reference_options(backend, args)
    signature = _checkpoint_signature(args, fingerprint, backend, optimization)
    protocol_hash = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    gaussians = backend.GaussianModel(dataset.sh_degree, optimization.optimizer_type)
    _prepare_native_point_cache(model, args.dataset)
    # Runtime patch restores native functions on leaving the context.
    with full_k_camera_adapter(backend, model):
        scene = backend.Scene(dataset, gaussians, shuffle=True)
    cameras = scene.getTrainCameras()
    if scene.getTestCameras() or len(cameras) != len(model.images):
        raise RuntimeError("Train-only invariant was violated by native Scene")
    if not np.isfinite(scene.cameras_extent) or scene.cameras_extent <= 0:
        raise ValueError("The initial camera trajectory has zero or invalid spatial extent")
    gaussians.training_setup(optimization)
    gaussians._exposure.requires_grad_(False)
    camera_order = [camera.image_name for camera in cameras]
    remaining = list(range(len(cameras)))
    start_iteration = 0
    timing = {"training_seconds": 0.0, "snapshot_seconds": 0.0, "checkpoint_seconds": 0.0,
              "prior_job_seconds": 0.0, "jobs_started": 1}
    snapshots = []
    trace = []
    # 恢复要在 Scene 和 optimizer 建好之后进行，否则初始化过程会消耗随机数并改变续跑序列。
    if args.resume:
        # Explicit weights_only=False is needed for NumPy/Python RNG state in a
        # trusted checkpoint. Loading uses CPU, then native restore moves model
        # tensors below to the active device.
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        _assert_resume_compatible(payload, signature, camera_order)
        captured = _restore_gaussian_parameters(torch, payload["gaussians"])
        gaussians.restore(captured, optimization)
        gaussians._exposure.requires_grad_(False)
        start_iteration = int(payload["iteration"])
        if not 0 <= start_iteration <= args.iterations:
            raise ValueError("Checkpoint iteration is outside its declared budget")
        remaining = list(payload["remaining_camera_indices"])
        timing = dict(payload["timing"])
        timing_path = args.output / "checkpoints/latest_timing.json"
        if timing_path.is_file():
            supplemental = json.loads(timing_path.read_text(encoding="utf-8"))
            if supplemental.get("checkpoint_id") == payload.get("checkpoint_id"):
                timing = supplemental["timing"]
        timing["jobs_started"] += 1
        snapshots = list(payload["snapshots"])
        trace = list(payload["trace"])
        restore_rng(torch, payload["rng"])
        del payload, captured
    pipe = default_pipeline()
    background = torch.tensor([1., 1., 1.] if args.white_background else [0., 0., 0.], device="cuda")
    request_stop = {"reason": None}
    old_handlers = {}

    def stop_handler(signum, _frame):
        request_stop["reason"] = signal.Signals(signum).name

    for name in ("SIGTERM", "SIGINT", "SIGUSR1"):
        sig = getattr(signal, name, None)
        if sig is not None:
            old_handlers[sig] = signal.signal(sig, stop_handler)
    atomic_json(args.output / "run_config.json", {
        **signature, "dataset": str(args.dataset), "training_images": camera_order,
        "snapshot_iterations": sorted(checkpoints), "checkpoint_every": args.checkpoint_every,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "training_kind": "diagnostic" if args.diagnostic else "part1_comparison",
        "snapshot_boundary": "after_backward_before_density_control_and_optimizer",
        "held_out_metrics": "computed separately; this script records training losses only",
        "resumption": "Gaussian optimizer+density stats, camera queue, Python/NumPy/Torch/CUDA RNG; GPU kernels may be nondeterministic",
    })
    atomic_json(args.output / "training_protocol.json", {
        **signature, "protocol_hash": protocol_hash, "dataset": str(args.dataset),
        "source_manifest_sha256": dataset_manifest.get("source_manifest_sha256"),
        "dataset_manifest_sha256": sha256(args.dataset / "manifest.json"),
        "frames": dataset_manifest["frames"],
        "sparse_sha256": {name: sha256(args.dataset / "sparse/0" / name)
                          for name in ("cameras.txt", "images.txt", "points3D.txt")},
    })
    (args.output / "cfg_args").write_text(str(argparse.Namespace(**vars(dataset))) + "\n", encoding="utf-8")
    last_iteration = start_iteration
    prior_job_seconds = timing["prior_job_seconds"]

    # PLY 快照用于渲染，完整 .pth 用于续跑；两者的保存边界不同，不能把 PLY 当作完整恢复状态。
    def record_snapshot(iteration):
        torch.cuda.synchronize()
        started = time.perf_counter()
        relative = Path("point_cloud") / f"iteration_{iteration}" / "point_cloud.ply"
        _atomic_ply(gaussians, args.output / relative)
        ply_hash = sha256(args.output / relative)
        elapsed = time.perf_counter() - started
        timing["snapshot_seconds"] += elapsed
        record = {"iteration": iteration, "path": relative.as_posix(),
                  "training_seconds": timing["training_seconds"], "snapshot_seconds": elapsed,
                  "cumulative_snapshot_seconds": timing["snapshot_seconds"],
                  "cumulative_job_seconds": prior_job_seconds + time.perf_counter() - process_start,
                  "gaussians": int(gaussians.get_xyz.shape[0]),
                  "active_sh_degree": int(gaussians.active_sh_degree), "diagnostic": args.diagnostic}
        record.update({"ply_sha256": ply_hash, "protocol_hash": protocol_hash,
                       "training_elapsed_seconds": timing["training_seconds"],
                       "snapshot_boundary": "after_backward_before_density_control_and_optimizer"})
        atomic_json(args.output / relative.parent / "metadata.json", record)
        snapshots[:] = [item for item in snapshots if item["iteration"] != iteration] + [record]
        atomic_json(args.output / "snapshots.json", snapshots)

    # 完整断点保存模型/Adam/增密统计、迭代数、剩余相机队列、随机状态、日志和计时。
    # GPU 内核仍可能有非确定性；保存状态不等于承诺位级相同。
    def save_checkpoint(iteration, reason):
        torch.cuda.synchronize()
        started = time.perf_counter()
        saved_timing = dict(timing)
        saved_timing["prior_job_seconds"] = prior_job_seconds + started - process_start
        checkpoint_id = str(time.time_ns())
        payload = {"format_version": CHECKPOINT_VERSION, "signature": signature,
                   "checkpoint_id": checkpoint_id,
                   "iteration": iteration, "gaussians": gaussians.capture(),
                   "camera_order": camera_order, "remaining_camera_indices": list(remaining),
                   "rng": capture_rng(torch), "timing": saved_timing,
                   "snapshots": snapshots, "trace": trace, "reason": reason}
        _atomic_torch_save(torch, payload, latest)
        timing["checkpoint_seconds"] += time.perf_counter() - started
        completed_timing = dict(timing)
        completed_timing["prior_job_seconds"] = prior_job_seconds + time.perf_counter() - process_start
        atomic_json(args.output / "checkpoints/latest_timing.json", {
            "checkpoint_id": checkpoint_id, "iteration": iteration, "timing": completed_timing,
        })
        atomic_json(args.output / "training_trace.json", trace)

    try:
        # 每步流程：更新学习率 → 抽训练相机 → 渲染 → L1/SSIM loss → backward → 增密/剪枝/Adam。
        for iteration in range(start_iteration + 1, args.iterations + 1):
            torch.cuda.synchronize()
            started = time.perf_counter()
            gaussians.update_learning_rate(iteration)
            if iteration % 1000 == 0:
                gaussians.oneupSHdegree()
            camera_index = next_camera_index(remaining, len(cameras))
            camera = cameras[camera_index]
            package = backend.render(camera, gaussians, pipe, background, use_trained_exp=False)
            image = package["render"]
            if camera.alpha_mask is not None:
                image = image * camera.alpha_mask.to("cuda")
            target = camera.original_image.to("cuda")
            # loss = (1−λ)×L1 + λ×(1−SSIM)，越小表示当前抽到的训练图拟合越好。
            # 日志中的这个 loss 是单步训练观测，不是整个训练集均值，更不是验证集/测试集分数。
            l1 = backend.losses.l1_loss(image, target)
            ssim = backend.losses.ssim(image, target)
            loss = (1.0 - optimization.lambda_dssim) * l1 + optimization.lambda_dssim * (1.0 - ssim)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at iteration {iteration}")
            loss.backward()
            # Native train.py saves its snapshot immediately after backward,
            # before density control (notably the opacity reset at iteration
            # 3000) and the optimizer. Measure this prefix before any PLY I/O.
            torch.cuda.synchronize()
            timing["training_seconds"] += time.perf_counter() - started
            # 遵循官方快照边界：backward 之后、增密和 Adam 更新之前保存渲染用 PLY。
            if iteration in checkpoints:
                record_snapshot(iteration)
            update_started = time.perf_counter()
            with torch.no_grad():
                # Same density-control order and thresholds as the pinned train.py.
                # 增密为难拟合区域增添高斯，剪枝移除无效/过大高斯，opacity reset 定期重置透明度。
                # 这些操作会改变参数数量和优化器状态，因此只存点位置无法正确断点恢复。
                if iteration < optimization.densify_until_iter:
                    visible, radii = package["visibility_filter"], package["radii"]
                    gaussians.max_radii2D[visible] = torch.maximum(gaussians.max_radii2D[visible], radii[visible])
                    gaussians.add_densification_stats(package["viewspace_points"], visible)
                    if iteration > optimization.densify_from_iter and iteration % optimization.densification_interval == 0:
                        size_threshold = 20 if iteration > optimization.opacity_reset_interval else None
                        gaussians.densify_and_prune(optimization.densify_grad_threshold, .005,
                                                 scene.cameras_extent, size_threshold, radii)
                    if iteration % optimization.opacity_reset_interval == 0 or (
                        args.white_background and iteration == optimization.densify_from_iter
                    ):
                        gaussians.reset_opacity()
                # 锁定官方流程在最后一个迭代不执行 Adam step；Part 1 的“30k”是该官方迭代语义。
                # Part 3 的每步更新边界另有明确声明，不能仅凭迭代标签断言完全同一更新数。
                if iteration < optimization.iterations:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)
                # Exposure is disabled and has no gradient/optimizer update.
            torch.cuda.synchronize()
            timing["training_seconds"] += time.perf_counter() - update_started
            last_iteration = iteration
            # trace 每 100 步及指定快照点记录一次，不是每步完整日志；画曲线时应保留真实记录步数。
            if iteration == 1 or iteration % 100 == 0 or iteration in checkpoints:
                row = {"iteration": iteration, "training_seconds": timing["training_seconds"],
                       "training_l1": float(l1.item()), "training_ssim": float(ssim.item()),
                       "training_loss": float(loss.item()), "gaussians": int(gaussians.get_xyz.shape[0]),
                       "diagnostic": args.diagnostic}
                trace.append(row)
                print(json.dumps(row), flush=True)
            if args.max_seconds is not None and time.perf_counter() - process_start >= args.max_seconds:
                request_stop["reason"] = request_stop["reason"] or "max_seconds"
            # 到时间上限或收到结束信号后，在完成当前安全边界并存断点后暂停，供有上限的控制器续跑。
            finished = iteration == args.iterations
            if iteration % args.checkpoint_every == 0 or iteration in checkpoints or request_stop["reason"]:
                save_checkpoint(iteration, "complete" if finished else request_stop["reason"] or "periodic")
            # Clear graph references before next iteration and checkpoint reload.
            del package, image, target, loss, l1, ssim
            if request_stop["reason"] and not finished:
                break
        completed = last_iteration == args.iterations
        if start_iteration == args.iterations:
            completed = True
        result = {
            "status": "complete" if completed else "paused_at_safe_boundary",
            "iteration": last_iteration, "target_iterations": args.iterations,
            "diagnostic": args.diagnostic, "reason": "complete" if completed else request_stop["reason"],
            **timing, "cumulative_job_seconds": prior_job_seconds + time.perf_counter() - process_start,
            "checkpoint": str(latest), "snapshots": snapshots,
            "held_out_evaluation": "not_performed_by_training_adapter",
        }
        atomic_json(args.output / "training_status.json", result)
        print(json.dumps(result), flush=True)
        return result
    # 异常时不保存进行到一半的增密/优化状态；失败日志指向上一份原子完成的断点。
    except Exception as error:
        # Never save partially applied density-control/optimizer state. Keep the
        # last atomically completed checkpoint intact for a deterministic restart.
        atomic_json(args.output / "training_status.json", {
            "status": "failed", "last_completed_iteration": last_iteration,
            "error_type": type(error).__name__, "error": str(error),
            "recover_from": str(latest) if latest.exists() else None, "diagnostic": args.diagnostic,
        })
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Train-only images/ and sparse/0 text model")
    parser.add_argument("--output", required=True, type=Path, help="Fresh output directory, or existing output with --resume")
    parser.add_argument("--iterations", type=int, default=30000, help="Fixed total budget, unchanged across resume")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-iterations", nargs="+", type=int,
                        help="Iterations to save native PLY snapshots plus latest optimizer checkpoint")
    parser.add_argument("--checkpoint-every", type=int, default=1000,
                        help="Safety checkpoint interval; replaces latest.pth without accumulating large copies")
    parser.add_argument("--max-seconds", type=float,
                        help="Stop at an iteration boundary after this process budget; allow cluster time for checkpoint I/O")
    parser.add_argument("--resume", action="store_true", help="Restore output/checkpoints/latest.pth with complete RNG and sampling state")
    parser.add_argument("--diagnostic", action="store_true", help="Mark smoke/debug output; mandatory below 7000 iterations")
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/gaussian-splatting")
    return parser


def main():
    train(make_parser().parse_args())


if __name__ == "__main__":
    main()
