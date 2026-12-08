# 初学者注释镜像｜原始文件：p4/part3/__init__.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# Part 3 公共约定：稀疏输入验证、训练相机插值、置信度代理以及父模型/文件来源核验。

"""Sparse-only GeoQuery/standard-3DGS closed loop, isolated from Part 1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.geometry import invert_pose, rotmat_to_qvec, qvec_to_rotmat, unproject_depth

GEOQUERY_COMMIT = "8439c4ffdf87783c9dbc29329c72df77ab13e01d"
GEOQUERY_REVISION = "78862f07c9711f6b384215073838a90be457365e"
GEOQUERY_FILE = "geoquery_window_size3_down1.pkl"
GEOQUERY_SHA256 = "3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1"
SD_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


# 闭环固定为 R0 后两轮更新；轮数、真实/生成监督预算和分支配置都进入后续来源签名。
def config(path=None):
    value = load_json(path or ROOT / "configs/part3.json")
    if value["rounds"] != 2 or value["r0_iterations"] < 1 or value["round_iterations"] < 1:
        raise ValueError("Part 3 requires R0 and exactly two positive update budgets")
    if not 0 < value["pseudo_lambda"] <= 1 or value["pseudo_every"] < 1:
        raise ValueError("Invalid generated supervision budget")
    if value["formal"] == value["training_diagnostic"] or not 1 <= value["max_attempts"] <= 3:
        raise ValueError("Diagnostic/formal labels and bounded continuation are mandatory")
    return value


# R0 只接受 Part 2 sparse 的估计相机与层级叶子点桥；不能混入 full 输入或参考位姿初始化。
def validate_sparse(dataset):
    """Fail closed on full inputs, reference geometry, or an unverified bridge."""
    from p4.train import validate_training_dataset
    dataset = Path(dataset)
    manifest = load_json(dataset / "manifest.json")
    required = {"part": "part2", "setting": "sparse", "method": "i3dgs",
                "pose_source": "i3dgs_estimated", "geometry_source": "i3dgs_hierarchy_leaf_centers",
                "reference_poses_used": False}
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError("R0 accepts only the Part 2 sparse i3dgs estimated-camera/geometry bridge")
    if not manifest.get("source_part2_protocol_hash") or not manifest.get("source_manifest_sha256"):
        raise ValueError("Missing sparse bridge provenance")
    model, fingerprint = validate_training_dataset(dataset)
    if len(model.images) < 2:
        raise ValueError("At least two registered sparse cameras are required for interpolation")
    return model, fingerprint, manifest


# 在相邻估计相机中心之间线性插值，旋转使用最短弧 SLERP；不从测试相机挑生成视角。
def interpolate_pose(left_w2c, right_w2c, fraction):
    """Linear camera-center interpolation and shortest-arc SO(3) SLERP."""
    if not 0 < fraction < 1:
        raise ValueError("Queries must lie strictly between estimated real cameras")
    left, right = invert_pose(left_w2c), invert_pose(right_w2c)
    q0, q1 = rotmat_to_qvec(left[:3, :3]), rotmat_to_qvec(right[:3, :3])
    cosine = np.dot(q0, q1)
    if cosine < 0:
        q1, cosine = -q1, -cosine
    if cosine > .9995:
        q = (1 - fraction) * q0 + fraction * q1
    else:
        angle = np.arccos(np.clip(cosine, -1, 1))
        q = (np.sin((1 - fraction) * angle) * q0 + np.sin(fraction * angle) * q1) / np.sin(angle)
    pose = np.eye(4)
    pose[:3, :3] = qvec_to_rotmat(q)
    pose[:3, 3] = (1 - fraction) * left[:3, 3] + fraction * right[:3, 3]
    return invert_pose(pose)


# 候选视角按原始训练顺序和预先指定比例确定，先覆盖轨迹，再补同一区间。
# 两轮使用不同插值比例；这不是在测试集上搜索哪个生成位置分数更高。
def query_views(model, manifest, count, round_number):
    """Deterministic candidates using original training indices, never test cameras."""
    if count < 1 or round_number not in (1, 2):
        raise ValueError("Invalid query budget or round")
    indices = {frame["name"]: frame["original_index"] for frame in manifest["frames"]}
    images = sorted(model.images.values(), key=lambda im: (indices[im.name], im.name))
    # Distinct fractions make C3's equal-budget second batch genuinely distinct.
    fractions = [.5, .25, .75] if round_number == 1 else [.375, .625, .125, .875]
    candidates = []
    for fraction in fractions:
        for left, right in zip(images[:-1], images[1:]):
            lc, rc = model.cameras[left.camera_id], model.cameras[right.camera_id]
            width, height = lc.width, lc.height
            kr = np.diag([width / rc.width, height / rc.height, 1]) @ rc.K
            k = (1 - fraction) * lc.K + fraction * kr
            candidates.append({"w2c": interpolate_pose(left.w2c, right.w2c, fraction).tolist(),
                               "K": k.tolist(), "width": width, "height": height,
                               "references": [left.name, right.name], "fraction": fraction})
    if count > len(candidates):
        raise ValueError(f"Requested {count} queries but sparse trajectory supports {len(candidates)} distinct candidates")
    # Cover the trajectory before placing further samples in the same interval.
    selected = np.linspace(0, len(images) - 2, min(count, len(images) - 1)).round().astype(int).tolist()
    selected += [i for i in range(len(candidates)) if i not in selected][:count - len(selected)]
    return [{"id": f"q{round_number}_{j:04d}", **candidates[i]} for j, i in enumerate(selected)]


# 置信度综合当前 GS 几何、可见度和真实训练 RGB 的一致性。
# 它是“当前证据支持程度”的代理，不是真值准确率；错误几何也可能错误地支持某些像素。
def supported_confidence(target_rgb, target_depth, target_alpha, target_k, target_w2c, references,
                         depth_tolerance=.05, color_sigma=.15, minimum_alpha=.5):
    """Conservative current-geometry+real-RGB agreement; unsupported pixels get zero.

    Each reference is RGB/depth/alpha rendered at its own real estimated camera.
    Depth is opacity-normalized expected camera-z in the same estimated world.
    This is a confidence proxy, not ground-truth geometric accuracy.
    """
    target_depth = np.asarray(target_depth)
    xyz = unproject_depth(target_depth, target_w2c, target_k)
    h, w = target_depth.shape
    confidence = np.zeros((h, w), dtype=np.float32)
    for ref in references:
        pose, k = np.asarray(ref["w2c"]), np.asarray(ref["K"])
        points = xyz @ pose[:3, :3].T + pose[:3, 3]
        pixels = points @ k.T
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = pixels[..., :2] / pixels[..., 2:3]
        finite = np.isfinite(xy).all(-1)
        safe = np.where(finite[..., None], xy, 0)
        x, y = np.floor(safe[..., 0]).astype(int), np.floor(safe[..., 1]).astype(int)
        rh, rw = ref["depth"].shape
        valid = finite & (points[..., 2] > 0) & (x >= 0) & (x < rw) & (y >= 0) & (y < rh)
        x, y = np.clip(x, 0, rw - 1), np.clip(y, 0, rh - 1)
        z = ref["depth"][y, x]
        # 相对深度误差先检查跨视图是否一致；不透明度和投影边界限制有效区域，再考虑颜色差。
        relative_error = np.abs(z - points[..., 2]) / np.maximum(np.abs(points[..., 2]), 1e-8)
        valid &= ((target_depth > 0) & (target_alpha >= minimum_alpha) & (ref["alpha"][y, x] >= minimum_alpha)
                  & (z > 0) & (relative_error <= depth_tolerance))
        photometric = np.mean(np.abs(np.asarray(target_rgb, dtype=float) - ref["rgb"][y, x]), axis=-1)
        score = np.exp(-relative_error / depth_tolerance - photometric / color_sigma)
        confidence = np.maximum(confidence, np.where(valid, score, 0)).astype(np.float32)
    return np.nan_to_num(confidence, nan=0, posinf=0, neginf=0)


# 按有效权重总和归一化；全零权重返回 None，由调用者只跳过生成项，保留真实监督。
def normalized_weighted_error(error, weights):
    """CPU reference for the zero-confidence and valid-weight normalization contract."""
    error, weights = np.asarray(error), np.asarray(weights)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Confidence must be finite and nonnegative")
    if error.shape[:2] != weights.shape:
        raise ValueError("Weight/image shapes differ")
    if weights.sum() == 0:
        return None
    if error.ndim == 3:
        error = error.mean(-1)
    return float((error * weights).sum() / weights.sum())


# 每个阶段的 inputs.json 都不可静默变更；模型、配置或生成来源改变就创建新输出命名空间。
def immutable_inputs(folder, value):
    folder = Path(folder)
    path = folder / "inputs.json"
    if path.exists() and load_json(path) != value:
        raise ValueError("Existing stage inputs changed; preserve evidence and choose a fresh output")
    if not path.exists():
        atomic_json(path, value)


def check_files(folder, files):
    folder = Path(folder).resolve()
    for relative, expected in files.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or sha256(path) != expected:
            raise ValueError(f"Immutable artifact was modified or escapes stage directory: {relative}")


# 标准闭环 R1 由 R0 生成，R2 由 R1 生成；C3 是明示的固定 R0 生成消融，不与主闭环混称。
def validate_round_parent(round_number, branch, parent_iteration, cfg):
    expected = cfg["r0_iterations"] + (0 if branch == "C3" else round_number - 1) * cfg["round_iterations"]
    if round_number not in (1, 2) or parent_iteration != expected:
        raise ValueError("Generation parent violates the R0 -> R1 -> fresh generation -> R2 contract")


# 一个路径不是可靠父模型身份：先检查状态 complete 与 checkpoint 内容哈希，再交给下一轮。
def checkpoint_info(path):
    path = Path(path)
    receipt = load_json(path.parent.parent / "training_status.json")
    if receipt.get("status") != "complete" or receipt.get("checkpoint_sha256") != sha256(path):
        raise ValueError("Generation/branch transfer requires a complete immutable Part 3 checkpoint")
    return receipt


def build_stages(*args, **kwargs):
    """Lazy convenience export for the separately authorized suite planner."""
    from p4.part3.plan import build_stages as build
    return build(*args, **kwargs)
