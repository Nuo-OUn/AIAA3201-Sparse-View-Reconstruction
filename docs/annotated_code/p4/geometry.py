# 初学者注释镜像｜原始文件：p4/geometry.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 几何公共层：统一相机方向、像素中心、四元数、点投影和轨迹对齐，避免各方法坐标口径不同。

"""Geometry shared by all Part 1 methods, without a pycolmap dependency.

All poses are OpenCV world-to-camera transforms: x right, y down, z forward.
Image coordinates follow COLMAP: the upper-left pixel center is (0.5, 0.5).
K therefore projects into boundary-based coordinates, not array indices. Add
0.5 to integer array indices before depth unprojection; subtract 0.5 from
projected coordinates when comparing with a rasterizer's array coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np


def _finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return array


# 齐次位姿把 R、t 放进 4×4 矩阵，可统一写成 X_camera = R @ X_world + t。
def as_homogeneous(pose):
    """Return a copied (..., 4, 4) rigid pose from (..., 3, 4) or (..., 4, 4)."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape[-2:] not in ((3, 4), (4, 4)) or not np.isfinite(pose).all():
        raise ValueError("pose must be finite with trailing shape (3, 4) or (4, 4)")
    out = np.broadcast_to(np.eye(4), pose.shape[:-2] + (4, 4)).copy()
    out[..., :3, :] = pose[..., :3, :]
    if pose.shape[-2:] == (4, 4) and not np.allclose(pose[..., 3, :], [0, 0, 0, 1]):
        raise ValueError("homogeneous pose has an invalid last row")
    return out


# 刚体逆变换使用 R.T 和 -R.T @ t。w2c 与 c2w 互为逆矩阵，不能只给 t 改符号。
def invert_pose(pose):
    """Invert OpenCV rigid transforms; output always has trailing shape (4, 4)."""
    pose = as_homogeneous(pose)
    out = np.broadcast_to(np.eye(4), pose.shape).copy()
    rotation = np.swapaxes(pose[..., :3, :3], -1, -2)
    out[..., :3, :3] = rotation
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", rotation, pose[..., :3, 3])
    return out


w2c_to_c2w = invert_pose
c2w_to_w2c = invert_pose


# 相机中心是 -R.T @ t，通常不等于 w2c 最后一列的 t；轨迹 ATE 比较的是相机中心。
def camera_centers(w2c):
    """Return (..., 3) camera centers from world-to-camera transforms."""
    return invert_pose(w2c)[..., :3, 3]


# COLMAP 四元数按 (w, x, y, z) 存储。函数先归一化，再生成旋转矩阵。
def qvec_to_rotmat(qvec):
    """Convert a COLMAP Hamilton quaternion (qw, qx, qy, qz) to a rotation."""
    q = _finite_array(qvec, (4,), "qvec")
    norm = np.linalg.norm(q)
    if norm <= np.finfo(float).eps:
        raise ValueError("zero quaternion is invalid")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_qvec(rotation):
    """Convert a proper rotation to a normalized Hamilton quaternion, qw >= 0."""
    r = _finite_array(rotation, (3, 3), "rotation")
    if not np.allclose(r.T @ r, np.eye(3), atol=5e-5) or np.linalg.det(r) < 0:
        raise ValueError("rotation must be orthonormal and right handed")
    # Symmetric eigenproblem is stable even for rotations close to 180 degrees.
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], r[1, 0] + r[0, 1], r[2, 0] + r[0, 2], r[2, 1] - r[1, 2]],
        [r[1, 0] + r[0, 1], r[1, 1] - r[0, 0] - r[2, 2], r[2, 1] + r[1, 2], r[0, 2] - r[2, 0]],
        [r[2, 0] + r[0, 2], r[2, 1] + r[1, 2], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
    ]) / 3.0
    _, vectors = np.linalg.eigh(k)
    q = vectors[:, -1][[3, 0, 1, 2]]
    return -q if q[0] < 0 else q


# 本文件像素中心为 0.5；相同几何在 data.py 的整数像素中心表达式里会出现半像素项。
# 两种公式都可以正确，但 K 和像素数组的约定必须配套。
def image_affine(scale_xy=(1.0, 1.0), crop_xy=(0.0, 0.0), pad_xy=(0.0, 0.0)):
    """Return A for crop, then resize, then pad, in COLMAP pixel coordinates.

    The mapping is p_new = diag(scale_xy) * (p_old - crop_xy) + pad_xy.
    With boundary-based pixel coordinates, resize requires no half-pixel offset.
    """
    scale = _finite_array(scale_xy, (2,), "scale_xy")
    crop = _finite_array(crop_xy, (2,), "crop_xy")
    pad = _finite_array(pad_xy, (2,), "pad_xy")
    if np.any(scale <= 0):
        raise ValueError("resize scales must be positive")
    a = np.eye(3)
    a[0, 0], a[1, 1] = scale
    a[:2, 2] = pad - scale * crop
    return a


# 裁剪、缩放和填边均表示为 3×3 图像变换 A，内参跟随更新为 A @ K。
def intrinsics_after_affine(intrinsics, affine):
    """Map K into a resized/cropped/padded image: K_new = A @ K_old."""
    return np.matmul(np.asarray(affine, dtype=float), np.asarray(intrinsics, dtype=float))


def intrinsics_before_affine(intrinsics, affine):
    """Undo a known image transform: K_original = inverse(A) @ K_processed."""
    return np.matmul(np.linalg.inv(np.asarray(affine, dtype=float)), np.asarray(intrinsics, dtype=float))


# 先把世界点移到相机系，再乘 K 并除以 z。返回 z 供调用者排除背面点，而不是把背面点当可见点。
def project_points(points, w2c, intrinsics):
    """Project (N, 3) world points to COLMAP coordinates; return (xy, z).

    Points behind the camera retain their signed depth; callers must mask z > 0.
    Zero-depth projections are NaN. This function does not apply distortion.
    """
    points = np.asarray(points, dtype=float)
    pose = as_homogeneous(w2c)
    if points.ndim != 2 or points.shape[1] != 3 or pose.ndim != 2:
        raise ValueError("expected points (N, 3) and one camera pose")
    k = _finite_array(intrinsics, (3, 3), "intrinsics")
    camera = points @ pose[:3, :3].T + pose[:3, 3]
    pixels = camera @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = pixels[:, :2] / pixels[:, 2:3]
    xy[pixels[:, 2] == 0] = np.nan
    return xy, camera[:, 2]


# 把每个像素视为一条射线，乘相机 z 深度得到相机系点，再用 c2w 变回世界系。
# 这里的深度不是到相机中心的欧氏距离，也不是逆深度。
def unproject_depth(depth, w2c, intrinsics):
    """Unproject positive camera-z depth (H, W) into an (H, W, 3) point map.

    K follows the COLMAP convention. Convert a model's integer-centered K by
    adding 0.5 to cx and cy before calling this function. Invalid depths become
    NaN so that callers cannot accidentally initialize Gaussians from them.
    """
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2:
        raise ValueError("depth must have shape (H, W)")
    y, x = np.indices(depth.shape, dtype=float)
    pixels = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1)
    rays = pixels @ np.linalg.inv(intrinsics).T
    camera = rays * depth[..., None]
    c2w = invert_pose(w2c)
    world = camera @ c2w[:3, :3].T + c2w[:3, 3]
    world[(depth <= 0) | ~np.isfinite(depth)] = np.nan
    return world


# 保留完整 fx、fy、cx、cy 后生成 3DGS 投影矩阵；偏心主点不能仅靠一个 FoV 表达。
# 原生 CUDA 使用转置后的矩阵存储布局，转置发生在调用端，不代表位姿方向被反转。
def projection_matrix_from_k(intrinsics, width, height, near=0.01, far=100.0):
    """Return an untransposed 3DGS projection matrix retaining the complete K.

    The rasterizer maps NDC to array coordinates as ((v+1)*size-1)/2.
    Thus a COLMAP projection (u, v) becomes array coordinate (u-.5, v-.5).
    Transpose this matrix when assigning the official 3DGS Camera projection.
    The stock CUDA covariance implementation requires zero skew.
    """
    k = _finite_array(intrinsics, (3, 3), "intrinsics")
    if width <= 0 or height <= 0 or not 0 < near < far:
        raise ValueError("invalid image dimensions or clipping planes")
    if not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0):
        raise ValueError("standard 3DGS requires a zero-skew pinhole K")
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("focal lengths must be positive")
    p = np.zeros((4, 4), dtype=float)
    p[0, 0], p[1, 1] = 2 * k[0, 0] / width, 2 * k[1, 1] / height
    p[0, 2], p[1, 2] = 2 * k[0, 2] / width - 1, 2 * k[1, 2] / height - 1
    p[2, 2], p[2, 3] = far / (far - near), -far * near / (far - near)
    p[3, 2] = 1.0
    return p


@dataclass(frozen=True)
# Sim(3) 表示一个全局“缩放 + 旋转 + 平移”；单目估计通常没有绝对尺度。
class Sim3:
    """A positive-scale similarity: target = scale * rotation @ source + translation."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Sim3 scale must be positive and finite")
        r = _finite_array(self.rotation, (3, 3), "rotation")
        t = _finite_array(self.translation, (3,), "translation")
        if not np.allclose(r.T @ r, np.eye(3), atol=5e-5) or np.linalg.det(r) < 0:
            raise ValueError("Sim3 rotation must be a proper rotation")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)

    def apply_points(self, points):
        """Transform an array with trailing dimension 3."""
        return self.scale * (np.asarray(points) @ self.rotation.T) + self.translation

    def inverse(self):
        """Return the inverse similarity, mapping target coordinates to source."""
        return Sim3(1.0 / self.scale, self.rotation.T, -self.rotation.T @ self.translation / self.scale)

    def as_dict(self):
        """Return JSON-serializable alignment parameters."""
        return {"scale": float(self.scale), "rotation": self.rotation.tolist(), "translation": self.translation.tolist()}


# 只根据名字匹配后的训练相机中心拟合一次全局对齐；少于 3 个或共线的相机不能唯一约束旋转。
# 发生退化就报错，不能用不可靠的 ATE 数值假装几何已验证。
def fit_sim3(source, target):
    """Fit one global least-squares Sim3 from matched (N, 3) camera centers.

    This is the orientation-preserving Umeyama solution. At least three
    non-collinear centers are required: collinear trajectories cannot determine
    rotation about their own axis and are rejected instead of silently fitted.
    """
    src, dst = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("matching source/target arrays of shape (N>=3, 3) required")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Sim3 correspondences must be finite")
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - src_mean, dst - dst_mean
    if np.linalg.matrix_rank(x) < 2 or np.linalg.matrix_rank(y) < 2:
        raise ValueError("camera-center alignment is degenerate: fewer than two independent directions")
    covariance = y.T @ x / len(src)
    u, values, vt = np.linalg.svd(covariance)
    signs = np.ones(3)
    signs[-1] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rotation = (u * signs) @ vt
    scale = np.dot(values, signs) / np.mean(np.sum(x * x, axis=1))
    translation = dst_mean - scale * rotation @ src_mean
    return Sim3(float(scale), rotation, translation)


# 点和相机必须一起变到同一个世界系，才能保持投影像素不变。只改相机或只改点云会错位。
def transform_w2c(w2c, similarity):
    """Move source-world poses into the target world of a Sim3.

    R_target = R_source @ Q.T; t_target = s*t_source - R_target@d.
    Intrinsics are unchanged and all projected pixels remain invariant when
    points undergo the same similarity. Output has trailing shape (4, 4).
    """
    pose = as_homogeneous(w2c)
    out = pose.copy()
    out[..., :3, :3] = pose[..., :3, :3] @ similarity.rotation.T
    out[..., :3, 3] = similarity.scale * pose[..., :3, 3] - np.einsum(
        "...ij,j->...i", out[..., :3, :3], similarity.translation
    )
    return out


def match_pose_names(estimated: Mapping, reference: Mapping):
    """Match exact image names deterministically; never zip two unrelated orders."""
    return sorted(set(estimated).intersection(reference))


# ATE 的单位跟随参考轨迹；SfM 参考不是天然的米制真值。
# 缺失相机仍在覆盖率中披露，只有共同有效帧参与误差计算。
def pose_metrics(estimated: Mapping, reference: Mapping, alignment=None):
    """Compute ATE/rotation on common names, with a supplied fixed alignment.

    No alignment is fitted here, enabling the training-fitted transform to be
    reused on other views. ATE units are those of the reference trajectory.
    Registration rates count missing estimates rather than hiding failures.
    """
    names = match_pose_names(estimated, reference)
    if not names:
        raise ValueError("no common camera names")
    est = np.stack([as_homogeneous(estimated[n]) for n in names])
    ref = np.stack([as_homogeneous(reference[n]) for n in names])
    if alignment is not None:
        est = transform_w2c(est, alignment)
    errors = np.linalg.norm(camera_centers(est) - camera_centers(ref), axis=1)
    relative = est[:, :3, :3] @ np.swapaxes(ref[:, :3, :3], 1, 2)
    angles = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    return {
        "common_frames": len(names),
        "estimated_frames": len(estimated),
        "reference_frames": len(reference),
        "registration_rate": len(names) / len(reference),
        "ate_rmse": float(np.sqrt(np.mean(errors ** 2))),
        "ate_mean": float(errors.mean()),
        "ate_median": float(np.median(errors)),
        "rotation_mean_deg": float(angles.mean()),
        "rotation_median_deg": float(np.median(angles)),
        "frame_names": names,
        "translation_errors": errors.tolist(),
        "rotation_errors_deg": angles.tolist(),
    }


# 调用者必须传训练位姿；测试相机只使用这次拟合的逆变换进入模型世界，不能另拟合一个更好看的对齐。
def align_poses(estimated: Mapping, reference: Mapping):
    """Fit on the supplied common training frames; return (Sim3, names, metrics).

    Callers must pass training poses only. To render held-out reference cameras
    in the estimated world, use transform_w2c(reference_test, sim3.inverse()).
    """
    names = match_pose_names(estimated, reference)
    if len(names) < 3:
        raise ValueError("at least three common training poses are required")
    est = np.stack([as_homogeneous(estimated[n]) for n in names])
    ref = np.stack([as_homogeneous(reference[n]) for n in names])
    alignment = fit_sim3(camera_centers(est), camera_centers(ref))
    return alignment, names, pose_metrics(estimated, reference, alignment)


@dataclass
# 相机、图片、三维点分开存储，camera_id 把图片指向其内参；image.w2c 是外参。
class ColmapCamera:
    """An undistorted PINHOLE camera retaining independent focal lengths and principal point."""

    camera_id: int
    width: int
    height: int
    K: np.ndarray


@dataclass
class ColmapImage:
    """A registered image, its w2c pose, and optional native COLMAP observations."""

    image_id: int
    camera_id: int
    name: str
    w2c: np.ndarray
    xys: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    point3D_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))


@dataclass
class ColmapPoint:
    """A colored world-space point and optional (image_id, point2D_idx) tracks."""

    point_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float = 0.0
    track: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int64))


@dataclass
class ColmapModel:
    """Three-file COLMAP text model; no rig or pycolmap-version dependency."""

    cameras: dict[int, ColmapCamera] = field(default_factory=dict)
    images: dict[int, ColmapImage] = field(default_factory=dict)
    points3D: dict[int, ColmapPoint] = field(default_factory=dict)

    def poses_by_name(self):
        """Return named world-to-camera transforms, rejecting ambiguous names."""
        result = {image.name: image.w2c for image in self.images.values()}
        if len(result) != len(self.images):
            raise ValueError("duplicate image names in COLMAP model")
        return result


def _data_lines(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


# 读取明确的无畸变 PINHOLE / SIMPLE_PINHOLE 文本模型；有畸变的模型必须先去畸变。
def read_colmap_text(path):
    """Read cameras/images/points3D.txt; accept PINHOLE and SIMPLE_PINHOLE.

    Distorted models are rejected: undistort explicitly before standard 3DGS.
    An empty second line in images.txt represents zero observations and is kept.
    """
    path = Path(path)
    model = ColmapModel()
    for line in _data_lines(path / "cameras.txt"):
        fields = line.split()
        camera_id, kind, width, height = int(fields[0]), fields[1], int(fields[2]), int(fields[3])
        params = [float(value) for value in fields[4:]]
        if kind == "PINHOLE" and len(params) == 4:
            fx, fy, cx, cy = params
        elif kind == "SIMPLE_PINHOLE" and len(params) == 3:
            fx, cx, cy = params
            fy = fx
        else:
            raise ValueError(f"unsupported or malformed camera model {kind}; undistort to PINHOLE first")
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        if camera_id in model.cameras:
            raise ValueError(f"duplicate camera ID {camera_id}")
        model.cameras[camera_id] = ColmapCamera(camera_id, width, height, k)
    with (path / "images.txt").open(encoding="utf-8") as file:
        while True:
            line = file.readline()
            if not line:
                break
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.strip().split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError("malformed images.txt pose line")
            image_id, camera_id = int(fields[0]), int(fields[8])
            w2c = np.eye(4)
            w2c[:3, :3] = qvec_to_rotmat([float(v) for v in fields[1:5]])
            w2c[:3, 3] = [float(v) for v in fields[5:8]]
            observations = file.readline()
            if observations == "":
                raise ValueError("images.txt is missing its second line for an image")
            values = observations.split()
            if len(values) % 3:
                raise ValueError("malformed images.txt observation line")
            xys = np.asarray([[float(values[i]), float(values[i + 1])] for i in range(0, len(values), 3)]).reshape(-1, 2)
            point_ids = np.asarray([int(values[i + 2]) for i in range(0, len(values), 3)], dtype=np.int64)
            if image_id in model.images or camera_id not in model.cameras:
                raise ValueError("duplicate image ID or absent camera ID")
            model.images[image_id] = ColmapImage(image_id, camera_id, fields[9], w2c, xys, point_ids)
    for line in _data_lines(path / "points3D.txt"):
        fields = line.split()
        if len(fields) < 8 or (len(fields) - 8) % 2:
            raise ValueError("malformed points3D.txt line")
        point_id = int(fields[0])
        if point_id in model.points3D:
            raise ValueError(f"duplicate point ID {point_id}")
        model.points3D[point_id] = ColmapPoint(
            point_id, np.array(fields[1:4], dtype=float), np.array(fields[4:7], dtype=np.uint8),
            float(fields[7]), np.array(fields[8:], dtype=np.int64).reshape(-1, 2),
        )
    model.poses_by_name()
    return model


# 导出保留 K、位姿、颜色与可用轨迹。神经初始化没有特征观测链也可以有合法的空观测行。
# 禁止旁边留旧 .bin 文件，因为官方加载器可能优先读取它，造成“改了文本但没生效”。
def write_colmap_text(path, model):
    """Write a deterministic PINHOLE model retaining full K, poses, RGB and tracks.

    Empty observations/tracks are valid for neural feed-forward initialization.
    Refuse a destination containing binary models to prevent readers preferring
    stale .bin data over newly written text. A fresh output directory is safest.
    """
    path = Path(path)
    if any((path / name).exists() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        raise ValueError("destination contains a binary COLMAP model; use a fresh text-model directory")
    model.poses_by_name()
    camera_lines = ["# CAMERA_ID MODEL WIDTH HEIGHT FX FY CX CY"]
    for key, cam in sorted(model.cameras.items()):
        k = _finite_array(cam.K, (3, 3), "K")
        if key != cam.camera_id or cam.width <= 0 or cam.height <= 0:
            raise ValueError("invalid camera ID or dimensions")
        if not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0):
            raise ValueError("PINHOLE export requires a zero-skew K")
        if min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("focal lengths must be positive")
        params = " ".join(format(v, ".17g") for v in (k[0, 0], k[1, 1], k[0, 2], k[1, 2]))
        camera_lines.append(f"{key} PINHOLE {cam.width} {cam.height} {params}")
    image_lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME; followed by POINTS2D"]
    for key, im in sorted(model.images.items()):
        if key != im.image_id or im.camera_id not in model.cameras or not im.name or "\n" in im.name:
            raise ValueError("invalid image metadata")
        pose = as_homogeneous(im.w2c)
        q = rotmat_to_qvec(pose[:3, :3])
        vals = " ".join(format(v, ".17g") for v in np.r_[q, pose[:3, 3]])
        image_lines.append(f"{key} {vals} {im.camera_id} {im.name}")
        xy, ids = np.asarray(im.xys).reshape(-1, 2), np.asarray(im.point3D_ids).reshape(-1)
        if len(xy) != len(ids) or not np.isfinite(xy).all():
            raise ValueError("image observations are malformed")
        image_lines.append(" ".join(f"{x:.17g} {y:.17g} {int(pid)}" for (x, y), pid in zip(xy, ids)))
    point_lines = ["# POINT3D_ID X Y Z R G B ERROR TRACK[]"]
    for key, point in sorted(model.points3D.items()):
        xyz = _finite_array(point.xyz, (3,), "point.xyz")
        rgb = _finite_array(point.rgb, (3,), "point.rgb")
        if key != point.point_id or np.any(rgb < 0) or np.any(rgb > 255) or not np.isfinite(point.error):
            raise ValueError("invalid point metadata")
        vals = " ".join(format(v, ".17g") for v in xyz)
        tracks = " ".join(str(int(v)) for v in np.asarray(point.track).reshape(-1, 2).ravel())
        point_lines.append(f"{key} {vals} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} {point.error:.17g}" + (f" {tracks}" if tracks else ""))
    path.mkdir(parents=True, exist_ok=True)
    for name, lines in (("cameras", camera_lines), ("images", image_lines), ("points3D", point_lines)):
        (path / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
