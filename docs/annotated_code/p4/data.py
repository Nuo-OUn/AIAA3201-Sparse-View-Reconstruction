# 初学者注释镜像｜原始文件：p4/data.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 数据入口：把原始 RGB 按固定编号拆分、去畸变、缩放，并写出逐帧哈希清单。

"""Course data ingestion with held-out RGB isolation and auditable camera metadata.

No estimated/ground-truth poses are written to an initializer's image directory.
Run ``python -m p4.data --help``. Network operations need no GPU allocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile

import numpy as np
from PIL import Image

DRIVE_ID = "1yZxTOkIo-FkSsL7TpOC1Zpe0N8Cau_rE"
DOWNLOAD_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
ARCHIVE_BYTES = 907755770
S3PO_COMMIT = "d3a5c0926e5c5bceac362e5d0646e60575cbcd0a"
S3PO_SOURCE = f"https://github.com/3DAgentWorld/S3PO-GS/blob/{S3PO_COMMIT}/utils/dataset.py"
SCENES = {
    "Waymo-405841": {"folder": "405841/FRONT", "images": "rgb", "count": 199, "sparse_stride": 10},
    "DL3DV-2": {"folder": "DL3DV-2", "images": "rgb", "count": 306, "sparse_stride": 30},
    "Re10k-1": {"folder": "Re10k-1", "images": "images", "count": 279, "sparse_stride": 30},
}
PROTOCOL = {
    "name": "project4-disjoint-mod8-v1",
    "authority": "project_defined_not_official_course_or_BRPO_split",
    "index": "zero_based_position_in_lexicographically_sorted_original_rgb_list",
    "test": "index % 8 == 0",
    "validation": "index % 8 == 4",
    "train": "index % 8 not in (0, 4)",
    "p1_dense": "all train RGB only",
    "smoke8": "up to 8 uniformly spaced images from train; diagnostic only",
    "reference_access": "independent evaluation only; never initialization or optimization",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# 下载完成不等于数据可用：文件长度与 ZIP 完整性检查通过后，才允许后续解压。
def validate_archive(path: Path, expected_bytes: int = ARCHIVE_BYTES, expected_sha256: str | None = None) -> dict:
    path = Path(path)
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Archive length mismatch: {path.stat().st_size} != {expected_bytes}")
    digest = sha256_file(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ValueError("Archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as z:
        _checked_members(z)
        bad = z.testzip()
        if bad:
            raise ValueError(f"Archive CRC failure: {bad}")
        count = len(z.infolist())
    return {"bytes": expected_bytes, "sha256": digest, "entries": count,
            "sha256_authority": "caller_supplied" if expected_sha256 else "locally_computed_no_publisher_digest_available"}


# 断点下载只续传同一归档。先写临时文件，校验成功后才发布正式文件，避免半个 ZIP 被误用。
def download_archive(path: Path, url: str = DOWNLOAD_URL, expected_bytes: int = ARCHIVE_BYTES,
                     expected_sha256: str | None = None) -> dict:
    """Resume a bounded HTTPS download; publish only after length/ZIP CRC checks."""
    path = Path(path)
    if path.exists():
        return validate_archive(path, expected_bytes, expected_sha256)
    if not url.startswith("https://"):
        raise ValueError("Data downloads require HTTPS")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > expected_bytes:
        raise ValueError(f"Oversize partial archive; inspect {part}")
    if offset < expected_bytes:
        headers = {"User-Agent": "Project4-data/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
            if "text/html" in response.headers.get("Content-Type", "").lower():
                raise ValueError("Download returned an HTML permission/confirmation page")
            if offset and response.status != 206:
                raise ValueError("Server did not honor resume range; partial file retained")
            if response.status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                if not match or int(match[1]) != offset or int(match[3]) != expected_bytes:
                    raise ValueError("Unexpected Content-Range")
            elif response.status != 200:
                raise ValueError(f"Unexpected HTTP status {response.status}")
            with part.open("ab" if offset else "wb") as f:
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    if f.tell() + len(chunk) > expected_bytes:
                        raise ValueError("Download exceeded declared archive length")
                    f.write(chunk)
    receipt = validate_archive(part, expected_bytes, expected_sha256)
    part.replace(path)
    _write_json(path.with_name(path.name + ".receipt.json"), {"url": url, **receipt})
    return receipt


# 解压前逐项检查路径、符号链接和重复名称；这也避免同名覆盖让数据清单失去意义。
def _checked_members(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Reject traversal, links, duplicate/case-colliding members and ZIP bombs."""
    members = z.infolist()
    if sum(m.file_size for m in members) > 4 * 1024**3 or len(members) > 10000:
        raise ValueError("Archive exceeds the course data extraction budget")
    seen = set()
    for m in members:
        p = PurePosixPath(m.filename)
        if not m.filename or p.is_absolute() or ".." in p.parts or "\\" in m.filename or ":" in m.filename:
            raise ValueError(f"Unsafe ZIP path: {m.filename}")
        if stat.S_ISLNK(m.external_attr >> 16):
            raise ValueError(f"ZIP symlink rejected: {m.filename}")
        key = p.as_posix().rstrip("/").casefold()
        if key in seen:
            raise ValueError(f"Duplicate ZIP path: {m.filename}")
        seen.add(key)
    return members


def _needed_for_part1(name: str) -> bool:
    p = PurePosixPath(name)
    if ".ipynb_checkpoints" in p.parts or name.endswith("/"):
        return False
    if p.parts[0] in ("DL3DV-2", "Re10k-1"):
        return ((len(p.parts) == 2 and p.name in ("cameras.json", "intrinsics.json")) or
                (len(p.parts) == 3 and p.parts[1] in ("rgb", "images") and p.suffix.lower() == ".png"))
    return (len(p.parts) == 4 and p.parts[:2] == ("405841", "FRONT") and
            p.parts[2] in ("rgb", "calib", "gt") and p.suffix.lower() in (".png", ".txt"))


# Part 1 所需内容解压到新目录；原压缩包仍保留其他载荷，不把未展开数据当成丢失。
def extract_archive(archive: Path, destination: Path, part1_only: bool = True) -> dict:
    """Extract to a new directory atomically; source ZIP retains excluded payloads."""
    archive, destination = Path(archive), Path(destination)
    receipt_path = destination / "extraction.json"
    digest = sha256_file(archive)
    if destination.exists():
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text(encoding="utf-8"))
            if old.get("archive_sha256") == digest and old.get("part1_only") == part1_only:
                for item in old["files"]:
                    f = destination / item["path"]
                    if not f.is_file() or sha256_file(f) != item["sha256"]:
                        raise ValueError(f"Extracted data changed: {f}")
                return old
        raise FileExistsError(f"Refusing to overwrite existing raw directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=destination.parent))
    try:
        files = []
        with zipfile.ZipFile(archive) as z:
            members = _checked_members(z)  # Validate every name before extracting any member.
            for member in members:
                if member.is_dir() or (part1_only and not _needed_for_part1(member.filename)):
                    continue
                target = stage.joinpath(*PurePosixPath(member.filename).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                files.append({"path": member.filename, "bytes": target.stat().st_size, "sha256": sha256_file(target)})
        receipt = {"archive_sha256": digest, "part1_only": part1_only, "files": files}
        _write_json(stage / "extraction.json", receipt)
        stage.replace(destination)
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)  # Only this function's freshly created staging directory.


# 这里是最初按原始序号划分 train/validation/test 的规则。
# 最终发表测试/验证范围还要经过 evaluation_protocol.py 的内容去重名单，不能只看这个取模规则。
def split_for_index(index: int) -> str:
    if index < 0:
        raise ValueError("Frame index must be nonnegative")
    return "test" if index % 8 == 0 else "validation" if index % 8 == 4 else "train"


# 这份数据的四元数顺序是 (x, y, z, w)；geometry.py 的 COLMAP 接口则是 (w, x, y, z)。
# 调用者必须按来源选择转换函数，不能把两个四元数数组直接互换。
def quaternion_xyzw_matrix(quaternion) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def _valid_pose(pose) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Invalid homogeneous pose")
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4):
        raise ValueError("Pose rotation is not in SO(3)")
    return pose


# 图像缩小会移动像素中心：这里采用左上像素中心为 0 的数组坐标，所以有半像素平移。
# 变换矩阵 A 同时作用于内参 K，保证缩放后的图像与投影仍对应。
def resize_affine(source_size: tuple[int, int], target_size: tuple[int, int]) -> np.ndarray:
    """Pixel-center coordinates, matching Pillow's half-pixel resize convention."""
    sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
    return np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]], dtype=np.float64)


# 去畸变用“输出像素 → 原图采样位置”的逆映射，保持原 K，再进行缩放。
# 黑边是越界采样产生的；本步骤不读取深度，也不利用测试图拟合相机。
def undistort_rgb(image: Image.Image, intrinsics: np.ndarray, distortion: list[float]) -> Image.Image:
    """Brown-Conrady inverse map, bilinear sampling with a black border.

    The output is a pinhole image at the original K and dimensions. For each
    undistorted output ray, its distorted source coordinate is computed directly.
    Rows are tiled to keep CPU memory bounded; no depth is consumed.
    """
    if not np.any(distortion):
        return image.convert("RGB")
    src = np.asarray(image.convert("RGB"), dtype=np.float64)
    height, width = src.shape[:2]
    out = np.zeros((height, width, 3), dtype=np.uint8)
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    k1, k2, p1, p2, k3 = distortion
    x = (np.arange(width, dtype=np.float64)[None, :] - cx) / fx
    for top in range(0, height, 64):
        y = (np.arange(top, min(top+64, height), dtype=np.float64)[:, None] - cy) / fy
        r2 = x*x + y*y
        radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
        u = fx*(x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)) + cx
        v = fy*(y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y) + cy
        x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        dx, dy = u-x0, v-y0
        block = np.zeros((*u.shape, 3), dtype=np.float64)
        for ox, oy, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)), (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
            xx, yy = x0+ox, y0+oy
            valid = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
            block[valid] += src[yy[valid], xx[valid]] * weight[valid, None]
        out[top:top+u.shape[0]] = np.clip(np.rint(block), 0, 255).astype(np.uint8)
    return Image.fromarray(out)


# 参考相机单独解析给评估器；初始化器只读取 RGB 清单，不接收这些参考位姿或标定。
# Re10k 的原始位姿方向先标为未核实，必须有独立核验收据后才能用于评价。
def _reference_metadata(folder: Path, scene: str, image_paths: list[Path]) -> tuple[dict, dict]:
    references, calibration = {}, {}
    if scene == "Waymo-405841":
        for path in image_paths:
            calib_path = folder / "calib" / (path.stem + ".txt")
            values = {k: float(v) for k, v in re.findall(r"\b(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+\d.eE]+)", calib_path.read_text())}
            if set(values) != {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"}:
                raise ValueError(f"Incomplete calibration: {calib_path}")
            calibration[path.name] = {"K": [[values['fx'], 0, values['cx']], [0, values['fy'], values['cy']], [0, 0, 1]],
                                      "distortion": [values[k] for k in ("k1", "k2", "p1", "p2", "k3")]}
            pose_path = folder / "gt" / (path.stem + ".txt")
            pose = _valid_pose(np.loadtxt(pose_path))
            references[path.name] = {"c2w": pose.tolist(), "source": str(pose_path.relative_to(folder)),
                                      "source_sha256": sha256_file(pose_path)}
    else:
        camera_path = folder / "cameras.json"
        cameras = json.loads(camera_path.read_text(encoding="utf-8"))
        by_name = {row["image_name"]: row for row in cameras}
        if len(by_name) != len(cameras) or set(by_name) != {p.name for p in image_paths}:
            raise ValueError(f"Camera/image name mismatch in {scene}")
        digest = sha256_file(camera_path)
        for path in image_paths:
            row = by_name[path.name]
            with Image.open(path) as image:
                width, height = image.size
            calibration[path.name] = {"K": [[row["fx"]*width, 0, row["cx"]*width], [0, row["fy"]*height, row["cy"]*height], [0, 0, 1]], "distortion": [0.0]*5}
            pose = np.eye(4)
            pose[:3, :3] = quaternion_xyzw_matrix(row["cam_quat"])
            pose[:3, 3] = row["cam_trans"]
            entry = {"source": "cameras.json", "source_sha256": digest}
            if scene == "DL3DV-2":
                entry["c2w"] = _valid_pose(pose).tolist()
            else:
                entry["candidate_c2w_unverified"] = _valid_pose(pose).tolist()
                entry["raw_camera"] = row
            references[path.name] = entry
    return references, calibration


# 这是评估器的入口保护：相机方向尚未核验就报错，而不是默默猜一个方向继续算分。
def require_verified_reference(reference: dict) -> dict:
    """Evaluators must use this guard before accessing reference poses."""
    if reference.get("pose_convention_unverified", True) or not reference.get("pose_convention_verified", False):
        raise ValueError("Reference pose convention is unverified; pose/render evaluation is disabled")
    for frame in reference["frames"]:
        _valid_pose(frame["c2w"])
    return reference


def _source_metadata_hashes(raw_root: Path, folder: Path, scene: str, images: list[Path]) -> list[dict]:
    if scene == "Waymo-405841":
        paths = [folder / kind / (image.stem + ".txt") for image in images for kind in ("calib", "gt")]
    else:
        paths = [folder / "cameras.json"]
        if (folder / "intrinsics.json").exists():
            paths.append(folder / "intrinsics.json")
    return [{"path": path.relative_to(raw_root).as_posix(), "sha256": sha256_file(path)} for path in paths]


# 输出 manifest.json 记录每张图的名字、split、尺寸和内容哈希；eval_reference.json 单独存参考相机。
# 已有目录必须与输入及预处理设置完全匹配；改设置时应选新目录，保留旧复现证据。
def prepare_scene(raw_root: Path, output_root: Path, scene: str, long_edge: int = 512,
                  strict_count: bool = True) -> dict:
    if scene not in SCENES or long_edge <= 0:
        raise ValueError("Unknown scene or invalid target resolution")
    raw_root, output_root = Path(raw_root), Path(output_root)
    spec = SCENES[scene]
    folder = raw_root / spec["folder"]
    images = sorted((folder / spec["images"]).glob("*.png"))
    if not images or (strict_count and len(images) != spec["count"]):
        raise ValueError(f"Unexpected RGB count for {scene}: {len(images)}, expected {spec['count']}")
    metadata_hashes = _source_metadata_hashes(raw_root, folder, scene, images)
    destination = output_root / scene
    settings = {"protocol": PROTOCOL, "long_edge": long_edge, "upscale": False, "smoke_selection": "first_8_train_frames_for_overlap",
                "resize": "Pillow_LANCZOS_pixel_center", "waymo_undistortion": "Brown_Conrady_bilinear_original_K_v1"}
    protocol_hash = canonical_hash(settings)
    if destination.exists():
        manifest_path = destination / "manifest.json"
        if not manifest_path.exists():
            raise FileExistsError(f"Incomplete existing output: {destination}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_hash") != protocol_hash:
            raise ValueError("Protocol differs from existing prepared data; select a new output root")
        if manifest.get("frame_count") != len(images):
            raise ValueError("Source image count changed")
        if manifest.get("source_metadata") != metadata_hashes:
            raise ValueError("Source camera/calibration metadata changed")
        if sha256_file(destination / "eval_reference.json") != manifest.get("eval_reference_sha256"):
            raise ValueError("Independent reference file changed; review and regenerate its receipt")
        for frame, source in zip(manifest["frames"], images):
            if frame["image_name"] != source.name or sha256_file(source) != frame["source_sha256"]:
                raise ValueError(f"Source image changed: {source}")
            if sha256_file(destination / frame["processed_path"]) != frame["processed_sha256"]:
                raise ValueError(f"Processed image changed: {frame['image_name']}")
        for name in manifest["smoke8_images"]:
            if sha256_file(destination / "smoke8/images" / name) != sha256_file(destination / "train/images" / name):
                raise ValueError(f"Smoke image changed: {name}")
        return manifest
    references, calibrations = _reference_metadata(folder, scene, images)
    output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=scene + ".staging-", dir=output_root))
    try:
        frames, reference_frames = [], []
        # 遍历顺序决定 original_index；后续稀疏采样沿用这个原始编号，不能在删掉测试图后重新编号。
        for index, path in enumerate(images):
            split = split_for_index(index)
            target_rel = f"{split}/images/{path.name}"
            target = stage / target_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            calibration = calibrations[path.name]
            original_k = np.asarray(calibration["K"], dtype=np.float64)
            with Image.open(path) as image:
                image = image.convert("RGB")
                width, height = image.size
                # 只缩小不放大，长边默认不超过 512；实际宽高按比例取整，并把真实缩放写入清单。
                scale = min(1.0, long_edge / max(width, height))
                size = (max(1, round(width*scale)), max(1, round(height*scale)))
                image = undistort_rgb(image, original_k, calibration["distortion"])
                if size != (width, height):
                    image = image.resize(size, Image.Resampling.LANCZOS)
                image.save(target)
            # RGB 的变换和 K 的变换使用同一个 A。只缩图不改 K 会造成训练/测试投影错位。
            affine = resize_affine((width, height), size)
            frame = {"original_index": index, "image_name": path.name, "split": split,
                     "source_path": path.relative_to(raw_root).as_posix(), "source_sha256": sha256_file(path),
                     "processed_path": target_rel, "processed_sha256": sha256_file(target),
                     "original_size": [width, height], "processed_size": list(size),
                     "original_to_processed_resize_affine": affine.tolist(),
                     "affine_domain": "undistorted_original_pixel_centers",
                     "mapping_chain": ["Brown_Conrady_undistort_same_K", "resize_pixel_center_affine"] if any(calibration["distortion"]) else ["resize_pixel_center_affine"]}
            # Calibration and reference poses stay together in the independent evaluator file.
            ref_frame = {"original_index": index, "image_name": path.name, "split": split,
                         "processed_path": target_rel, "K_original": original_k.tolist(),
                         "K_processed": (affine @ original_k).tolist(), "distortion_original": calibration["distortion"],
                         "distortion_processed": [0.0]*5, **references[path.name]}
            frames.append(frame)
            reference_frames.append(ref_frame)
        train = [f for f in frames if f["split"] == "train"]
        smoke_indices = list(range(min(8, len(train))))
        smoke_names = [train[i]["image_name"] for i in smoke_indices]
        smoke_dir = stage / "smoke8" / "images"
        smoke_dir.mkdir(parents=True)
        for i in smoke_indices:
            source = stage / train[i]["processed_path"]
            try:
                os.link(source, smoke_dir / source.name)
            except OSError:
                shutil.copyfile(source, smoke_dir / source.name)
        # 这里保存的是数据准备当时的证据状态。后来获准的方向修正由独立评估入口读取，不能回写覆盖原始参考。
        verified = scene != "Re10k-1"
        reference = {"schema_version": 1, "scene": scene, "protocol_hash": protocol_hash,
                     "pixel_coordinates": "integer_pixel_centers",
                     "usage": "independent_evaluation_only", "pose_convention_verified": verified,
                     "pose_convention_unverified": not verified,
                     "pose_convention": "camera_to_world_opencv" if verified else "UNVERIFIED",
                     "reference_kind": "provided_camera_pose_reference" if scene == "Waymo-405841" else "SfM_reference_nonmetric",
                     "convention_evidence": {"loader": S3PO_SOURCE,
                         "details": "DL3DV xyzw source c2w at lines 49-59; Waymo source c2w at lines 112-115. Parser returns inverse w2c to Camera."} if verified else
                         {"details": "Course JSON resembles DL3DV, but no RE10K-specific loader or geometric verification is available. Do not assume the same direction."},
                     "frames": reference_frames}
        _write_json(stage / "eval_reference.json", reference)
        manifest = {"schema_version": 1, "scene": scene, "frame_count": len(frames),
                    "protocol_hash": protocol_hash, "preprocessing": settings,
                    "source_metadata": metadata_hashes,
                    "counts": {s: sum(f["split"] == s for f in frames) for s in ("train", "validation", "test")},
                    "smoke8_images": smoke_names,
                    "eval_reference_sha256": sha256_file(stage / "eval_reference.json"),
                    "frames": frames}
        _write_json(stage / "manifest.json", manifest)
        # 最后一步才把 staging 目录改为正式目录；这让“可见的完整输出”与“写到一半”容易区分。
        stage.replace(destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def inspect_raw(raw_root: Path) -> dict:
    out = {}
    for scene, spec in SCENES.items():
        folder = Path(raw_root) / spec["folder"]
        paths = sorted((folder / spec["images"]).glob("*.png"))
        out[scene] = {"folder": str(folder), "rgb_count": len(paths), "expected_count": spec["count"],
                      "first": paths[0].name if paths else None, "last": paths[-1].name if paths else None}
        if paths:
            with Image.open(paths[0]) as im:
                out[scene]["first_image_size"] = list(im.size)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download, verify and optionally safely extract the course ZIP")
    download.add_argument("--archive", type=Path, default=Path("data/downloads/Project4.zip"))
    download.add_argument("--extract-to", type=Path)
    download.add_argument("--sha256")
    download.add_argument("--all-members", action="store_true", help="Also extract depth, old poses and notebook duplicates")
    prepare = sub.add_parser("prepare", help="Prepare disjoint RGB splits and independent references")
    prepare.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    prepare.add_argument("--output-root", type=Path, default=Path("data/prepared"))
    prepare.add_argument("--scene", choices=list(SCENES) + ["all"], default="all")
    prepare.add_argument("--long-edge", type=int, default=512)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args(argv)
    if args.command == "download":
        result = download_archive(args.archive, expected_sha256=args.sha256)
        if args.extract_to:
            extracted = extract_archive(args.archive, args.extract_to, not args.all_members)
            result["extracted_files"] = len(extracted["files"])
    elif args.command == "inspect":
        result = inspect_raw(args.raw_root)
    else:
        result = {}
        for scene in SCENES if args.scene == "all" else [args.scene]:
            manifest = prepare_scene(args.raw_root, args.output_root, scene, args.long_edge)
            result[scene] = {"counts": manifest["counts"], "protocol_hash": manifest["protocol_hash"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
