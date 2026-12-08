"""CPU-only official COLMAP dataset import, with independent SfM references.

The prepared format matches p4.data/evaluate. Original lexicographic RGB indices
define the disjoint project mod8 split; these are not published benchmark
scores. Camera/point files are retained in raw data and never copied into the
initializer input. COLMAP calibration is used only to undistort and resize the
shared RGB preprocessing and to build independent evaluation cameras.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import http.client
import zipfile

import numpy as np
from PIL import Image

from p4.common import ROOT, atomic_json, load_json, sha256
from p4.data import PROTOCOL, _valid_pose, canonical_hash, resize_affine, split_for_index, undistort_rgb
from p4.geometry import as_homogeneous, invert_pose, read_colmap_text

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
COLMAP_FORMAT_SOURCE = "https://colmap.github.io/format.html"


def _safe_scene(scene):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", scene):
        raise ValueError("Scene must be a plain alphanumeric directory name")
    return scene


def _members(archive):
    """Validate all archive names before any extraction, including omitted scenes."""
    members, seen = archive.infolist(), set()
    if len(members) > 100000 or sum(m.file_size for m in members) > 64 * 1024**3:
        raise ValueError("Extra-data archive exceeds the 64 GiB / 100000 entry limit")
    for member in members:
        path = PurePosixPath(member.filename)
        if (not member.filename or path.is_absolute() or ".." in path.parts
                or "\\" in member.filename or ":" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError(f"Unsafe archive member: {member.filename}")
        key = path.as_posix().rstrip("/").casefold()
        if key in seen:
            raise ValueError(f"Duplicate archive member: {member.filename}")
        seen.add(key)
    return members


def _validate_archive(path, expected_bytes, expected_sha256=None, expected_md5=None):
    if path.stat().st_size != expected_bytes:
        raise ValueError("Archive length differs from the pinned official object")
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
            md5.update(block)
    digest = sha.hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("Archive SHA256 mismatch")
    if expected_md5 and md5.hexdigest() != expected_md5:
        raise ValueError("Archive official MD5 mismatch; all bytes retained for inspection")
    with zipfile.ZipFile(path) as archive:
        _members(archive)
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
    return {"bytes": expected_bytes, "sha256": digest, "md5": md5.hexdigest(),
            "official_md5_verified": bool(expected_md5), "zip_crc_verified": True,
            "sha256_authority": "configured_digest" if expected_sha256 else "locally_computed"}


def _pid_alive(pid):
    """Conservative liveness check; never send a signal on Windows."""
    if pid <= 0:
        raise ValueError("The recorded legacy PID must be positive")
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        kernel.WaitForSingleObject.restype = ctypes.c_ulong
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only.
        if not handle:
            if ctypes.get_last_error() == 87:  # ERROR_INVALID_PARAMETER: no such PID.
                return False
            raise RuntimeError("Cannot establish whether the recorded legacy process has stopped")
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def adopt_legacy_archive(path, url, expected_bytes, expected_etag, expected_generation, expected_md5, legacy_pid):
    """Retain an unverified legacy prefix, requiring the official whole-file MD5.

    The HEAD response identifies the suffix source; it does not validate any
    retained prefix bytes. A separate evidence record preserves that distinction.
    """
    if (not url.startswith("https://") or expected_bytes <= 0 or not expected_etag
            or not expected_generation or not re.fullmatch(r"[0-9a-f]{32}", expected_md5 or "")):
        raise ValueError("Adoption requires the pinned HTTPS object, size, ETag, generation and official MD5")
    path = Path(path)
    part = path.with_name(path.name + ".part")
    lock = path.with_name(path.name + ".download.lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Another download owns the archive lock; retained prefix untouched") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "operation": "adopt_legacy", "archive": str(path.resolve())}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if _pid_alive(legacy_pid):
            raise RuntimeError("Recorded legacy download PID is still alive; adoption refused")
        if path.exists() or not part.is_file() or not 0 < part.stat().st_size <= expected_bytes:
            raise ValueError("Adoption requires a retained partial archive and no published archive")
        identity_path = part.with_name(part.name + ".identity.json")
        evidence_path = path.with_name(path.name + ".adoption.json")
        identity = {"url": url, "bytes": expected_bytes, "etag": str(expected_etag).strip('"'),
                    "generation": str(expected_generation)}
        if identity_path.exists():
            raise ValueError("Source identity already exists; use normal resume instead of adoption")
        request = urllib.request.Request(url, method="HEAD", headers={"If-Match": '"' + identity["etag"] + '"'})
        with urllib.request.urlopen(request, timeout=30) as response:
            # GCS commonly sends CRC32C and MD5 in separate repeated headers.
            hash_headers = (response.headers.get_all("x-goog-hash", []) if hasattr(response.headers, "get_all")
                            else [response.headers.get("x-goog-hash", "")])
            md5_values = {value for header in hash_headers for item in header.split(",") if "=" in item
                          for key, value in [item.strip().split("=", 1)] if key == "md5"}
            if len(md5_values) != 1:
                raise ValueError("Official object HEAD must publish one unambiguous MD5")
            try:
                official_md5 = base64.b64decode(md5_values.pop(), validate=True).hex()
            except ValueError as error:
                raise ValueError("Official object HEAD has an invalid MD5") from error
            observed = {"url": response.geturl(), "bytes": int(response.headers.get("Content-Length", -1)),
                        "etag": response.headers.get("ETag", "").strip('"'),
                        "generation": response.headers.get("x-goog-generation")}
            if response.status != 200 or observed != identity or official_md5 != expected_md5:
                raise ValueError("Official object HEAD metadata differs from the pinned size/ETag/generation/MD5")
        before = part.stat()
        prefix_sha256 = sha256(part)
        after = part.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or _pid_alive(legacy_pid):
            raise RuntimeError("Legacy prefix changed during adoption; retained without a source receipt")
        evidence = {"schema_version": 1, "status": "legacy_prefix_unverified", "prefix_verified": False,
                    "prefix_bytes": after.st_size, "prefix_sha256_locally_computed": prefix_sha256,
                    "source_identity": identity, "official_md5": expected_md5,
                    "official_md5_source": "HTTPS_HEAD_x-goog-hash", "legacy_pid": legacy_pid,
                    "required_before_publication": ["official_whole_file_md5", "zip_crc", "local_sha256"],
                    "adopted_unix": time.time()}
        if evidence_path.exists():
            previous = load_json(evidence_path)
            for key in ("prefix_bytes", "prefix_sha256_locally_computed", "source_identity", "official_md5"):
                if previous.get(key) != evidence[key]:
                    raise ValueError("Existing legacy-adoption evidence differs; retained for inspection")
            evidence = previous
        else:
            atomic_json(evidence_path, evidence)
        atomic_json(identity_path, identity)  # Publish only after durable unverified-prefix evidence.
        return evidence
    finally:
        lock.unlink()


def download_archive(path, url, expected_bytes, expected_sha256=None, expected_etag=None, expected_generation=None,
                     *, max_seconds=None, range_bytes=64 * 1024**2, progress_path=None, verify_only=False, expected_md5=None):
    """Download under one owned lock, retaining partial bytes and object identity.

    A bounded transfer deliberately leaves final SHA/ZIP-CRC validation to the
    separate ``verify`` command, so hashing a 12.5 GB ZIP cannot overrun the
    transfer budget. The default remains download-and-verify for CPU setup.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".download.lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Another download owns {lock}; verify its PID before recovering a stale lock") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "archive": str(path.resolve()), "started_unix": time.time()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        return _download_archive(path, url, expected_bytes, expected_sha256, expected_etag, expected_generation,
                                 max_seconds=max_seconds, range_bytes=range_bytes, progress_path=progress_path,
                                 verify_only=verify_only, expected_md5=expected_md5)
    finally:
        lock.unlink()  # This call created the exclusive marker; archive evidence is untouched.


def _download_archive(path, url, expected_bytes, expected_sha256=None, expected_etag=None, expected_generation=None,
                      *, max_seconds=None, range_bytes=64 * 1024**2, progress_path=None, verify_only=False, expected_md5=None):
    if (not url.startswith("https://") or expected_bytes <= 0 or range_bytes <= 0
            or (max_seconds is not None and max_seconds <= 0)):
        raise ValueError("A pinned HTTPS URL and positive byte/time/range limits are required")
    started, last_report = time.monotonic(), 0.
    part = path.with_name(path.name + ".part")
    identity_path = part.with_name(part.name + ".identity.json")
    offset = part.stat().st_size if part.exists() else 0
    starting_offset = offset
    adoption_path = path.with_name(path.name + ".adoption.json")
    adoption = load_json(adoption_path) if adoption_path.exists() else None
    if adoption:
        source = adoption.get("source_identity", {})
        if (source.get("url") != url or source.get("bytes") != expected_bytes
                or (expected_etag and source.get("etag") != str(expected_etag).strip('"'))
                or (expected_generation and source.get("generation") != str(expected_generation))
                or adoption.get("status") != "legacy_prefix_unverified" or adoption.get("prefix_verified") is not False
                or not re.fullmatch(r"[0-9a-f]{32}", adoption.get("official_md5", ""))
                or (expected_md5 and expected_md5 != adoption["official_md5"])):
            raise ValueError("Legacy adoption evidence differs from the configured source")
        expected_md5 = adoption["official_md5"]  # Cannot bypass this guard by omitting the CLI configuration.
        expected_etag = source["etag"]
        expected_generation = source["generation"]
    if expected_md5 and not re.fullmatch(r"[0-9a-f]{32}", expected_md5):
        raise ValueError("Expected MD5 must be a lowercase 32-digit hexadecimal checksum")

    def progress(status, reason=None, force=False):
        nonlocal last_report
        now = time.monotonic()
        result = {"status": status, "reason": reason, "pid": os.getpid(), "archive": str(path.resolve()),
                  "bytes": offset, "expected_bytes": expected_bytes, "remaining_bytes": expected_bytes - offset,
                  "transfer_seconds": now - started, "bytes_this_process": offset - starting_offset,
                  "updated_unix": time.time()}
        if progress_path is not None and (force or now - last_report >= 5):
            atomic_json(Path(progress_path), result)
            print(json.dumps(result, separators=(",", ":")), flush=True)
            last_report = now
        return result

    if path.exists():
        if path.stat().st_size != expected_bytes:
            raise ValueError("Completed archive length differs from the pinned object")
        offset = expected_bytes
        if max_seconds is not None and not verify_only:
            return progress("downloaded_needs_verification", "run_verify", True)
        result = {"status": "complete", **_validate_archive(path, expected_bytes, expected_sha256, expected_md5)}
        if adoption:
            result["legacy_adoption"] = adoption
        receipt_path = path.with_name(path.name + ".receipt.json")
        if receipt_path.exists():
            result = {**load_json(receipt_path), **result}
        atomic_json(receipt_path, {"url": url, **result})
        progress("complete", force=True)
        return result
    if offset > expected_bytes:
        raise ValueError("Partial archive exceeds expected length; retained for inspection")
    identity = load_json(identity_path) if identity_path.exists() else None
    if identity and (identity.get("url") != url or identity.get("bytes") != expected_bytes
                     or (expected_etag and identity.get("etag") != str(expected_etag).strip('"'))
                     or (expected_generation and identity.get("generation") != str(expected_generation))):
        raise ValueError("Partial archive belongs to a different source object")
    if offset and not identity and not expected_sha256:
        raise ValueError("Resume requires the retained source identity receipt; partial archive retained")
    if verify_only and offset != expected_bytes:
        raise ValueError("Verification requires every archive byte; partial transfer retained")
    progress("downloading", force=True)
    failures = 0
    while offset < expected_bytes:
        if max_seconds is not None and time.monotonic() - started >= max_seconds:
            return progress("paused_at_safe_boundary", "max_seconds", True)
        pinned_etag = expected_etag or (identity or {}).get("etag")
        pinned_generation = expected_generation or (identity or {}).get("generation")
        if offset and not pinned_etag and not pinned_generation:
            raise ValueError("Resume requires the source ETag or generation; partial archive retained")
        end = min(offset + range_bytes, expected_bytes) - 1
        headers = {"User-Agent": "Project4-extra-data/1.0", "Range": f"bytes={offset}-{end}"}
        if pinned_etag:
            headers["If-Match"] = '"' + str(pinned_etag).strip('"') + '"'
        timeout = 30 if max_seconds is None else max(1., min(30., max_seconds - (time.monotonic() - started)))
        attempt_offset = offset
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError("Download returned HTML instead of the dataset archive")
                if response.status == 206:
                    content_range = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if (not content_range or int(content_range[1]) != offset or int(content_range[2]) != end
                            or int(content_range[3]) != expected_bytes):
                        raise ValueError("Unexpected archive Content-Range")
                elif response.status != 200 or offset or end != expected_bytes - 1:
                    raise ValueError("Server refused the bounded range; partial archive retained")
                etag = response.headers.get("ETag", "").strip('"') or None
                generation = response.headers.get("x-goog-generation")
                if pinned_etag and etag != str(pinned_etag).strip('"'):
                    raise ValueError("Archive ETag changed; partial archive retained")
                if pinned_generation and generation != str(pinned_generation):
                    raise ValueError("Archive generation changed; partial archive retained")
                observed = {"url": url, "bytes": expected_bytes, "etag": etag, "generation": generation}
                if identity and observed != identity:
                    raise ValueError("Partial archive source identity changed")
                atomic_json(identity_path, observed)
                identity = observed
                with part.open("ab" if offset else "wb") as stream:
                    while offset <= end:
                        if max_seconds is not None and time.monotonic() - started >= max_seconds:
                            stream.flush()
                            os.fsync(stream.fileno())
                            return progress("paused_at_safe_boundary", "max_seconds", True)
                        chunk = response.read(min(1024**2, end + 1 - offset))
                        if not chunk:
                            raise http.client.IncompleteRead(b"", end + 1 - offset)
                        if len(chunk) > end + 1 - offset:
                            raise ValueError("Download exceeded the verified range")
                        stream.write(chunk)
                        stream.flush()
                        offset += len(chunk)
                        progress("downloading")
                    os.fsync(stream.fileno())
                failures = 0
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as error:
            # Resume from only the bytes actually persisted; never reset/truncate.
            offset = part.stat().st_size if part.exists() else 0
            failures = failures + 1 if offset == attempt_offset else 0
            progress("retrying", f"{type(error).__name__}: {error}", True)
            if failures >= 3:
                return progress("paused_at_safe_boundary", "three_network_failures", True)
    if max_seconds is not None and not verify_only:
        return progress("downloaded_needs_verification", "run_verify", True)
    progress("verifying_sha256_and_zip_crc", force=True)
    receipt = {"status": "complete", **_validate_archive(part, expected_bytes, expected_sha256, expected_md5)}
    if identity_path.exists():
        receipt["source_identity"] = load_json(identity_path)
    if adoption:
        receipt["legacy_adoption"] = adoption
    part.replace(path)
    atomic_json(path.with_name(path.name + ".receipt.json"), {"url": url, **receipt})
    if identity_path.exists():
        identity_path.unlink()  # Identity is retained in the verified completed receipt.
    progress("complete", force=True)
    return receipt


def extract_scenes(archive_path, destination, scenes=("room", "garden"), *, expected_bytes=None, expected_md5=None):
    """Extract only original RGB and sparse references; preserve the full ZIP."""
    archive_path, destination = Path(archive_path), Path(destination)
    scenes = sorted({_safe_scene(scene) for scene in scenes})
    if not scenes:
        raise ValueError("Select at least one extra scene")
    adoption_path = archive_path.with_name(archive_path.name + ".adoption.json")
    if adoption_path.exists():
        adoption = load_json(adoption_path)
        adopted_bytes = adoption.get("source_identity", {}).get("bytes")
        adopted_md5 = adoption.get("official_md5", "")
        if (not re.fullmatch(r"[0-9a-f]{32}", adopted_md5) or not isinstance(adopted_bytes, int)
                or (expected_md5 and expected_md5 != adopted_md5)
                or (expected_bytes and expected_bytes != adopted_bytes)):
            raise ValueError("Extraction source differs from legacy adoption evidence")
        expected_bytes, expected_md5 = adopted_bytes, adopted_md5
    if expected_md5:
        digest = _validate_archive(archive_path, expected_bytes, expected_md5=expected_md5)["sha256"]
    else:
        digest = sha256(archive_path)
    if destination.exists():
        receipt = load_json(destination / "extraction.json")
        if receipt.get("archive_sha256") != digest or receipt.get("scenes") != scenes:
            raise ValueError("Existing extraction has different archive/scenes; choose a fresh destination")
        for item in receipt["files"]:
            if sha256(destination / item["path"]) != item["sha256"]:
                raise ValueError("Previously extracted data changed")
        return receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=destination.name + ".staging-", dir=destination.parent))
    try:
        files = []
        with zipfile.ZipFile(archive_path) as archive:
            for member in _members(archive):
                p = PurePosixPath(member.filename)
                selected = (len(p.parts) == 3 and p.parts[0] in scenes and p.parts[1] == "images"
                            and p.suffix.lower() in IMAGE_SUFFIXES) or (
                            len(p.parts) == 4 and p.parts[0] in scenes and p.parts[1:3] == ("sparse", "0")
                            and p.suffix in (".bin", ".txt"))
                if member.is_dir() or not selected:
                    continue
                target = stage.joinpath(*p.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024**2)
                files.append({"path": p.as_posix(), "bytes": target.stat().st_size, "sha256": sha256(target)})
        for scene in scenes:
            if not (stage / scene / "images").is_dir() or not (stage / scene / "sparse/0").is_dir():
                raise ValueError(f"Archive lacks the expected original images/sparse layout for {scene}")
        receipt = {"archive_sha256": digest, "scenes": scenes, "files": files,
                   "selection": "original_images_and_sparse_reference_only", "source_archive_retained": True}
        atomic_json(stage / "extraction.json", receipt)
        stage.replace(destination)
        return receipt
    finally:
        if stage.exists():
            # Only this call's freshly created unpublished staging directory.
            shutil.rmtree(stage)


def _brown_distortion(model, params):
    params = np.asarray(params, dtype=float)
    if model in ("PINHOLE", "SIMPLE_PINHOLE"):
        return [0.] * 5
    if model == "SIMPLE_RADIAL":
        return [float(params[3]), 0., 0., 0., 0.]
    if model == "RADIAL":
        return [float(params[3]), float(params[4]), 0., 0., 0.]
    if model == "OPENCV":
        return [float(params[4]), float(params[5]), float(params[6]), float(params[7]), 0.]
    raise ValueError(f"Unsupported distorted source camera {model}; explicitly undistort it first")


def read_reference_model(sparse):
    """Read official COLMAP w2c; native API handles binary versions and rig poses."""
    sparse = Path(sparse)
    if any((sparse / name).exists() for name in ("cameras.bin", "images.bin", "points3D.bin")):
        if not all((sparse / name).is_file() for name in ("cameras.bin", "images.bin", "points3D.bin")):
            raise ValueError("Incomplete binary COLMAP model")
        import pycolmap
        reconstruction = pycolmap.Reconstruction(str(sparse))
        frames = []
        for image in reconstruction.images.values():
            camera = reconstruction.cameras[image.camera_id]
            model = camera.model.name
            frames.append({"name": image.name, "camera_id": int(image.camera_id),
                           "image_id": int(image.image_id), "size": (camera.width, camera.height),
                           "K_colmap": camera.calibration_matrix(), "camera_model": model,
                           "distortion": _brown_distortion(model, camera.params),
                           "w2c": as_homogeneous(image.cam_from_world().matrix())})
        suffix = ".bin"
    else:
        reconstruction = read_colmap_text(sparse)
        frames = []
        for image in reconstruction.images.values():
            camera = reconstruction.cameras[image.camera_id]
            frames.append({"name": image.name, "camera_id": image.camera_id, "image_id": image.image_id,
                           "size": (camera.width, camera.height), "K_colmap": camera.K,
                           "camera_model": "PINHOLE", "distortion": [0.] * 5, "w2c": image.w2c})
        suffix = ".txt"
    metadata = [{"path": path.name, "sha256": sha256(path)} for path in sorted(sparse.glob("*" + suffix))]
    return frames, metadata


def prepare_colmap_scene(raw_scene, output_root, scene, long_edge=512, images="images", sparse="sparse/0",
                         source_url="https://jonbarron.info/mipnerf360/", expected_frames=None):
    """Publish exact RGB membership with evaluation-only camera metadata atomically."""
    _safe_scene(scene)
    if long_edge <= 0:
        raise ValueError("Image long edge must be positive")
    raw_scene, output_root = Path(raw_scene).resolve(), Path(output_root).resolve()
    image_root, model_root = (raw_scene / images).resolve(), (raw_scene / sparse).resolve()
    if not image_root.is_relative_to(raw_scene) or not model_root.is_relative_to(raw_scene):
        raise ValueError("Source image/model directories must stay inside the raw scene")
    sources = sorted(p for p in image_root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if expected_frames is not None and len(sources) != expected_frames:
        raise ValueError("Source RGB count differs from the pinned official scene")
    records, metadata = read_reference_model(model_root)
    by_name = {row["name"]: row for row in records}
    if len(by_name) != len(records) or set(by_name) != {p.name for p in sources} or len(sources) < 8:
        raise ValueError("Every original RGB needs exactly one reference camera, with at least eight images")
    output_names = [p.stem + ".png" for p in sources]
    if len(set(name.casefold() for name in output_names)) != len(output_names):
        raise ValueError("Source basenames collide after lossless PNG conversion")
    metadata = [{**row, "path": (model_root / row["path"]).relative_to(raw_scene).as_posix()} for row in metadata]
    settings = {"protocol": {**PROTOCOL, "name": "project4-extra-colmap-mod8-v1"}, "long_edge": long_edge,
                "upscale": False, "resize": "Pillow_LANCZOS_pixel_center", "source_url": source_url,
                "source_images": images, "source_sparse": sparse, "output_format": "RGB_PNG",
                "undistortion": "Brown_Conrady_bilinear_original_K_v1",
                "smoke_selection": "first_8_train_frames_for_overlap"}
    protocol_hash = canonical_hash(settings)
    destination = output_root / scene
    if destination.exists():
        manifest = load_json(destination / "manifest.json")
        if (manifest.get("protocol_hash") != protocol_hash or manifest.get("source_metadata") != metadata
                or manifest.get("frame_count") != len(sources)
                or len(manifest.get("frames", [])) != len(sources)):
            raise ValueError("Existing prepared data differs from source/protocol; use a fresh output root")
        if sha256(destination / "eval_reference.json") != manifest.get("eval_reference_sha256"):
            raise ValueError("Independent reference file changed")
        for index, (frame, path, name) in enumerate(zip(manifest["frames"], sources, output_names)):
            if (frame["original_index"] != index or frame["image_name"] != name
                    or frame["split"] != split_for_index(index)
                    or frame["source_sha256"] != sha256(path)
                    or frame["processed_path"] != f"{split_for_index(index)}/images/{name}"
                    or sha256(destination / frame["processed_path"]) != frame["processed_sha256"]):
                raise ValueError("Prepared RGB membership, split, or pixels changed")
        for name in manifest["smoke8_images"]:
            if sha256(destination / "smoke8/images" / name) != sha256(destination / "train/images" / name):
                raise ValueError("Smoke RGB changed")
        return manifest
    output_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=scene + ".staging-", dir=output_root))
    try:
        frames, reference_frames = [], []
        for index, (path, name) in enumerate(zip(sources, output_names)):
            row = by_name[path.name]
            split = split_for_index(index)
            relative = f"{split}/images/{name}"
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _valid_pose(row["w2c"])
            k = np.asarray(row["K_colmap"], dtype=float).copy()
            # COLMAP coordinates have first center .5; data/evaluate share center 0.
            k[:2, 2] -= .5
            with Image.open(path) as image:
                if image.size != tuple(row["size"]):
                    raise ValueError("Source RGB size differs from camera; use original images, not images_2/4")
                width, height = image.size
                ratio = min(1., long_edge / max(width, height))
                size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
                image = undistort_rgb(image.convert("RGB"), k, row["distortion"])
                if image.size != size:
                    image = image.resize(size, Image.Resampling.LANCZOS)
                image.save(target)
            affine = resize_affine((width, height), size)
            frames.append({"original_index": index, "image_name": name, "source_image_name": path.name,
                           "split": split, "source_path": path.relative_to(raw_scene).as_posix(),
                           "source_sha256": sha256(path), "processed_path": relative,
                           "processed_sha256": sha256(target), "original_size": [width, height],
                           "processed_size": list(size), "original_to_processed_resize_affine": affine.tolist(),
                           "affine_domain": "undistorted_original_integer_pixel_centers"})
            reference_frames.append({"original_index": index, "image_name": name, "split": split,
                                     "processed_path": relative, "c2w": invert_pose(row["w2c"]).tolist(),
                                     "K_original": k.tolist(), "K_processed": (affine @ k).tolist(),
                                     "distortion_original": row["distortion"], "distortion_processed": [0.] * 5,
                                     "source_camera_model": row["camera_model"], "source_camera_id": row["camera_id"],
                                     "source_image_id": row["image_id"], "source_image_name": path.name})
        smoke_names = [frame["image_name"] for frame in frames if frame["split"] == "train"][:8]
        smoke_dir = stage / "smoke8/images"
        smoke_dir.mkdir(parents=True)
        for name in smoke_names:
            try:
                os.link(stage / "train/images" / name, smoke_dir / name)
            except OSError:
                shutil.copyfile(stage / "train/images" / name, smoke_dir / name)
        reference = {"schema_version": 1, "scene": scene, "protocol_hash": protocol_hash,
                     "pixel_coordinates": "integer_pixel_centers", "usage": "independent_evaluation_only",
                     "pose_convention_verified": True, "pose_convention_unverified": False,
                     "pose_convention": "camera_to_world_opencv", "reference_kind": "SfM_reference_nonmetric_not_ground_truth",
                     "convention_evidence": {"format": COLMAP_FORMAT_SOURCE,
                                             "conversion": "official_COLMAP_w2c_inverted_once_to_c2w"},
                     "source_url": source_url, "source_metadata": metadata,
                     "reference_reconstruction_may_use_all_RGB": True, "frames": reference_frames}
        atomic_json(stage / "eval_reference.json", reference)
        manifest = {"schema_version": 1, "scene": scene, "frame_count": len(frames),
                    "protocol_hash": protocol_hash, "preprocessing": settings, "source_metadata": metadata,
                    "counts": {split: sum(frame["split"] == split for frame in frames)
                               for split in ("train", "validation", "test")}, "smoke8_images": smoke_names,
                    "eval_reference_sha256": sha256(stage / "eval_reference.json"), "frames": frames}
        atomic_json(stage / "manifest.json", manifest)
        stage.replace(destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)  # Only unpublished files created in this function.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("adopt", "download", "verify", "extract", "prepare"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/extra_data.json")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--scene", action="append", help="Configured scene(s); defaults to room and garden")
    parser.add_argument("--max-seconds", type=float, help="Bound transfers; run verify separately after all bytes arrive")
    parser.add_argument("--range-mib", type=int, default=64, help="Maximum bytes per HTTP request, in MiB")
    parser.add_argument("--legacy-pid", type=int, help="Recorded stopped legacy downloader PID; required only for explicit adoption")
    args = parser.parse_args(argv)
    config = load_json(args.config)
    specs = [row for row in config["scenes"] if not args.scene or row["scene"] in args.scene]
    if not specs or (args.scene and set(args.scene) != {row["scene"] for row in specs}):
        raise ValueError("Scene selection is outside the extra-data config")
    archive = config["archive"]
    if args.command == "adopt":
        if not args.legacy_pid:
            parser.error("adopt requires --legacy-pid from the original download process record")
        result = adopt_legacy_archive(args.root / archive["path"], archive["url"], archive["bytes"],
                                      archive.get("etag"), archive.get("google_generation"), archive.get("md5"), args.legacy_pid)
    elif args.command in ("download", "verify"):
        result = download_archive(args.root / archive["path"], archive["url"], archive["bytes"], archive.get("sha256"),
                                  archive.get("etag"), archive.get("google_generation"),
                                  max_seconds=args.max_seconds, range_bytes=args.range_mib * 1024**2,
                                  progress_path=args.root / "logs/extra_data_download.json", verify_only=args.command == "verify",
                                  expected_md5=archive.get("md5"))
    elif args.command == "extract":
        result = extract_scenes(args.root / archive["path"], args.root / config["raw_root"], [row["folder"] for row in specs],
                                expected_bytes=archive["bytes"], expected_md5=archive.get("md5"))
    else:
        result = [prepare_colmap_scene(args.root / config["raw_root"] / row["folder"],
                                      args.root / config["prepared_root"], row["scene"], config["image_long_edge"],
                                      row["images"], row["sparse"], config["source_page"], row.get("source_rgb_count")) for row in specs]
        result = [{key: row[key] for key in ("scene", "frame_count", "counts", "protocol_hash")} for row in result]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
