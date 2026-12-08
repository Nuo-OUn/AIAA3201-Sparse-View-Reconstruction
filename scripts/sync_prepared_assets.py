"""Resume verified public weights to the fixed primary HPC; no jobs or tokens.

Only weights/ paths declared in the official local asset lock are accepted.
Remote identity-bound partials survive interruption. Complete files are checked
by SHA-256 before atomic, exclusive publication; group receipts publish last.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from scripts.fetch_later_assets import download_lock

HOST = "hyan904@hpc2login.hpc.hkust-gz.edu.cn"
REMOTE_ROOT = "/hpc2hdd/home/hyan904/project/Project_4"
REMOTE_PYTHON = REMOTE_ROOT + "/envs/part1/bin/python"
GROUPS = {"part2": "i3dgs", "part3": "geoquery"}


class UploadPaused(RuntimeError):
    pass


def checked_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid weights path")
    parts = value.split("/")
    if len(parts) < 3 or parts[0] != "weights" or parts[1] not in GROUPS.values() or any(p in {"", ".", ".."} for p in parts):
        raise ValueError("Paths must stay in the declared weights subtree")
    return PurePosixPath(value)


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise UploadPaused("Preparation/upload time budget reached")


def validate_local(path, spec, deadline):
    check_deadline(deadline)
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Missing or wrong-size asset: {path}")
    digest = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(spec["bytes"]).encode() + b"\0")
    with path.open("rb") as stream:
        while True:
            check_deadline(deadline)
            block = stream.read(4 * 1024**2)
            if not block:
                break
            digest.update(block)
            if not spec.get("sha256"):
                blob.update(block)
    check_deadline(deadline)
    if spec.get("sha256"):
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError(f"Official SHA-256 mismatch: {path}")
    elif blob.hexdigest() != spec["git_blob"]:
        raise ValueError(f"Pinned Git blob mismatch: {path}")
    return digest.hexdigest()


def verified_group(group, root=ROOT, deadline=None):
    """Recheck the complete receipt against official pins and local file bytes."""
    if group not in GROUPS:
        raise ValueError("Unknown asset group")
    check_deadline(deadline)
    root = Path(root)
    lock_path = root / "configs/later_assets.lock.json"
    lock = load_json(lock_path)
    if lock.get("endpoint") != "https://huggingface.co" or lock.get("public_only") is not True:
        raise ValueError("Only officially pinned public assets may be uploaded")
    receipt_path = root / "weights" / GROUPS[group] / "verified.json"
    receipt = load_json(receipt_path)
    if (receipt.get("status") != "verified" or receipt.get("group") != group
            or receipt.get("asset_lock_sha256") != sha256(lock_path)):
        raise ValueError("Asset receipt is unverified or belongs to another lock")
    entries = {row["path"]: row for row in receipt["files"]}
    if len(entries) != len(receipt["files"]):
        raise ValueError("Duplicate receipt paths")
    expected, result = set(), []
    for asset in lock["assets"]:
        if asset["group"] != group:
            continue
        for spec in asset["files"]:
            relative = checked_relative(asset["destination"] + "/" + spec["filename"]).as_posix()
            if not relative.startswith("weights/" + GROUPS[group] + "/") or relative.endswith("/verified.json") or relative in expected:
                raise ValueError("Conflicting or wrong-group asset destination")
            expected.add(relative)
            path = root / relative
            if not path.resolve().is_relative_to((root / "weights").resolve()):
                raise ValueError("Local asset symlink escapes weights")
            digest = validate_local(path, spec, deadline)
            entry = entries.get(relative, {})
            wanted = {"path": relative, "repo": asset["repo"], "revision": asset["revision"], "filename": spec["filename"],
                      "bytes": spec["bytes"], "sha256": digest, "official_sha256": spec.get("sha256")}
            if entry != wanted:
                raise ValueError("Receipt disagrees with the official lock or local bytes")
            result.append(wanted)
    if not expected or set(entries) != expected:
        raise ValueError("Receipt must cover exactly every declared group file")
    return result, receipt_path, receipt


# Self-contained standard-library worker; the only remote mutation surface is
# the resolved weights tree (whose top-level HPC symlink is intentional).
_REMOTE_BODY = r'''
import base64, hashlib, json, os, re, sys
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def emit(value):
    print(json.dumps(value), flush=True)

def safe(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or any(ord(c) < 32 for c in value):
        raise ValueError('Invalid weights path')
    parts = value.split('/')
    if len(parts) < 3 or parts[0] != 'weights' or parts[1] not in ('i3dgs', 'geoquery') or any(p in ('', '.', '..') for p in parts):
        raise ValueError('Path escaped the declared weights subtree')
    base = (Path(ROOT) / 'weights').resolve()
    target = Path(ROOT).joinpath(*parts)
    if os.path.commonpath([str(base), str(target.resolve())]) != str(base) or target.is_symlink():
        raise ValueError('Asset/sidecar symlink escaped the weights tree or replaced a file')
    return target

def check_file(path, size, expected):
    if not path.is_file() or path.stat().st_size != size or digest(path) != expected:
        raise ValueError('Existing final or completed partial conflicts with pinned bytes')

def check_receipt(path):
    receipt = json.loads(path.read_text(encoding='utf-8'))
    lockpath = Path(ROOT) / 'configs/later_assets.lock.json'
    lock = json.loads(lockpath.read_text(encoding='utf-8'))
    if receipt.get('status') != 'verified' or receipt.get('asset_lock_sha256') != digest(lockpath):
        raise ValueError('Group receipt does not match the deployed asset lock')
    group = receipt.get('group')
    directory = {'part2': 'i3dgs', 'part3': 'geoquery'}.get(group)
    if directory is None or request['path'] != 'weights/' + directory + '/verified.json':
        raise ValueError('Invalid group receipt target')
    entries = {row['path']: row for row in receipt['files']}
    expected = set()
    for asset in lock['assets']:
        if asset['group'] != group:
            continue
        for spec in asset['files']:
            name = asset['destination'] + '/' + spec['filename']
            expected.add(name)
            row = entries.get(name, {})
            if (row.get('repo') != asset['repo'] or row.get('revision') != asset['revision']
                    or row.get('filename') != spec['filename'] or row.get('bytes') != spec['bytes']
                    or row.get('official_sha256') != spec.get('sha256')):
                raise ValueError('Receipt metadata differs from official lock')
            final = safe(name)
            check_file(final, row['bytes'], row['sha256'])
            if spec.get('sha256') and row['sha256'] != spec['sha256']:
                raise ValueError('Receipt hash differs from official hash')
            if not spec.get('sha256'):
                data = final.read_bytes()
                blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
                if blob != spec['git_blob']:
                    raise ValueError('Pinned Git blob differs')
    if not expected or set(entries) != expected or len(entries) != len(receipt['files']):
        raise ValueError('Group receipt coverage differs from official lock')

def main():
    identity = {k: request[k] for k in ('path', 'bytes', 'sha256', 'receipt')}
    if type(identity['bytes']) is not int or identity['bytes'] < 0 or not re.fullmatch('[0-9a-f]{64}', identity['sha256']):
        raise ValueError('Invalid upload identity')
    final = safe(identity['path'])
    if identity['path'].endswith('/verified.json') != (identity['receipt'] is True):
        raise ValueError('Receipts must use the group verification operation')
    partial = safe(identity['path'] + '.upload.part')
    metadata = safe(identity['path'] + '.upload.part.json')
    lockfile = safe(identity['path'] + '.upload.lock')
    final.parent.mkdir(parents=True, exist_ok=True)
    with lockfile.open('a+b') as lock:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            check_file(final, identity['bytes'], identity['sha256'])
            if identity['receipt']:
                check_receipt(final)
            emit({'status': 'complete', 'bytes': identity['bytes'], 'sha256': identity['sha256'], 'already_present': True})
            return
        if partial.exists() and not metadata.is_file():
            raise ValueError('Unidentified partial retained; refusing to append')
        if metadata.exists() and json.loads(metadata.read_text()) != identity:
            raise ValueError('Partial belongs to another pinned asset')
        if not metadata.exists():
            with metadata.open('x', encoding='utf-8') as f:
                json.dump(identity, f)
                f.flush(); os.fsync(f.fileno())
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > identity['bytes']:
            raise ValueError('Partial exceeds declared size')
        emit({'status': 'ready', 'offset': offset})
        with partial.open('ab') as f:
            while offset < identity['bytes']:
                block = sys.stdin.buffer.read(min(1024**2, identity['bytes'] - offset))
                if not block:
                    f.flush(); os.fsync(f.fileno())
                    emit({'status': 'partial', 'bytes': offset})
                    raise SystemExit(2)
                f.write(block)
                offset += len(block)
            f.flush(); os.fsync(f.fileno())
        if sys.stdin.buffer.read(1):
            raise ValueError('Upload exceeded declared size')
        check_file(partial, identity['bytes'], identity['sha256'])
        if identity['receipt']:
            check_receipt(partial)
        # link publishes atomically and exclusively; unlike rename it cannot
        # overwrite a final created by another process between our checks.
        try:
            os.link(str(partial), str(final))
        except FileExistsError:
            check_file(final, identity['bytes'], identity['sha256'])
        partial.unlink()  # Retained final was verified; identity receipt stays.
        emit({'status': 'complete', 'bytes': identity['bytes'], 'sha256': identity['sha256'], 'already_present': False})

request = json.loads(base64.urlsafe_b64decode(sys.argv[1]).decode())
try:
    main()
except Exception as error:
    emit({'status': 'error', 'error_type': type(error).__name__, 'error': str(error)})
    raise SystemExit(1)
'''


def remote_source(root=REMOTE_ROOT):
    return "ROOT = " + repr(str(root)) + "\n" + _REMOTE_BODY


def ssh_command(identity):
    payload = base64.urlsafe_b64encode(json.dumps(identity, separators=(",", ":")).encode()).decode()
    command = shlex.join([REMOTE_PYTHON, "-u", "-c", remote_source(), payload])
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", HOST, command]


@contextmanager
def bounded_process(command, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise UploadPaused("Upload time budget reached")
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    expired = threading.Event()
    def stop():
        if process.poll() is None:
            expired.set()
            process.kill()
    timer = threading.Timer(remaining, stop)
    timer.daemon = True
    timer.start()
    try:
        yield process
    except (BrokenPipeError, OSError, ValueError) as error:
        if expired.is_set():
            raise UploadPaused("SSH transfer deadline reached; remote prefix retained") from error
        raise
    except subprocess.TimeoutExpired as error:
        raise UploadPaused("SSH process exceeded its bounded deadline") from error
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()


def upload_file(path, identity, deadline, progress, command_factory=ssh_command):
    path = Path(path)
    checked_relative(identity["path"])
    with bounded_process(command_factory(identity), deadline) as process:
        first = process.stdout.readline()
        if not first:
            if time.monotonic() >= deadline:
                raise UploadPaused("SSH startup deadline reached")
            raise RuntimeError("SSH receiver did not start: " + process.stderr.read(4096).decode(errors="replace"))
        hello = json.loads(first)
        if hello.get("status") == "complete":
            if hello.get("sha256") != identity["sha256"] or hello.get("bytes") != identity["bytes"]:
                raise ValueError("Remote completion identity differs")
            progress(identity["bytes"], "verified_existing")
            return hello
        if hello.get("status") != "ready":
            raise RuntimeError("Remote receiver rejected upload: " + str(hello.get("error", hello)))
        offset = hello["offset"]
        if type(offset) is not int or not 0 <= offset <= identity["bytes"]:
            raise ValueError("Invalid remote resume offset")
        progress(offset, "resuming")
        last_report = offset
        with path.open("rb") as source:
            source.seek(offset)
            while offset < identity["bytes"]:
                if time.monotonic() >= deadline:
                    raise UploadPaused("Upload time budget reached; remote prefix retained")
                block = source.read(min(1024**2, identity["bytes"] - offset))
                if not block:
                    raise ValueError("Local verified asset was truncated during upload")
                process.stdin.write(block)
                offset += len(block)
                if offset - last_report >= 16 * 1024**2 or offset == identity["bytes"]:
                    progress(offset, "sent_unverified")
                    last_report = offset
        process.stdin.close()
        process.stdin = None
        stdout, stderr = process.communicate(timeout=max(1, deadline - time.monotonic() + 2))
        records = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        result = records[-1] if records else {}
        if process.returncode != 0 or result.get("status") != "complete":
            if time.monotonic() >= deadline:
                raise UploadPaused("Remote verification deadline reached; retained bytes can resume")
            raise RuntimeError("Remote upload/verification failed: " + str(result or stderr.decode(errors="replace")[:4096]))
        if result.get("bytes") != identity["bytes"] or result.get("sha256") != identity["sha256"]:
            raise ValueError("Remote completion identity differs")
        progress(offset, "verified")
        return result


@contextmanager
def upload_lock(path, deadline, wait=False):
    """Only wait for known OS lock contention; do not catch protected work."""
    announced = False
    with ExitStack() as stack:
        while True:
            check_deadline(deadline)
            try:
                stack.enter_context(download_lock(path))
                break
            except RuntimeError as error:
                cause = error.__cause__
                busy = (str(error) == "Another downloader owns this exact asset"
                        and isinstance(cause, OSError)
                        and cause.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK})
                if not wait or not busy:
                    raise
                if not announced:
                    print("waiting_for_lock: another asset uploader is active", flush=True)
                    announced = True
                time.sleep(min(2, max(0, deadline - time.monotonic())))
        yield


def run(groups, max_seconds=1800, root=ROOT, wait_for_receipt=False, wait_for_lock=False):
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not groups or len(groups) != len(set(groups)) or any(g not in GROUPS for g in groups):
        raise ValueError("Positive deadline and unique asset groups required")
    root, started = Path(root), time.monotonic()
    deadline = started + max_seconds
    evidence = {"status": "verifying_local", "host": HOST, "remote_root": REMOTE_ROOT, "groups": groups,
                "max_seconds": max_seconds, "completed_files": [], "completed_groups": [], "no_jobs_submitted": True}
    log = root / "logs/asset_upload_progress.json"
    def save():
        evidence.update(updated_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        atomic_json(log, evidence)
    # Waiting processes report to their own stdout, leaving the active owner's
    # progress JSON untouched until they acquire the exclusive writer lock.
    with upload_lock(root / "logs/asset_upload", deadline, wait_for_lock):
        save()
        try:
            for group in groups:
                receipt_path = root / "weights" / GROUPS[group] / "verified.json"
                if wait_for_receipt and not receipt_path.exists():
                    evidence.update(status="waiting_for_receipt", current={"group": group, "path": receipt_path.relative_to(root).as_posix()})
                    save()
                    print(f"waiting_for_receipt: {group}", flush=True)
                    while not receipt_path.exists():
                        check_deadline(deadline)
                        time.sleep(min(2, max(0, deadline - time.monotonic())))
                files, receipt_path, _ = verified_group(group, root, deadline)
                files += [{"path": receipt_path.relative_to(root).as_posix(), "bytes": receipt_path.stat().st_size, "sha256": sha256(receipt_path), "receipt": True}]
                for row in files:
                    identity = {"path": row["path"], "bytes": row["bytes"], "sha256": row["sha256"], "receipt": row.get("receipt", False)}
                    def progress(count, status):
                        evidence.update(status="uploading", current={**identity, "sent_or_verified_bytes": count, "state": status})
                        save()
                        print(f'{status}: {identity["path"]} {count:,}/{identity["bytes"]:,} bytes', flush=True)
                    result = upload_file(root / row["path"], identity, deadline, progress)
                    evidence["completed_files"].append({**identity, "remote_verified": result["status"] == "complete"})
                evidence["completed_groups"].append(group)
                save()
            evidence["status"] = "complete"
            save()
            return evidence
        except Exception as error:
            evidence.update(status="paused" if isinstance(error, UploadPaused) else "failed", error_type=type(error).__name__, error=str(error))
            save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=sorted(GROUPS), default=["part2", "part3"])
    parser.add_argument("--max-seconds", type=float, default=1800)
    parser.add_argument("--wait-for-receipt", action="store_true", help="Wait for missing group receipts within the same overall deadline")
    parser.add_argument("--wait-for-lock", action="store_true", help="Wait for an active uploader within the same overall deadline")
    args = parser.parse_args()
    try:
        result = run(args.groups, args.max_seconds, wait_for_receipt=args.wait_for_receipt, wait_for_lock=args.wait_for_lock)
        print(json.dumps({"status": result["status"], "completed_groups": result["completed_groups"]}), flush=True)
        return 0
    except UploadPaused as error:
        print("UPLOAD_PAUSED: " + str(error), flush=True)
        return 2
    except Exception as error:
        print("UPLOAD_FAILED: " + type(error).__name__ + ": " + str(error), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
