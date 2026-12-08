"""Bounded upload of the verified official Omega 416 checkpoint; no credentials."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from scripts.sync_prepared_assets import (HOST, REMOTE_ROOT, REMOTE_PYTHON, UploadPaused,
                                         bounded_process, check_deadline, upload_lock, validate_local)

PIN = {
    "repo": "facebook/VGGT-Omega",
    "filename": "vggt_omega_1b_416_reproduce.pt",
    "revision": "1041e80fc0e911235d3426b0a3d9a81075111a53",
    "sha256": "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896",
    "bytes": 4576703488,
}
DIRECTORY = Path("weights/vggt_omega")


def verify_local(root=ROOT, deadline=None, pin=PIN):
    """Receipt is the download-complete gate; then independently hash all bytes."""
    root = Path(root)
    receipt_path = root / DIRECTORY / "verified.json"
    receipt = load_json(receipt_path)
    if any(receipt.get(key) != value for key, value in pin.items()) or receipt.get("official_sha256_verified") is not True:
        raise ValueError("Local Omega receipt does not verify the pinned official checkpoint")
    path = root / DIRECTORY / pin["filename"]
    if not path.resolve().is_relative_to((root / "weights").resolve()):
        raise ValueError("Local Omega path escaped the weights tree")
    validate_local(path, pin, deadline)
    return path, sha256(receipt_path)


_REMOTE_BODY = r'''
import hashlib, json, os, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

def emit(value):
    print(json.dumps(value), flush=True)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def safe_weight(name):
    base = (Path(ROOT) / 'weights').resolve()
    path = Path(ROOT) / 'weights/vggt_omega' / name
    if path.is_symlink() or os.path.commonpath([str(base), str(path.resolve())]) != str(base):
        raise ValueError('Omega target escaped weights or replaced a file with a symlink')
    return path

def verify(path):
    if not path.is_file() or path.stat().st_size != PIN['bytes'] or digest(path) != PIN['sha256']:
        raise ValueError('Omega file conflicts with the pinned official bytes')

def publish_receipt():
    receipt = dict(PIN, official_sha256=PIN['sha256'], official_bytes=PIN['bytes'])
    final = safe_weight('verified.json')
    partial = safe_weight('verified.json.upload.part')
    if final.exists():
        existing = json.loads(final.read_text(encoding='utf-8'))
        if any(existing.get(key) != value for key, value in receipt.items()):
            raise ValueError('Conflicting Omega receipt retained')
    else:
        if partial.exists():
            if json.loads(partial.read_text(encoding='utf-8')) != receipt:
                raise ValueError('Conflicting partial Omega receipt retained')
        else:
            with partial.open('x', encoding='utf-8') as stream:
                json.dump(receipt, stream, sort_keys=True)
                stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(str(partial), str(final))
        except FileExistsError:
            existing = json.loads(final.read_text(encoding='utf-8'))
            if any(existing.get(key) != value for key, value in receipt.items()):
                raise ValueError('Conflicting concurrently published Omega receipt retained')
        partial.unlink()
    # This exact status file is the only mutation outside weights. It is written
    # after both full-file verification and the matching receipt publication.
    logs = Path(ROOT) / 'logs'
    access = logs / 'omega_access.json'
    if access.is_symlink() or not access.resolve().is_relative_to(logs.resolve()):
        raise ValueError('Omega access status path escaped logs')
    logs.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='omega_access.', suffix='.partial', dir=logs)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump({'status': 'WEIGHTS_READY', 'source': 'verified_local_upload',
                       'official_sha256_verified': True, 'no_jobs_submitted': True,
                       'updated_at': datetime.now(timezone.utc).isoformat(), **receipt}, stream)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, access)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

def main():
    final = safe_weight(PIN['filename'])
    partial = safe_weight(PIN['filename'] + '.upload.part')
    metadata = safe_weight(PIN['filename'] + '.upload.part.json')
    lockfile = safe_weight(PIN['filename'] + '.upload.lock')
    final.parent.mkdir(parents=True, exist_ok=True)
    with lockfile.open('a+b') as lock:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            verify(final)
            publish_receipt()
            emit({'status': 'complete', 'bytes': PIN['bytes'], 'sha256': PIN['sha256'], 'already_present': True})
            return
        if safe_weight('verified.json').exists():
            raise ValueError('Receipt exists without final Omega checkpoint; retained for inspection')
        if partial.exists() and not metadata.is_file():
            raise ValueError('Unidentified Omega partial retained')
        if metadata.exists() and json.loads(metadata.read_text()) != PIN:
            raise ValueError('Omega partial belongs to different pinned bytes')
        if not metadata.exists():
            with metadata.open('x', encoding='utf-8') as stream:
                json.dump(PIN, stream, sort_keys=True)
                stream.flush(); os.fsync(stream.fileno())
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > PIN['bytes']:
            raise ValueError('Omega partial exceeds the official byte count')
        emit({'status': 'ready', 'offset': offset})
        with partial.open('ab') as stream:
            while offset < PIN['bytes']:
                block = sys.stdin.buffer.read(min(1024**2, PIN['bytes'] - offset))
                if not block:
                    stream.flush(); os.fsync(stream.fileno())
                    emit({'status': 'partial', 'bytes': offset})
                    raise SystemExit(2)
                stream.write(block)
                offset += len(block)
            stream.flush(); os.fsync(stream.fileno())
        if sys.stdin.buffer.read(1):
            raise ValueError('Omega transfer exceeded official byte count')
        verify(partial)
        try:
            os.link(str(partial), str(final))
        except FileExistsError:
            verify(final)
        partial.unlink()
        publish_receipt()
        emit({'status': 'complete', 'bytes': PIN['bytes'], 'sha256': PIN['sha256'], 'already_present': False})

try:
    main()
except Exception as error:
    emit({'status': 'error', 'error_type': type(error).__name__, 'error': str(error)})
    raise SystemExit(1)
'''


def remote_source(root=REMOTE_ROOT, pin=PIN):
    # Parameters exist for CPU fixtures only. CLI pins/host/root are fixed.
    return "ROOT = " + repr(str(root)) + "\nPIN = " + repr(pin) + "\n" + _REMOTE_BODY


def ssh_command():
    command = shlex.join([REMOTE_PYTHON, "-u", "-c", remote_source()])
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", HOST, command]


def transfer(path, deadline, progress, pin=PIN, command=None):
    with bounded_process(command or ssh_command(), deadline) as process:
        first = process.stdout.readline()
        if not first:
            check_deadline(deadline)
            raise RuntimeError("Omega SSH receiver did not start: " + process.stderr.read(4096).decode(errors="replace"))
        hello = json.loads(first)
        if hello.get("status") == "complete":
            result = hello
        elif hello.get("status") == "ready":
            offset = hello["offset"]
            if type(offset) is not int or not 0 <= offset <= pin["bytes"]:
                raise ValueError("Invalid remote Omega resume offset")
            progress(offset, "resuming")
            last_report = offset
            with Path(path).open("rb") as stream:
                stream.seek(offset)
                while offset < pin["bytes"]:
                    check_deadline(deadline)
                    block = stream.read(min(1024**2, pin["bytes"] - offset))
                    if not block:
                        raise ValueError("Local Omega checkpoint truncated during transfer")
                    process.stdin.write(block)
                    offset += len(block)
                    if offset - last_report >= 64 * 1024**2 or offset == pin["bytes"]:
                        progress(offset, "sent_unverified")
                        last_report = offset
            process.stdin.close()
            process.stdin = None
            stdout, stderr = process.communicate(timeout=max(1, deadline - time.monotonic() + 2))
            records = [json.loads(line) for line in stdout.splitlines() if line.strip()]
            result = records[-1] if records else {}
            if process.returncode != 0 or result.get("status") != "complete":
                check_deadline(deadline)
                raise RuntimeError("Omega remote verification failed: " + str(result or stderr.decode(errors="replace")[:4096]))
        else:
            raise RuntimeError("Omega receiver rejected transfer: " + str(hello.get("error", hello)))
        if result.get("sha256") != pin["sha256"] or result.get("bytes") != pin["bytes"]:
            raise ValueError("Omega remote completion identity differs")
        progress(pin["bytes"], "verified_existing" if result.get("already_present") else "verified")
        return result


def run(max_seconds=28800, wait_for_receipt=False, root=ROOT):
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("A positive finite upload deadline is required")
    root, started = Path(root), time.monotonic()
    deadline = started + max_seconds
    evidence = {"status": "verifying_local", "host": HOST, "remote_root": REMOTE_ROOT,
                "pin": PIN, "max_seconds": max_seconds, "no_jobs_submitted": True}
    def save():
        evidence.update(updated_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        atomic_json(root / "logs/omega_upload_progress.json", evidence)
    with upload_lock(root / "logs/omega_upload", deadline, wait=True):
        save()
        try:
            receipt = root / DIRECTORY / "verified.json"
            if wait_for_receipt and not receipt.exists():
                evidence["status"] = "waiting_for_receipt"
                save()
                print("waiting_for_receipt: official Omega local download", flush=True)
                while not receipt.exists():
                    check_deadline(deadline)
                    time.sleep(min(2, max(0, deadline - time.monotonic())))
            path, receipt_sha = verify_local(root, deadline)
            evidence.update(status="local_verified", local_receipt_sha256=receipt_sha)
            save()
            def progress(count, state):
                evidence.update(status="uploading", state=state, sent_or_verified_bytes=count)
                save()
                print(f'{state}: Omega {count:,}/{PIN["bytes"]:,} bytes', flush=True)
            result = transfer(path, deadline, progress)
            evidence.update(status="complete", remote_verified=True, remote_receipt="weights/vggt_omega/verified.json",
                            remote_access_status="WEIGHTS_READY", already_present=result.get("already_present", False))
            save()
            return evidence
        except Exception as error:
            evidence.update(status="paused" if isinstance(error, UploadPaused) else "failed",
                            error_type=type(error).__name__, error=str(error))
            save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=28800)
    parser.add_argument("--wait-for-receipt", action="store_true")
    args = parser.parse_args()
    try:
        result = run(args.max_seconds, args.wait_for_receipt)
        print(json.dumps({"status": result["status"], "remote_verified": True}), flush=True)
        return 0
    except UploadPaused as error:
        print("OMEGA_UPLOAD_PAUSED: " + str(error), flush=True)
        return 2
    except Exception as error:
        print("OMEGA_UPLOAD_FAILED: " + type(error).__name__ + ": " + str(error), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
