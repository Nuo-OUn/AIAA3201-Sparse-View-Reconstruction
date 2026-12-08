"""Bounded local CPU verification after the owned extra-data download stops.

No upload, extraction or HPC job is performed. The verified archive remains a
CPU-only transfer/preparation prerequisite for the additional room/garden scenes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256
from p4.extra_data import _pid_alive
from fetch_later_assets import download_lock


def verify_process(root, archive, deadline, report):
    """Kill only this verifier on timeout, recovering only its own stale marker."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Verification allowance exhausted before starting")
    with (root / "logs/extra_data_verify.stdout.log").open("ab") as output, (root / "logs/extra_data_verify.stderr.log").open("ab") as error:
        process = subprocess.Popen([sys.executable, "-u", "-B", "-m", "p4.extra_data", "verify"],
                                   cwd=root, stdout=output, stderr=error)
        report("verifying", verifier_pid=process.pid)
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
            marker = archive.with_name(archive.name + ".download.lock")
            # This known child is dead; never remove another downloader's marker.
            if marker.is_file():
                owner = load_json(marker)
                if (owner.get("pid") == process.pid and owner.get("archive") == str(archive.resolve())
                        and not _pid_alive(process.pid)):
                    marker.unlink()
            raise TimeoutError("Verification deadline reached; archive bytes retained")
        if code != 0:
            raise RuntimeError(f"Archive verification failed with exit code {code}; bytes retained")


def finish(download_pid, max_seconds=28800, *, root=ROOT, poll_seconds=15):
    root = Path(root)
    if (type(download_pid) is not int or download_pid <= 0
            or not math.isfinite(max_seconds) or max_seconds <= 0
            or not math.isfinite(poll_seconds) or poll_seconds <= 0):
        raise ValueError("Positive PID, time budget and poll interval required")
    deadline = time.monotonic() + max_seconds
    config_path, source_path = root / "configs/extra_data.json", root / "p4/extra_data.py"
    source_hashes = {str(path.relative_to(root)): sha256(path) for path in (config_path, source_path)}
    config = load_json(config_path)["archive"]
    archive = root / config["path"]
    partial = archive.with_name(archive.name + ".part")
    marker = archive.with_name(archive.name + ".download.lock")
    progress_path = root / "logs/extra_data_finish.json"
    state = {"download_pid": download_pid, "max_seconds": max_seconds, "source_hashes": source_hashes,
             "archive": str(archive.resolve()), "no_jobs_submitted": True, "no_upload_performed": True}

    def report(status, **details):
        state.update(status=status, updated_unix=time.time(), **details)
        atomic_json(progress_path, state)
        print(json.dumps(state, separators=(",", ":")), flush=True)

    with download_lock(root / "logs/extra_data_finish"):
        try:
            report("waiting_for_download_exit")
            while _pid_alive(download_pid):
                if marker.exists() and load_json(marker).get("pid") != download_pid:
                    raise RuntimeError("Archive lock belongs to a different downloader; verification deferred")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Download wait allowance exhausted; downloader left untouched")
                time.sleep(min(poll_seconds, remaining))
            if marker.exists():
                raise RuntimeError("Download marker remains after process exit; inspect owner before recovery")
            if any(sha256(root / relative) != digest for relative, digest in source_hashes.items()):
                raise RuntimeError("Verification source/configuration changed during wait; restart against current sources")
            retained = archive if archive.is_file() else partial
            if not retained.is_file() or retained.stat().st_size != config["bytes"]:
                raise ValueError("Download is incomplete; retained prefix requires continuation before verification")
            verify_process(root, archive, deadline, report)
            receipt = load_json(archive.with_name(archive.name + ".receipt.json"))
            if (receipt.get("status") != "complete" or receipt.get("bytes") != config["bytes"]
                    or receipt.get("md5") != config["md5"] or receipt.get("official_md5_verified") is not True
                    or receipt.get("zip_crc_verified") is not True or not re.fullmatch(r"[0-9a-f]{64}", receipt.get("sha256", ""))
                    or not archive.is_file() or archive.stat().st_size != config["bytes"]):
                raise ValueError("Verifier did not publish a complete official-checksum receipt")
            report("verified_waiting_hpc_transfer", bytes=receipt["bytes"], sha256=receipt["sha256"],
                   remaining_step="CPU-only transfer to HPC, then extraction and preparation of room/garden")
            return state
        except Exception as error:
            report("paused" if isinstance(error, TimeoutError) else "needs_attention", reason=str(error), error_type=type(error).__name__)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-pid", required=True, type=int)
    parser.add_argument("--max-seconds", type=float, default=28800)
    args = parser.parse_args()
    try:
        finish(args.download_pid, args.max_seconds)
    except Exception:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
