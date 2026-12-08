"""Retain the frozen camera validation, permitting only untracked build products.

Independently verify parent/submodule commits and all tracked changes before
adjusting the one stock_backend Git command. No numeric or renderer code changes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().with_name("camera_checks.py")


def load_camera():
    spec = importlib.util.spec_from_file_location("frozen_camera_checks", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def git(repo, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(["git", "-C", str(repo), *args], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True)
    return result.stdout


def allowed_build_product(path):
    parts = Path(path).parts
    # Restrict permission to generated compiler outputs/packaging metadata.
    return ((parts[0] == "build" and Path(path).suffix in {".o", ".so", ".ninja"})
            or (parts[0].endswith(".egg-info") and Path(path).name in
                {"PKG-INFO", "SOURCES.txt", "dependency_links.txt", "top_level.txt", "requires.txt", "entry_points.txt", "not-zip-safe"}))


def inspect_repository(repo, expected, relative, records):
    actual = git(repo, "rev-parse", "HEAD").strip()
    tracked = git(repo, "diff", "--name-only", "--ignore-submodules=untracked", "HEAD").strip()
    # Also request explicitly indexed differences for transparent evidence.
    indexed = git(repo, "diff", "--cached", "--name-only", "--ignore-submodules=untracked", "HEAD").strip()
    raw_status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    status_zero = git(repo, "status", "--porcelain=v1", "--untracked-files=all", "-z")
    untracked = [entry[3:] for entry in status_zero.split("\0") if entry.startswith("?? ")]
    disallowed = [path for path in untracked if not allowed_build_product(path)]
    record = {"path": relative, "expected_commit_from_parent_gitlink": expected,
              "actual_head": actual, "tracked_diff": tracked, "indexed_diff": indexed,
              "raw_status": raw_status, "untracked_paths": untracked,
              "disallowed_untracked_paths": disallowed, "initialized": True}
    records.append(record)
    if actual != expected or tracked or indexed or disallowed:
        raise ValueError(f"Repository integrity check rejected {relative}")
    for entry in git(repo, "ls-tree", "-r", "-z", "HEAD").split("\0"):
        if not entry:
            continue
        metadata, name = entry.split("\t", 1)
        mode, kind, commit = metadata.split()
        if mode != "160000":
            continue
        child = repo / name
        child_relative = relative + "/" + name
        if not (child / ".git").exists():
            records.append({"path": child_relative, "initialized": False, "expected_commit_from_parent_gitlink": commit})
            continue
        top = Path(git(child, "rev-parse", "--show-toplevel").strip()).resolve()
        if top != child.resolve():
            raise ValueError(f"Unexpected submodule worktree root: {child_relative}")
        inspect_repository(child, commit, child_relative, records)


def verify_frozen_camera(m, criteria_path):
    criteria = m.read_json(criteria_path)
    cpu = m.read_json(criteria_path.parent / "summary.json")
    if criteria != m.criteria() or not cpu.get("all_passed"):
        raise ValueError("Original predeclared CPU camera validation must pass")
    if cpu.get("criteria_sha256") != m.digest_file(criteria_path) or cpu.get("script_sha256") != m.digest_file(SCRIPT):
        raise ValueError("Frozen camera script or criteria changed")
    return {"wrapper_sha256": m.digest_file(__file__), "original_script_sha256": m.digest_file(SCRIPT),
            "predeclared_criteria_sha256": m.digest_file(criteria_path),
            "cpu_summary_sha256": m.digest_file(criteria_path.parent / "summary.json")}


def preflight(m, vendor, criteria_path, phase):
    receipt = {"schema_version": 1, "phase": phase, "status": "CHECKING",
               "time_utc": datetime.now(timezone.utc).isoformat(), "job_id": os.environ.get("SLURM_JOB_ID"),
               "bindings": verify_frozen_camera(m, criteria_path), "repositories": [],
               "adjustment": "Only stock_backend's git diff --name-only HEAD receives --ignore-submodules=untracked.",
               "policy": "Require pinned parent HEAD, every initialized submodule HEAD equal its parent HEAD gitlink, no tracked/index changes; allow only enumerated untracked compiler/egg-info outputs.",
               "output": str(m.GPU_OUTPUT), "prior_failed_jobs_retained": ["12939120", "12939138"],
               "numerical_criteria_changed": False, "official_renderer_changed": False}
    try:
        receipt["raw_recursive_submodule_status"] = git(vendor, "submodule", "status", "--recursive")
        inspect_repository(vendor, m.COMMIT, "vendor/gaussian-splatting", receipt["repositories"])
        receipt["status"] = "PASS"
    except Exception as error:
        receipt.update(status="FAIL", error_type=type(error).__name__, error=str(error))
    return receipt


@contextmanager
def adjust_one_guard(m, vendor):
    original = subprocess.check_output
    exact = ["git", "-C", str(vendor.resolve()), "diff", "--name-only", "HEAD"]
    state = {"intercepted_calls": 0}

    def checked(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and list(command) == exact
                and sys._getframe(1).f_code is m.stock_backend.__code__):
            state["intercepted_calls"] += 1
            command = exact[:-1] + ["--ignore-submodules=untracked", "HEAD"]
        return original(command, *args, **kwargs)

    subprocess.check_output = checked
    try:
        yield state
    finally:
        subprocess.check_output = original


def main():
    m = load_camera()
    m.GPU_OUTPUT = m.VALIDATION / "stage1_camera_gpu_tracked_guard"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="CPU Git/source checks only; no torch import or GPU work")
    args = parser.parse_args()
    vendor = (m.ROOT / "vendor/gaussian-splatting").resolve()
    criteria_path = m.CPU_OUTPUT / "criteria.json"
    jobs = m.VALIDATION / "jobs"
    phase = "cpu_preflight" if args.preflight else "gpu_preflight"
    target = jobs / ("camera_tracked_guard_preflight.json" if args.preflight else "camera_tracked_guard_gpu_receipt.json")
    if target.exists():
        raise FileExistsError("Preserve existing receipt; this wrapper never overwrites evidence")
    receipt = preflight(m, vendor, criteria_path, phase)
    if not args.preflight:
        earlier = m.read_json(jobs / "camera_tracked_guard_preflight.json")
        if earlier["status"] != "PASS" or earlier["bindings"] != receipt["bindings"]:
            raise ValueError("A passing CPU preflight for these exact sources and criteria is required")
        receipt["cpu_preflight_sha256"] = m.digest_file(jobs / "camera_tracked_guard_preflight.json")
    publish(target, receipt)
    if receipt["status"] != "PASS":
        raise RuntimeError(receipt.get("error", "Integrity preflight failed"))
    if args.preflight:
        print(json.dumps({"status": "PREFLIGHT_PASS", "receipt": str(target), "bindings": receipt["bindings"],
                          "initialized_repositories": sum(r["initialized"] for r in receipt["repositories"])}, indent=2))
        return 0
    gpu_args = SimpleNamespace(criteria=criteria_path, output=m.GPU_OUTPUT, vendor=vendor, runs_root=m.ROOT / "runs/part1")
    with adjust_one_guard(m, vendor) as state:
        try:
            result = m.gpu_checks(gpu_args)
        finally:
            if m.GPU_OUTPUT.is_dir():
                publish(m.GPU_OUTPUT / "tracked_guard_receipt.json", {**receipt, **state, "external_receipt_sha256": m.digest_file(target)})
    if state["intercepted_calls"] != 1:
        raise RuntimeError("Expected exactly one original stock_backend Git guard interception")
    print(json.dumps({"status": result["status"], "all_passed": result["all_passed"], "cases": len(result["cases"]),
                      "output": str(m.GPU_OUTPUT), "receipt": str(target)}, indent=2))
    return 0 if result["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
