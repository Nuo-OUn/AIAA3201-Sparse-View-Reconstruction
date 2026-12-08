"""Frozen room 30k project-adapter run plus independent native evaluation.

prepare uses an allocated CPU and creates a reviewable execution plan. train
requires --approved-over30min and starts the immutable short wrapper's fresh
full-project path. evaluate launches the pinned official render.py/metrics.py
against a separate evaluation directory. No old result is overwritten, no
download is permitted, and this is never promoted to a project-protocol table.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import official_gs_room as official

ROOT = Path(__file__).resolve().parents[2]
PAIR = ROOT / "runs/baseline_foundation_20261007/followthrough_20261009/gs_room"
REVIEW = PAIR.parent / "review"
PLAN = PAIR / "full_execution_plan.json"
TRAIN = PAIR / "full_project"
EVAL = PAIR / "full_evaluation_v1"
STATE = PAIR / "full_execution_v1"
SHORT_WRAPPER = ROOT / "scripts/baseline_foundation_20261007/gs_room_followthrough_20261009.py"
RNG_REVIEW = REVIEW / "gs_room_initial_rng_review_20261009.json"
ROTATION_REVIEW = REVIEW / "gs_room_rotation_review_20261009.json"
ROTATION_SCRIPT = ROOT / "scripts/baseline_foundation_20261007/gs_room_rotation_review_20261009.py"
TOTAL = 30000
ROLES = ("native_a", "native_b", "project")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def cpu_guard():
    if not os.environ.get("SLURM_JOB_ID") or os.environ.get("SLURM_JOB_GPUS"):
        raise RuntimeError("An allocated CPU-only Slurm job is required")


def gpu_guard():
    import torch
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("An allocated A40 is required")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "job_id": os.environ["SLURM_JOB_ID"]}


def validate_gates(short, rng):
    if short.get("status") != "PASS_PREDECLARED_SHORT_GATES" or not short.get("checks") or not all(v is True for v in short["checks"].values()):
        raise ValueError("All frozen room short gates must pass")
    expected_pairs = {"native_a__native_b", "native_a__project", "native_b__project"}
    if rng.get("status") != "PASS_FOUR_INITIAL_RNG_STREAMS" or set(rng.get("rng_pairs", {})) != expected_pairs:
        raise ValueError("Independent initial RNG review must be complete and passing")
    for pair in rng["rng_pairs"].values():
        if pair.get("status") != "PASS" or set(pair.get("streams", {})) != {"python", "numpy", "torch", "cuda"}:
            raise ValueError("Missing independent RNG stream comparison")
        if not all(v.get("exact_equal") is True for v in pair["streams"].values()):
            raise ValueError("Initial RNG mismatch must be localized before full training")
    parameters = rng.get("first_update_parameters", [])
    expected_parameters = {"_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"}
    if len(parameters) != 6 or {r.get("parameter") for r in parameters} != expected_parameters:
        raise ValueError("Independent first-update review is incomplete")
    accepted = {"EXACT_UPDATE_MATCH_TO_BOTH_NATIVE_RUNS", "POST_PARAMETERS_WITHIN_FROZEN_TOLERANCE_UPDATES_NONEXACT",
                "NATIVE_REPEAT_AND_PROJECT_STRICT_POST_MISMATCH_CAUSE_UNVERIFIED"}
    if any(r.get("classification") not in accepted for r in parameters):
        raise ValueError("Nonfinite/initialization/project-only first-update discrepancy needs review")
    return {r["parameter"]: r["classification"] for r in parameters}


def artifact_record(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha(path), "bytes": path.stat().st_size}


def quota_snapshot():
    command = ["/usr/lpp/mmfs/bin/mmlsquota", "-u", getpass.getuser(), "hpc2ssd"]
    result = subprocess.run(command, text=True, capture_output=True, check=True, timeout=30)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith("hpc2ssd ")]
    if len(rows) != 1 or len(rows[0]) < 7 or not rows[0][3].isdigit() or not rows[0][6].isdigit():
        raise ValueError("Unable to read SSD quota; do not guess available storage")
    used_kb, in_doubt_kb = int(rows[0][3]), int(rows[0][6])
    used = (used_kb + in_doubt_kb) * 1024
    return {"command": command, "used_KiB": used_kb, "in_doubt_KiB": in_doubt_kb,
            "used_plus_in_doubt_bytes": used, "existing_submit_guard_bytes": 185_000_000_000,
            "headroom_to_submit_guard_bytes": 185_000_000_000 - used}


def storage_estimate():
    point = official.OUT / "full/model/point_cloud/iteration_30000/point_cloud.ply"
    with point.open("rb") as stream:
        lines = []
        for _ in range(1000):
            line = stream.readline()
            if not line: raise ValueError("Incomplete old native PLY header")
            lines.append(line.decode("ascii").strip())
            if line.strip() == b"end_header": break
        else: raise ValueError("Unexpectedly long PLY header")
        header_bytes = stream.tell()
    count_rows = [line.split() for line in lines if line.startswith("element vertex ")]
    properties = [line.split() for line in lines if line.startswith("property ")]
    if len(count_rows) != 1 or not all(len(row) == 3 and row[1] == "float" for row in properties):
        raise ValueError("Old trained PLY storage schema requires review")
    count = int(count_rows[0][2])
    if count < 1 or "format binary_little_endian 1.0" not in lines or len(properties) != 62:
        raise ValueError("Expected pinned SH3 native62float trained PLY schema")
    if point.stat().st_size != header_bytes + count * 248:
        raise ValueError("Old trained PLY file length differs from its header")
    assumed = math.ceil(count * 1.5)
    checkpoint = assumed * 720 + (64 << 20)
    observers = 112627 * 1452 + 2 * 3 * 1557 * 1038 * 4 + (32 << 20)
    evaluation = 2 * 39 * 1557 * 1038 * 3 + (32 << 20)
    train_peak = assumed * 248 + checkpoint + observers + (128 << 20)
    return {
        "old_native_final_PLY": {"path": str(point), "bytes": point.stat().st_size,
                                  "points": count, "float_properties": 62, "header_bytes": header_bytes},
        "assumed_peak_points": assumed, "point_count_multiplier_over_old_native": 1.5,
        "complete_checkpoint_assumed_bytes": checkpoint,
        "complete_checkpoint_formula": "59Gaussian float32 values +2Adam moment arrays of59values +3density arrays =720bytes/point, plus64MiB serialization/metadata allowance",
        "new_training_peak_disk_bytes": train_peak, "new_evaluation_upper_planning_bytes": evaluation,
        "combined_additional_planning_bytes": train_peak + evaluation,
        "transient_policy": "Only final30000PLY and final30000recovery checkpoint are requested. Atomic replacement has no previous final file on this fresh run; margins cover serialization/trace/observers. No old output is deleted.",
        "uncertainty": "1.5xold point count is a conservative planning assumption, not a proven maximum for the new stochastic trajectory. More storage is required if new point growth exceeds it.",
        "CPU_quota_snapshot": quota_snapshot(),
    }


def checked_inputs():
    c = read(PAIR / "criteria.json")
    if sha(SHORT_WRAPPER) != c["sources"]["wrapper"]:
        raise ValueError("Immutable short/full worker source changed")
    native_source = {k: v for k, v in c["sources"].items() if k not in {"project", "wrapper"}}
    if official.source_identity() != native_source:
        raise ValueError("Official source or submodules changed")
    for path, expected in c["sources"]["project"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("Project training source changed: " + path)
    for path, expected in c["dataset_files"].items():
        if sha(PAIR / "dataset" / path) != expected:
            raise ValueError("Room bridge changed: " + path)
    manifest = official.verify_bound()
    official.verify_cache()
    if sha(official.OUT / "input_manifest.json") != c["source_manifest_sha256"] or sha(PAIR / "expected_camera_sequence.json") != c["camera_sequence_sha256"]:
        raise ValueError("Official input manifest or predeclared camera sequence changed")
    if len(manifest["train_names"]) != 272 or len(manifest["test_names"]) != 39 or len(set(manifest["train_names"] + manifest["test_names"])) != 311:
        raise ValueError("Expected disjoint 272/39 official room filename split")
    updates = validate_gates(read(PAIR / "short_comparison.json"), read(RNG_REVIEW))
    return c, manifest, updates


def prepare():
    cpu_guard()
    if PLAN.exists() or STATE.exists() or TRAIN.exists() or EVAL.exists():
        raise FileExistsError("Preserve existing full-run plan or execution")
    criteria, manifest, updates = checked_inputs()
    rotation = read(ROTATION_REVIEW)
    if rotation.get("status") != "DIAGNOSTIC_COMPLETED_FROZEN_ROTATION_GATE_RETAINED" or sha(ROTATION_SCRIPT) != rotation["implementation"]["sha256"]:
        raise ValueError("Independent rotation explanation must retain its gate and match its actual implementation")
    frozen = [Path(__file__).resolve(), SHORT_WRAPPER, PAIR / "criteria.json", PAIR / "bridge_audit.json",
              PAIR / "short_comparison.json", PAIR / "expected_camera_sequence.json", RNG_REVIEW, ROTATION_REVIEW, ROTATION_SCRIPT,
              official.OUT / "input_manifest.json", official.OUT / "cache_receipt.json",
              official.OUT / "full/completed.json", official.OUT / "full/model/cfg_args",
              official.OUT / "metrics/completed.json"]
    frozen += [ROOT / p for p in criteria["sources"]["project"]]
    frozen += [PAIR / "dataset" / p for p in criteria["dataset_files"]]
    frozen += [PAIR / role / name for role in ROLES for name in ("execution.json", "observer/trace.json", "camera_contract.json")]
    # Bind independent-review inputs; copying only a PASS JSON is insufficient.
    review = read(RNG_REVIEW)
    for row in review["snapshots"]:
        path = Path(row["path"])
        if not path.resolve().is_relative_to(PAIR.resolve()) or sha(path) != row["sha256"]:
            raise ValueError("Independent RNG review snapshot no longer matches")
    native_options = read(PAIR / "native_a/observer/trace.json")["native_options"]
    if native_options["iterations"] != TOTAL or native_options["train_test_exp"] or native_options["depths"] or native_options["antialiasing"]:
        raise ValueError("Unsupported official full-run option set")
    plan = {
        "schema_version": 1, "status": "READY_AWAITING_USER_APPROVAL_OVER30MIN",
        "created_utc": datetime.now(timezone.utc).isoformat(), "prepared_job_id": os.environ["SLURM_JOB_ID"],
        "protocol": "Official reproduction adapter validation; full-source released SfM initialization; independent from strict Project protocol and its three-scene result tables.",
        "train": {"argv": [sys.executable, "-u", "-B", str(SHORT_WRAPPER), "full", "--approved-over30min"],
                  "output": str(TRAIN), "iterations": TOTAL, "seed": 0, "train_RGB_count": 272,
                  "expected_computation_minutes": [35, 50], "hard_allocation_minutes": 65,
                  "graceful_stop_seconds_before_hard_deadline": 120, "wrapper_hard_deadline_margin_seconds": 15,
                  "GPU": "A40 x1", "CPU": 4, "RAM_GiB": 32,
                  "rate_CNY_per_hour": 0.58, "maximum_training_reservation_CNY_rounded_up": 0.63,
                  "approval_required": "Explicit user approval for this new individual experiment exceeding30minutes; CLI flag alone is an operator attestation, not automatic permission.",
                  "continuation": "One continuous run. Before the hard deadline SIGTERM requests p4 safe-boundary checkpoint/RNG/optimizer preservation; force-kill only if it fails to exit during the120second grace. No automatic retry or continuation.",
                  "resume_or_formal_replacement": False},
        "evaluate": {"output": str(EVAL), "entrypoints": [str(official.VENDOR / "render.py"), str(official.VENDOR / "metrics.py")],
                     "test_RGB_count": 39, "expected_minutes": [2, 5], "hard_allocation_minutes": 8,
                     "partition_preference": "free A40 debug", "metrics": ["PSNR", "SSIM", "LPIPS-VGG-native-raw01"],
                     "p4_evaluator_used": False, "no_training_images_rendered": True,
                     "GT_binding": "Every numbered native GT PNG must exactly equal decoded images_2 RGB at the predeclared sorted test filename."},
        "queue_and_completion": "Queue time is unknown. Training35–50min after allocation, then separate evaluation2–5min after its allocation. Slurm walltime is a hard limit, never an ETA.",
        "storage": storage_estimate(),
        "daily_budget": {"ceiling_CNY": 15, "calendar": "Asia/Shanghai", "include_inflight_reservations": True,
                         "submission_operator_must_check_live_spend_and_reservations": True},
        "gates": {"short_status": "PASS_PREDECLARED_SHORT_GATES", "initial_RNG": "PASS_FOUR_INITIAL_RNG_STREAMS",
                  "first_update_classification": updates,
                  "strict_first_post_update_equivalence": "FAIL" if "NATIVE_REPEAT_AND_PROJECT_STRICT_POST_MISMATCH_CAUSE_UNVERIFIED" in updates.values() else "PASS_WITHIN_FROZEN_TOLERANCE",
                  "rotation_evidence": {"path": str(ROTATION_REVIEW), "sha256": sha(ROTATION_REVIEW),
                                        "scope": "Independent isotropic-covariance and first-Adam arithmetic explains sensitivity to tiny rotation gradients; raw strict rotation mismatch remains. Tiny-gradient origin and long-run impact remain UNVERIFIED."},
                  "interpretation": "A native-repeat-and-project first-update mismatch is retained as unresolved numerical behavior, not declared equivalent by a widened tolerance. A full execution probes complete schedule and quality under this disclosed limitation; it does not erase that mismatch."},
        "full_acceptance": {"actual_iterations": TOTAL, "all_loss_and_LR_finite": True,
                            "exact_camera_sequence": str(PAIR / "expected_camera_sequence.json"),
                            "LR_absolute_tolerance": 1e-14,
                            "densification_steps": list(range(600, 15000, 100)), "opacity_reset_steps": [3000, 6000, 9000, 12000],
                            "active_SH_degree_final": 3, "PLY_properties_finite": True,
                            "native_PNG_names": [f"{i:05d}.png" for i in range(39)],
                            "metric_mean_absolute_tolerance": 1e-5,
                            "metric_mean_tolerance_basis": "Float32 reduction of39saved finite per-view scalars versus independent Python arithmetic mean; not a score-equivalence threshold.",
                            "endpoint_score_equivalence_tolerance": None},
        "native_options": native_options, "official_source_identity": criteria["sources"],
        "train_names": manifest["train_names"], "test_names": manifest["test_names"],
        "frozen_artifacts": [artifact_record(path) for path in frozen],
        "old_native_context": {"completed": str(official.OUT / "full/completed.json"),
                               "metrics": str(official.OUT / "metrics/completed.json"),
                               "scope": "Same-version room descriptive reference only; no matched full native repeat or predeclared numerical-equivalence margin."},
        "no_downloads": True, "old_results_modified": False,
    }
    save(PLAN, plan)
    print(json.dumps({"status": plan["status"], "plan": str(PLAN), "sha256": sha(PLAN)}, ensure_ascii=False))
    return plan


def verify_plan():
    plan = read(PLAN)
    if plan.get("status") != "READY_AWAITING_USER_APPROVAL_OVER30MIN":
        raise ValueError("Missing prepared full-execution plan")
    for row in plan["frozen_artifacts"]:
        path = Path(row["path"])
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Frozen full-run input changed: " + str(path))
    checked_inputs()
    return plan


def check_trace(trace, expected, options, extent, acceptance):
    rows = trace.get("rows", [])
    if len(rows) != TOTAL or [r["iteration"] for r in rows] != list(range(1, TOTAL + 1)):
        raise ValueError("Full training did not record exactly30000iterations")
    if len(expected) != TOTAL or [r["camera"] for r in rows] != expected:
        raise ValueError("Full training camera sequence differs from frozen official sampling")
    for row in rows:
        if not all(math.isfinite(row[k]) for k in ("loss", "l1")) or not isinstance(row["points"], int) or row["points"] < 1:
            raise ValueError("Invalid full trace loss or Gaussian count")
        t = min(1.0, max(0.0, row["iteration"] / options["position_lr_max_steps"]))
        position_lr = math.exp(math.log(options["position_lr_init"] * extent) * (1 - t) + math.log(options["position_lr_final"] * extent) * t)
        expected_lr = {"xyz": position_lr, "f_dc": options["feature_lr"], "f_rest": options["feature_lr"] / 20,
                       "opacity": options["opacity_lr"], "scaling": options["scaling_lr"], "rotation": options["rotation_lr"]}
        if set(row["lr"]) != set(expected_lr) or any(not math.isfinite(row["lr"][k]) or abs(row["lr"][k] - v) > acceptance["LR_absolute_tolerance"] for k, v in expected_lr.items()):
            raise ValueError("Full learning-rate trace differs at iteration" + str(row["iteration"]))
    events = trace.get("events", [])
    if [e["iteration"] for e in events if e["method"] == "densify_and_prune"] != acceptance["densification_steps"]:
        raise ValueError("Full densification trigger schedule differs")
    if [e["iteration"] for e in events if e["method"] == "reset_opacity"] != acceptance["opacity_reset_steps"]:
        raise ValueError("Full opacity reset schedule differs")
    return {"iterations": len(rows), "all_finite": True, "exact_camera_sequence": True, "LR_schedule": "PASS",
            "loss_first": rows[0]["loss"], "loss_last": rows[-1]["loss"],
            "loss_min": min(r["loss"] for r in rows), "loss_max": max(r["loss"] for r in rows),
            "density_trigger_count": len(acceptance["densification_steps"]), "opacity_resets": acceptance["opacity_reset_steps"]}


def verify_training(plan):
    import numpy as np
    from plyfile import PlyData
    status_path = TRAIN / "training/training_status.json"
    status = read(status_path)
    if status.get("status") != "complete" or status.get("iteration") != TOTAL or status.get("target_iterations") != TOTAL:
        raise ValueError("Project training did not finish its actual30000step budget")
    execution = read(TRAIN / "execution.json")
    if execution.get("failure") is not None or execution.get("status") != "FULL_EXECUTION_RETURNED" or execution.get("iterations_observed") != TOTAL:
        raise ValueError("Immutable full worker did not complete cleanly")
    trace_path = TRAIN / "observer/trace.json"
    camera = read(TRAIN / "camera_contract.json")
    observed = check_trace(read(trace_path), read(PAIR / "expected_camera_sequence.json"), plan["native_options"], camera["extent"], plan["full_acceptance"])
    initial_camera = read(PAIR / "project/camera_contract.json")
    if camera != initial_camera:
        raise ValueError("Full run initial camera/extent/RNG contract differs from accepted short run")
    point = TRAIN / "training/point_cloud/iteration_30000/point_cloud.ply"
    metadata = read(point.parent / "metadata.json")
    if metadata.get("iteration") != TOTAL or metadata.get("active_sh_degree") != 3 or metadata.get("ply_sha256") != sha(point):
        raise ValueError("Final saved Gaussian metadata/hash does not match")
    vertices = PlyData.read(str(point), mmap=True)["vertex"].data
    if len(vertices) < 1 or len(vertices) != metadata["gaussians"]:
        raise ValueError("Final PLY point count mismatch")
    finite = {name: bool(np.isfinite(vertices[name]).all()) for name in vertices.dtype.names}
    if not all(finite.values()):
        raise ValueError("Final PLY contains nonfinite properties")
    checkpoint = TRAIN / "training/checkpoints/latest.pth"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError("Project complete-recovery checkpoint missing")
    return {"status": "PASS_COMPLETE_PROJECT_30K_EXECUTION", "trace": observed, "final_gaussians": len(vertices),
            "final_PLY_finite_properties": finite, "artifacts": [artifact_record(path) for path in
                (status_path, trace_path, point, point.parent / "metadata.json", checkpoint, TRAIN / "execution.json", TRAIN / "camera_contract.json")],
            "context": "Training execution/input contract passed; endpoint quality and equivalence require separate native evaluation."}


def wait_with_recovery(child, soft_timeout, hard_deadline, record):
    """SIGTERM first, allowing the existing p4 signal handler to save state."""
    control = {"graceful_SIGTERM_requested": False, "forced_kill": False}
    try:
        code = child.wait(timeout=max(0., soft_timeout))
    except subprocess.TimeoutExpired:
        control["graceful_SIGTERM_requested"] = True
        record("stop_requested", {**control, "created_utc": datetime.now(timezone.utc).isoformat(),
               "reason": "Approaching the frozen hard allocation boundary; request safe checkpoint, optimizer and RNG save"})
        try:
            child.terminate()  # Linux Popen: SIGTERM, handled by unmodified p4.train.
        except ProcessLookupError:
            pass
        try:
            code = child.wait(timeout=max(0., hard_deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            control["forced_kill"] = True
            record("force_kill", {**control, "created_utc": datetime.now(timezone.utc).isoformat(),
                   "recovery": "Complete latest recovery state is not assumed after hard kill; preserve all partial files."})
            child.kill()
            code = child.wait(timeout=10)
    control["exit_code"] = code
    record("process_exit", control)
    return control


def train(approved=False):
    if not approved:
        raise PermissionError("This35–50minute individual run requires explicit user approval; pass --approved-over30min only after it is granted")
    started = time.monotonic()
    runtime = gpu_guard()
    plan = verify_plan()
    quota = quota_snapshot()
    if quota["headroom_to_submit_guard_bytes"] < plan["storage"]["combined_additional_planning_bytes"]:
        raise RuntimeError("Insufficient SSD headroom for complete training+evaluation; archive verified disposable transfers first, retain originals/results")
    if TRAIN.exists() or STATE.exists():
        raise FileExistsError("Fresh full project output required; no overwrite/retry/continuation")
    STATE.mkdir()
    save(STATE / "started.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime,
         "plan_sha256": sha(PLAN), "operator_attested_user_approval_over30min": True, "argv": plan["train"]["argv"], "quota": quota})
    budget = plan["train"]["hard_allocation_minutes"] * 60
    hard_deadline = started + budget - plan["train"]["wrapper_hard_deadline_margin_seconds"]
    soft_timeout = hard_deadline - time.monotonic() - plan["train"]["graceful_stop_seconds_before_hard_deadline"]
    if soft_timeout < 30:
        raise RuntimeError("No safe full-run time remains after preflight")
    process_control = None
    try:
        with (STATE / "train.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-u", "-B", str(SHORT_WRAPPER), "full", "--approved-over30min"],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            process_control = wait_with_recovery(child, soft_timeout, hard_deadline,
                                                 lambda name, value: save(STATE / (name + ".json"), value))
        if process_control["forced_kill"] or process_control["exit_code"] != 0:
            raise RuntimeError("Full child did not exit successfully; partial state retained")
        result = verify_training(plan)
        result.update({"wall_seconds_including_preflight": time.monotonic() - started, "plan_sha256": sha(PLAN),
                       "runtime": runtime, "log_sha256": sha(STATE / "train.log"), "process_control": process_control})
        save(STATE / "completed.json", result)
        print(json.dumps({"status": result["status"], "wall_seconds": result["wall_seconds_including_preflight"],
                          "final_gaussians": result["final_gaussians"]}))
    except Exception as error:
        status_path = TRAIN / "training/training_status.json"
        checkpoint = TRAIN / "training/checkpoints/latest.pth"
        save(STATE / "failure.json", {"type": type(error).__name__, "message": str(error), "wall_seconds": time.monotonic() - started,
                                      "partial_results_preserved": True, "automatic_retry": False, "process_control": process_control,
                                      "project_training_status": read(status_path) if status_path.is_file() else None,
                                      "checkpoint_exists": checkpoint.is_file(),
                                      "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
                                      "recovery_state": "Preserve checkpoint if present; any future resume requires separate audit and authorization. A hard kill does not establish complete recovery."})
        raise


def native_child(stage, model):
    """Unmodified official CLI in a fresh process; never imports p4."""
    import urllib.request
    import torch
    def refused(*args, **kwargs):
        raise RuntimeError("No network or download is allowed in the prepared GPU evaluation")
    urllib.request.urlopen = refused
    urllib.request.urlretrieve = refused
    torch.hub.download_url_to_file = refused
    os.environ["TORCH_HOME"] = str(official.CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(official.VENDOR))
    os.chdir(official.VENDOR)
    sys.argv = ([str(official.VENDOR / "render.py"), "-m", str(model), "--iteration", str(TOTAL), "--skip_train", "--quiet"]
                if stage == "render" else [str(official.VENDOR / "metrics.py"), "-m", str(model)])
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()
    if any(name == "p4" or name.startswith("p4.") for name in sys.modules):
        raise RuntimeError("Official evaluation imported project code")


def validate_metrics(aggregate, per_view, png_names, tolerance):
    if set(aggregate) != {"ours_30000"} or set(per_view) != {"ours_30000"}:
        raise ValueError("Official method set differs")
    rows = {}
    for metric in ("PSNR", "SSIM", "LPIPS"):
        values = per_view["ours_30000"][metric]
        value = aggregate["ours_30000"][metric]
        if set(values) != set(png_names) or not math.isfinite(value) or not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Missing/nonfinite official per-view or aggregate metric: " + metric)
        mean = math.fsum(values[name] for name in png_names) / len(png_names)
        if abs(value - mean) > tolerance:
            raise ValueError("Official per-view arithmetic mean mismatch: " + metric)
        rows[metric] = {"official": value, "independent_per_view_mean": mean, "difference": value - mean}
    return rows


def verify_images(model, plan):
    import numpy as np
    from PIL import Image
    folder = model / "test/ours_30000"
    expected = plan["full_acceptance"]["native_PNG_names"]
    for child in ("gt", "renders"):
        if sorted(p.name for p in (folder / child).iterdir()) != expected:
            raise ValueError("Expected exactly39numbered official PNGs in " + child)
    rows = []
    for png, name in zip(expected, plan["test_names"]):
        source = official.DATA / "images_2" / name
        with Image.open(source) as image:
            reference = np.array(image.convert("RGB"))
        with Image.open(folder / "gt" / png) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError("Official GT must be RGB PNG")
            gt = np.array(image)
        with Image.open(folder / "renders" / png) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise ValueError("Official prediction must be RGB PNG")
            prediction = np.array(image)
        if reference.shape != (1038, 1557, 3) or gt.shape != reference.shape or prediction.shape != reference.shape:
            raise ValueError("Native output image dimensions differ from frozen images_2")
        if not np.array_equal(gt, reference):
            raise ValueError("Native GT pairing/pixels differ for " + name)
        rows.append({"native_png": png, "source_image": name, "shape": list(reference.shape), "GT_pixels_exact": True,
                     "source_sha256": sha(source), "GT_png_sha256": sha(folder / "gt" / png),
                     "prediction_png_sha256": sha(folder / "renders" / png),
                     "GT_RGB_sha256": hashlib.sha256(gt.tobytes()).hexdigest(),
                     "prediction_RGB_sha256": hashlib.sha256(prediction.tobytes()).hexdigest()})
    return rows


def evaluate():
    start = time.monotonic()
    runtime = gpu_guard()
    plan = verify_plan()
    quota = quota_snapshot()
    if quota["headroom_to_submit_guard_bytes"] < plan["storage"]["new_evaluation_upper_planning_bytes"]:
        raise RuntimeError("Insufficient SSD headroom for39nativePNGpairs")
    train_receipt = read(STATE / "completed.json")
    if train_receipt.get("status") != "PASS_COMPLETE_PROJECT_30K_EXECUTION" or train_receipt.get("plan_sha256") != sha(PLAN):
        raise ValueError("Verified complete30kproject training required")
    point = TRAIN / "training/point_cloud/iteration_30000/point_cloud.ply"
    record = next(row for row in train_receipt["artifacts"] if Path(row["path"]) == point)
    if sha(point) != record["sha256"]:
        raise ValueError("Final PLY changed since complete training audit")
    EVAL.mkdir(exist_ok=False)
    model = EVAL / "model"
    destination = model / "point_cloud/iteration_30000"
    destination.mkdir(parents=True)
    (destination / "point_cloud.ply").symlink_to(point)
    # Build only the native ModelParams namespace; no project evaluation/config parser.
    cfg = argparse.Namespace(sh_degree=3, source_path=str(official.DATA), model_path=str(model), images="images_2", depths="",
                             resolution=-1, white_background=False, train_test_exp=False, data_device="cuda", eval=True)
    (model / "cfg_args").write_text(str(cfg) + "\n", encoding="utf-8")
    save(EVAL / "started.json", {"created_utc": datetime.now(timezone.utc).isoformat(), "runtime": runtime,
         "plan_sha256": sha(PLAN), "training_receipt_sha256": sha(STATE / "completed.json"),
         "cfg_args_sha256": sha(model / "cfg_args"), "final_PLY_sha256": record["sha256"],
         "model_link": str(destination / "point_cloud.ply"), "no_p4_evaluator": True})
    try:
        stage_records = []
        for stage in ("render", "metrics"):
            remaining = plan["evaluate"]["hard_allocation_minutes"] * 60 - (time.monotonic() - start) - 15
            if remaining < 5:
                raise TimeoutError("Evaluation allocation is nearly exhausted; no automatic retry")
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "_native_child", "--native-stage", stage, "--model", str(model)]
            begin = time.monotonic()
            with (EVAL / (stage + ".log")).open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=official.VENDOR, check=True, timeout=remaining)
            stage_records.append({"stage": stage, "argv": command, "wall_seconds": time.monotonic() - begin,
                                  "log_sha256": sha(EVAL / (stage + ".log"))})
        frames = verify_images(model, plan)
        aggregate, per_view = read(model / "results.json"), read(model / "per_view.json")
        metrics = validate_metrics(aggregate, per_view, plan["full_acceptance"]["native_PNG_names"], plan["full_acceptance"]["metric_mean_absolute_tolerance"])
        old = read(official.OUT / "metrics/completed.json")["metrics"]["ours_30000"]
        save(EVAL / "frames.json", frames)
        result = {"status": "PASS_NATIVE_EVALUATION_39PAIRS", "wall_seconds": time.monotonic() - start,
                  "runtime": runtime, "plan_sha256": sha(PLAN), "stage_records": stage_records, "frame_count": len(frames),
                  "metrics": aggregate, "aggregation_check": metrics,
                  "metric_convention": {"LPIPS": "VGG, official rawRGB[0,1] call; no normalize=True adapter", "PSNR_SSIM": "Pinned official metrics.py on saved RGB PNG pairs"},
                  "descriptive_old_native_difference": {m: aggregate["ours_30000"][m] - old[m] for m in ("PSNR", "SSIM", "LPIPS")},
                  "quality_equivalence": "UNVERIFIED: no new numeric pass margin or matched full native repeat",
                  "artifacts": [artifact_record(p) for p in (model / "results.json", model / "per_view.json", model / "cfg_args", EVAL / "frames.json")],
                  "old_results_modified": False, "project_protocol_table_promoted": False}
        save(EVAL / "completed.json", result)
        print(json.dumps({"status": result["status"], "metrics": aggregate, "wall_seconds": result["wall_seconds"]}))
    except Exception as error:
        save(EVAL / "failure.json", {"type": type(error).__name__, "message": str(error), "wall_seconds": time.monotonic() - start,
                                    "partial_results_preserved": True, "automatic_retry": False})
        raise


def self_test():
    """No torch/GPU/data required: negative gate and arithmetic-contract tests."""
    import copy
    streams = {name: {"exact_equal": True} for name in ("python", "numpy", "torch", "cuda")}
    rng = {"status": "PASS_FOUR_INITIAL_RNG_STREAMS", "rng_pairs": {name: {"status": "PASS", "streams": copy.deepcopy(streams)}
           for name in ("native_a__native_b", "native_a__project", "native_b__project")},
           "first_update_parameters": [{"parameter": name, "classification": "EXACT_UPDATE_MATCH_TO_BOTH_NATIVE_RUNS"}
             for name in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")]}
    short = {"status": "PASS_PREDECLARED_SHORT_GATES", "checks": {"example": True}}
    checks = {"valid_gates": len(validate_gates(short, rng)) == 6}
    def rejected(call):
        try: call()
        except ValueError: return True
        return False
    bad = copy.deepcopy(short); bad["checks"]["example"] = False
    checks["reject_short_FAIL"] = rejected(lambda: validate_gates(bad, rng))
    bad_rng = copy.deepcopy(rng); bad_rng["rng_pairs"]["native_a__project"]["streams"]["cuda"]["exact_equal"] = False
    checks["reject_CUDA_RNG_mismatch"] = rejected(lambda: validate_gates(short, bad_rng))
    for classification in ("NONFINITE_STATE_FAIL", "INITIALIZATION_DIFFERENCE_CONFOUNDS_UPDATE", "PROJECT_ONLY_STRICT_POST_MISMATCH_REQUIRES_LOCALIZATION"):
        case = copy.deepcopy(rng); case["first_update_parameters"][0]["classification"] = classification
        checks["reject_" + classification] = rejected(lambda: validate_gates(short, case))
    names = ["00000.png", "00001.png"]
    agg = {"ours_30000": {k: 2.0 for k in ("PSNR", "SSIM", "LPIPS")}}
    pv = {"ours_30000": {k: {names[0]: 1.0, names[1]: 3.0} for k in ("PSNR", "SSIM", "LPIPS")}}
    checks["aggregate_arithmetic"] = len(validate_metrics(agg, pv, names, 1e-5)) == 3
    wrong = copy.deepcopy(pv); del wrong["ours_30000"]["PSNR"][names[0]]
    checks["reject_missing_frame"] = rejected(lambda: validate_metrics(agg, wrong, names, 1e-5))
    wrong = copy.deepcopy(pv); wrong["ours_30000"]["PSNR"][names[0]] = float("nan")
    checks["reject_nonfinite_metric"] = rejected(lambda: validate_metrics(agg, wrong, names, 1e-5))
    wrong = copy.deepcopy(agg); wrong["ours_30000"]["PSNR"] = 2.1
    checks["reject_incorrect_aggregate"] = rejected(lambda: validate_metrics(wrong, pv, names, 1e-5))
    checks["reject_incomplete_training"] = rejected(lambda: check_trace({"rows": []}, [], {}, 1., {}))
    # Constant positional LR gives an independent, hand-computable positive
    # trace fixture rather than copying the exponential schedule formula.
    options = {"position_lr_init": 1e-4, "position_lr_final": 1e-4, "position_lr_max_steps": TOTAL,
               "feature_lr": .0025, "opacity_lr": .025, "scaling_lr": .005, "rotation_lr": .001}
    lr = {"xyz": .0002, "f_dc": .0025, "f_rest": .000125, "opacity": .025, "scaling": .005, "rotation": .001}
    acceptance = {"LR_absolute_tolerance": 1e-14, "densification_steps": list(range(600, 15000, 100)),
                  "opacity_reset_steps": [3000, 6000, 9000, 12000]}
    trace = {"rows": [{"iteration": i, "camera": "frame.JPG", "loss": .1, "l1": .08, "points": 10, "lr": lr}
                      for i in range(1, TOTAL + 1)],
             "events": [{"iteration": i, "method": "densify_and_prune"} for i in acceptance["densification_steps"]]
                       + [{"iteration": i, "method": "reset_opacity"} for i in acceptance["opacity_reset_steps"]]}
    expected = ["frame.JPG"] * TOTAL
    checks["complete_trace_positive"] = check_trace(trace, expected, options, 2., acceptance)["iterations"] == TOTAL
    trace["rows"][27000]["camera"] = "wrong.JPG"
    checks["reject_late_camera_mismatch"] = rejected(lambda: check_trace(trace, expected, options, 2., acceptance))
    trace["rows"][27000]["camera"] = "frame.JPG"
    trace["rows"][27000]["lr"] = dict(lr, opacity=.026)
    checks["reject_late_LR_mismatch"] = rejected(lambda: check_trace(trace, expected, options, 2., acceptance))
    trace["rows"][27000]["lr"] = lr
    trace["events"].pop()
    checks["reject_missing_opacity_reset"] = rejected(lambda: check_trace(trace, expected, options, 2., acceptance))
    try:
        train(False)
    except PermissionError:
        checks["reject_unapproved_full_before_GPU_access"] = True
    else:
        checks["reject_unapproved_full_before_GPU_access"] = False
    checks["self_test_imports_no_torch_or_p4"] = "torch" not in sys.modules and not any(k == "p4" or k.startswith("p4.") for k in sys.modules)
    class FakeChild:
        def __init__(self, replies): self.replies = iter(replies); self.actions = []
        def wait(self, timeout):
            self.actions.append("wait")
            reply = next(self.replies)
            if reply == "timeout": raise subprocess.TimeoutExpired("test", timeout)
            return reply
        def terminate(self): self.actions.append("SIGTERM")
        def kill(self): self.actions.append("KILL")
    records = []
    child = FakeChild(["timeout", 0])
    control = wait_with_recovery(child, 1., time.monotonic() + 1., lambda name, value: records.append(name))
    checks["graceful_stop_precedes_checkpoint_window"] = child.actions == ["wait", "SIGTERM", "wait"] and not control["forced_kill"]
    child = FakeChild(["timeout", "timeout", -9])
    control = wait_with_recovery(child, 1., time.monotonic() + 1., lambda name, value: records.append(name))
    checks["hard_kill_only_after_grace_timeout"] = child.actions == ["wait", "SIGTERM", "wait", "KILL", "wait"] and control["forced_kill"]
    child = FakeChild([0])
    control = wait_with_recovery(child, 1., time.monotonic() + 1., lambda name, value: records.append(name))
    checks["healthy_child_gets_no_signal"] = child.actions == ["wait"] and not control["graceful_SIGTERM_requested"]
    from unittest.mock import patch
    from types import SimpleNamespace
    with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="hpc2ssd root USR 178828520 0 0 7 none extra\n")):
        quota = quota_snapshot()
    checks["quota_uses_columns3and6"] = quota["used_plus_in_doubt_bytes"] == (178828520 + 7) * 1024
    with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="hpc2ssd malformed\n")):
        checks["reject_unparseable_quota"] = rejected(quota_snapshot)
    if not all(checks.values()): raise AssertionError(checks)
    print(json.dumps({"status": "PASS", "count": len(checks), "checks": checks}, indent=2))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "evaluate", "self-test", "_native_child"))
    parser.add_argument("--approved-over30min", action="store_true")
    parser.add_argument("--native-stage", choices=("render", "metrics"))
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare": prepare()
    elif args.mode == "train": train(args.approved_over30min)
    elif args.mode == "evaluate": evaluate()
    elif args.mode == "self-test": self_test()
    else:
        expected = (EVAL / "model").resolve()
        if args.native_stage is None or args.model is None or args.model.resolve() != expected:
            raise ValueError("Internal native child requires the dedicated evaluation model")
        native_child(args.native_stage, expected)
