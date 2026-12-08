"""Isolated room 30k debug continuation, with real checkpoint replay proof.

Never modifies core/frozen sources. A CPU controller owns Slurm submissions and
the 65 GPU-minute aggregate training allocation cap. This executable accepts at
most three bounded segments, archives every recovery boundary on a distinct HDD,
and independently verifies entry/exit state, RNG and remaining-camera queues.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import gs_room_followthrough_20261009 as room
import gs_room_full_followthrough_20261009 as full

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = room.OUT.parent / "gs_room_debug_v1"
PLAN = OUT / "criteria.json"
DATA = OUT / "dataset"
TRAIN = OUT / "training"
ARCHIVE_DEFAULT = ROOT / "archives/gs_room_debug_20261010/checkpoints"
TOTAL = 30000
MAX_SEGMENTS = 3
SEGMENT_WALL_MINUTES = (25, 25, 15)
SEGMENT_MAX_SECONDS = (1200, 1200, 720)
APPROVAL_SHA256 = "ea2a8a5af2ee70caa7b4327a321ddfd01f1eb52147140cc16ae6c1065374cf05"
PARAMETERS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")


def read(path): return full.read(path)
def sha(path): return full.sha(path)
def save(path, value): return full.save(Path(path), value)


def atomic_json(path, value):
    """The only mutable output is a small progress pointer; evidence is append-only."""
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists(): raise FileExistsError("Unresolved previous progress write")
    save(temporary, value)
    os.replace(temporary, path)


def freeze_record(path): return {"path": str(Path(path)), "sha256": sha(path)}


def tree_digest(value, torch, np):
    """Device-independent exact bytes; no RNG mutation or tolerance."""
    h = hashlib.sha256()
    def put(tag, data=b""):
        h.update(tag); h.update(len(data).to_bytes(8, "little")); h.update(data)
    def visit(item):
        if torch.is_tensor(item):
            arr = item.detach().cpu().contiguous().numpy()
            put(b"T", (str(item.dtype) + repr(tuple(item.shape))).encode())
            put(b"D", memoryview(arr).cast("B"))
        elif isinstance(item, np.ndarray):
            arr = np.ascontiguousarray(item)
            put(b"A", (item.dtype.str + repr(item.shape)).encode()); put(b"D", memoryview(arr).cast("B"))
        elif isinstance(item, np.generic): visit(item.item())
        elif isinstance(item, dict):
            put(b"M", str(len(item)).encode())
            for key in sorted(item, key=lambda x: (type(x).__name__, repr(x))): visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            put(b"U" if isinstance(item, tuple) else b"L", str(len(item)).encode())
            for x in item: visit(x)
        elif item is None or isinstance(item, (bool, int, float, str)):
            put(type(item).__name__.encode(), repr(item).encode())
        else: raise TypeError("Unsupported exact state type: " + type(item).__name__)
    visit(value)
    return h.hexdigest()


def live_rng(torch, np):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def summary_state(capture, rng, remaining, camera_order, torch, np):
    return {"gaussians_and_optimizer_sha256": tree_digest(capture, torch, np),
            "parameter_sha256": {name: tree_digest(capture[i], torch, np) for i, name in enumerate(PARAMETERS, 1)},
            "RNG_sha256": {name: tree_digest(rng[name], torch, np) for name in ("python", "numpy", "torch", "cuda")},
            "remaining_camera_indices": list(remaining), "camera_order": list(camera_order)}


def checkpoint_summary(path, expected_fingerprint=None):
    import numpy as np
    import torch
    before = sha(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1 or len(payload.get("gaussians", [])) != 12:
        raise ValueError("Expected complete p4 recovery checkpoint")
    iteration = payload.get("iteration")
    names = payload.get("camera_order", [])
    remaining = payload.get("remaining_camera_indices")
    if type(iteration) is not int or not 0 < iteration <= TOTAL or len(names) != 272 or len(set(names)) != 272:
        raise ValueError("Checkpoint iteration/camera contract invalid")
    if not isinstance(remaining, list) or len(set(remaining)) != len(remaining) or any(type(i) is not int or not 0 <= i < 272 for i in remaining):
        raise ValueError("Checkpoint remaining-camera queue invalid")
    signature = payload["signature"]
    if signature["iterations"] != TOTAL or signature["seed"] != 0 or (expected_fingerprint is not None and signature["dataset_fingerprint"] != expected_fingerprint):
        raise ValueError("Checkpoint protocol differs")
    state = summary_state(payload["gaussians"], payload["rng"], remaining, names, torch, np)
    protocol_hash = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if sha(path) != before: raise ValueError("Checkpoint changed while being read")
    return {"path": str(path), "sha256": before, "bytes": Path(path).stat().st_size, "iteration": iteration,
            "checkpoint_id": payload["checkpoint_id"], "protocol_hash": protocol_hash,
            "signature": signature, "state": state}


def assert_state(actual, expected):
    if actual != expected:
        differing = [key for key in expected if actual.get(key) != expected[key]]
        raise ValueError("Checkpoint state restoration/end-state mismatch: " + ",".join(differing))


def verify_frozen():
    plan = read(PLAN)
    for row in plan["frozen"]:
        if sha(row["path"]) != row["sha256"]: raise ValueError("Frozen debug source/evidence changed: " + row["path"])
    for relative, digest in plan["dataset_files"].items():
        if sha(DATA / relative) != digest: raise ValueError("Debug data bridge changed")
    if room.official.source_identity() != plan["native_source_identity"]:
        raise ValueError("Pinned vendor source/submodules changed")
    return plan


def prepare(archive_root, authorization):
    full.cpu_guard()
    if OUT.exists() or OUT.is_symlink(): raise FileExistsError("Independent debug namespace already exists")
    approved = read(authorization)
    if sha(authorization) != APPROVAL_SHA256 or approved.get("approved") is not True or not approved.get("user_message"):
        raise ValueError("Explicit debug-continuation authorization evidence required")
    old = full.verify_plan()
    archive = Path(archive_root).absolute()
    if archive != ARCHIVE_DEFAULT.absolute() or archive.exists() or archive.is_symlink():
        raise ValueError("Use the fresh designated project HDD checkpoint archive")
    if not (ROOT / "archives").is_dir() or (ROOT / "archives").stat().st_dev == room.OUT.stat().st_dev:
        raise ValueError("Project archive must be HDD storage distinct from runs SSD")
    # Check requirements before creating any output. Original files remain read-only.
    source_files = ["manifest.json", "sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt"]
    old_criteria = read(room.OUT / "criteria.json")
    OUT.mkdir(); (DATA / "sparse/0").mkdir(parents=True)
    archive.mkdir(parents=True)
    (OUT / "checkpoint_archive").symlink_to(archive, target_is_directory=True)
    for relative in source_files: shutil.copyfile(room.OUT / "dataset" / relative, DATA / relative)
    (DATA / "images").symlink_to((room.OUT / "dataset/images").resolve(), target_is_directory=True)
    from p4.train import validate_training_dataset
    _, fingerprint = validate_training_dataset(DATA)
    if fingerprint != old_criteria["dataset_fingerprint"]: raise ValueError("Cloned bridge fingerprint differs")
    frozen_paths = [Path(__file__).resolve(), Path(room.__file__), Path(full.__file__), Path(room.observer_lib.__file__),
                    full.PLAN, room.OUT / "criteria.json", room.OUT / "expected_camera_sequence.json",
                    full.RNG_REVIEW, full.ROTATION_REVIEW, Path(authorization).resolve(),
                    room.OUT / "project/observer/initial_0000.pth", room.OUT / "project/camera_contract.json",
                    room.official.OUT / "input_manifest.json"]
    frozen_paths += [ROOT / p for p in old_criteria["sources"]["project"]]
    save(OUT / "authorization.json", approved)
    plan = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PREPARED_AWAITING_REAL_RESUME_PROBE", "frozen": [freeze_record(p) for p in frozen_paths],
        "native_source_identity": {k:v for k,v in old_criteria["sources"].items() if k not in {"project", "wrapper"}},
        "dataset_fingerprint": fingerprint, "dataset_files": {p:sha(DATA/p) for p in source_files},
        "archive_root": str(archive), "archive_device": archive.stat().st_dev, "runs_device": OUT.stat().st_dev,
        "seed": 0, "iterations": TOTAL, "checkpoint_every": TOTAL, "snapshot_iterations": [TOTAL],
        "native_options": old["native_options"], "full_acceptance": old["full_acceptance"],
        "train_names": old["train_names"], "test_names": old["test_names"],
        "first_snapshot_reference": str(room.OUT / "project/observer/initial_0000.pth"),
        "first_camera_reference": str(room.OUT / "project/camera_contract.json"),
        "probe": {"split": 600, "end": 650, "branches": ["first", "resume_a", "resume_b"],
                  "target_iterations_unchanged": TOTAL, "default_schedule_unchanged": True,
                  "expected_minutes": [2,3], "hard_seconds": 420,
                  "scope": "Actual restore after density600; fork same600checkpoint into two independent601..650processes, before the next density event. Exact entry/RNG/queue and frame/LR/schedule checked; post numerical trajectory is descriptive."},
        "segments": {"maximum_count": MAX_SEGMENTS, "max_seconds_upper_bound": 1200,
                     "maximum_Slurm_wall_minutes_each":25, "total_training_GPU_seconds_cap":3900,
                     "Slurm_wall_minutes_by_index":list(SEGMENT_WALL_MINUTES),
                     "compute_max_seconds_by_index":list(SEGMENT_MAX_SECONDS),
                     "controller_rule":"At most three allocations with walltime caps25/25/15minutes and max_seconds1200/1200/720. Sum actual allocations plus in-flight reservations must stay<=3900seconds; any reduced walltime also reduces max_seconds to<=walltime_seconds-180. Probe is separately bounded and free.",
                     "no_automatic_retry_after_failure":True},
        "source_protocol":"Same30000step/seed0/full-sourceSfM official-reproduction adapter as approved plan; not a strict project comparison.",
        "strict_rotation_update":"FAIL retained; isotropic-rotation sensitivity explained locally, tiny-gradient origin and long-term impact UNVERIFIED.",
        "no_downloads":True, "old_outputs_modified":False}
    save(PLAN, plan)
    atomic_json(OUT / "progress.json", {"status":"PROBE_REQUIRED", "completed_iteration":0, "next_segment_index":1})
    print(json.dumps({"status":plan["status"], "criteria":str(PLAN), "archive_root":str(archive)}))


class ContinuationObserver(room.Observer):
    def __init__(self, function, torch, np, folder, expected, stop_after):
        super().__init__(function, torch, folder, "project", 0)
        self.np = np; self.expected = expected; self.entry = None; self.exit_state = None
        self.stop_after = stop_after  # Parent observer sends SIGUSR1 after backward; p4 saves after the full update.

    def snapshot(self, phase, step, model):
        # Prior full first-state evidence is retained. Record exact byte hashes
        # here instead of duplicating large tensors at every segment boundary.
        return

    def state(self, frame):
        values = frame.f_locals
        return summary_state(values["gaussians"].capture(), live_rng(self.torch, self.np), values["remaining"],
                             [c.image_name for c in values["cameras"]], self.torch, self.np)

    def __call__(self, frame, event, arg):
        relevant = frame.f_code is self.function.__code__
        at_entry = relevant and event == "line" and frame.f_lineno == self.begin_line and self.entry is None
        result = super().__call__(frame, event, arg)
        if at_entry:
            self.entry = self.state(frame)
            assert_state(self.entry, self.expected)
            save(self.folder.parent / "entry_state.json", {"iteration_next":frame.f_locals["iteration"], "state":self.entry})
        if relevant and event == "return" and "remaining" in frame.f_locals and self.model is not None:
            self.exit_state = self.state(frame)
        return result


def worker(output, observer, resume, max_seconds, stop_after, diagnostic):
    plan = verify_frozen(); full.gpu_guard()
    if os.environ.get("SLURM_JOB_PARTITION") != "debug": raise RuntimeError("This runner is explicitly for debug allocations")
    output, observer = Path(output).resolve(), Path(observer).resolve()
    if not output.is_relative_to(OUT.resolve()) or not observer.is_relative_to(OUT.resolve()):
        raise ValueError("Worker output must remain in the independent debug namespace")
    if observer.exists(): raise FileExistsError("Preserve existing observer")
    observer.mkdir(parents=True)
    import numpy as np
    import torch
    import urllib.request
    def blocked(*args, **kwargs): raise RuntimeError("Prepared GPU worker cannot download")
    urllib.request.urlopen = blocked; urllib.request.urlretrieve = blocked; torch.hub.download_url_to_file = blocked
    if resume:
        boundary = checkpoint_summary(output / "checkpoints/latest.pth", plan["dataset_fingerprint"])
        expected = boundary["state"]
    else:
        previous = torch.load(plan["first_snapshot_reference"], map_location="cpu", weights_only=False)
        expected = summary_state(previous["gaussians"], previous["rng"], list(range(272)),
                                 [c["name"] for c in read(plan["first_camera_reference"])["cameras"]], torch, np)
        boundary = None
    from p4 import train as project
    argv = ["--dataset",str(DATA),"--output",str(output),"--iterations",str(TOTAL),"--seed","0",
            "--checkpoint-every",str(TOTAL),"--checkpoint-iterations",str(TOTAL),"--max-seconds",str(max_seconds)]
    if resume: argv.append("--resume")
    if diagnostic: argv.append("--diagnostic")
    args = project.make_parser().parse_args(argv)
    sys.path.insert(0, str(room.VENDOR))
    cls = importlib.import_module("scene").GaussianModel
    monitor = ContinuationObserver(project.train, torch, np, observer, expected, stop_after)
    originals = monitor.instrument(cls); room.observer_lib.BASE = OUT
    error = None; begin = time.monotonic()
    try:
        sys.settrace(monitor)
        project.train(args)
    except Exception as exc:
        error = {"type":type(exc).__name__,"message":str(exc)}
        raise
    finally:
        sys.settrace(None)
        for name, method in originals.items(): setattr(cls, name, method)
        monitor.finish({"resume":resume,"diagnostic":diagnostic,"starting_checkpoint":boundary,
                        "entry_state":monitor.entry,"exit_state":monitor.exit_state,
                        "default_schedule_unchanged":True,"error":error,"worker_wall_seconds":time.monotonic()-begin})


def archive_checkpoint(model, name, plan, checkpoint_id):
    archive = Path(plan["archive_root"])
    if archive.stat().st_dev == OUT.stat().st_dev: raise ValueError("Checkpoint archive must stay on distinct HDD")
    source = Path(model) / "checkpoints/latest.pth"
    source_hash = sha(source); destination = archive / (name + ".pth")
    if destination.exists(): raise FileExistsError("Preserve previous recovery boundary")
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src,dst,8<<20); dst.flush(); os.fsync(dst.fileno())
    if sha(destination) != source_hash or sha(source) != source_hash: raise ValueError("HDD recovery copy hash mismatch")
    timing = Path(model) / "checkpoints/latest_timing.json"
    timing_copy = archive / (name + "_timing.json")
    if not timing.is_file(): raise ValueError("Complete recovery timing sidecar missing")
    if timing_copy.exists(): raise FileExistsError("Preserve previous recovery timing evidence")
    payload_timing = read(timing)
    if payload_timing.get("checkpoint_id") != checkpoint_id:
        raise ValueError("Recovery timing sidecar does not belong to the checkpoint")
    shutil.copyfile(timing,timing_copy)
    if sha(timing_copy) != sha(timing): raise ValueError("Recovery timing copy mismatch")
    return {"path":str(destination),"sha256":source_hash,"bytes":destination.stat().st_size,
            "timing_path":str(timing_copy),"timing_sha256":sha(timing_copy)}


def clone_boundary(boundary, output):
    directory = Path(output) / "checkpoints"; directory.mkdir(parents=True,exist_ok=False)
    for source, target, digest in ((boundary["path"],"latest.pth",boundary["sha256"]),
                                    (boundary["timing_path"],"latest_timing.json",boundary["timing_sha256"])):
        shutil.copyfile(source,directory/target)
        if sha(directory/target) != digest: raise ValueError("Probe fork did not preserve boundary bytes")


def check_slice(trace, start, end, plan):
    rows = trace["rows"]
    if [r["iteration"] for r in rows] != list(range(start+1,end+1)):
        raise ValueError("Segment has missing/duplicate optimization steps")
    expected = read(room.OUT / "expected_camera_sequence.json")[start:end]
    if [r["camera"] for r in rows] != expected: raise ValueError("Segment frame sequence differs")
    if not rows or any(not math.isfinite(r["loss"]) or not math.isfinite(r["l1"]) or r["points"] < 1 or any(not math.isfinite(v) for v in r["lr"].values()) for r in rows):
        raise ValueError("Segment contains nonfinite/empty training trace")
    options=plan["native_options"];extent=read(plan["first_camera_reference"])["extent"]
    for row in rows:
        t=min(1.,max(0.,row["iteration"]/options["position_lr_max_steps"]))
        position=math.exp(math.log(options["position_lr_init"]*extent)*(1-t)+math.log(options["position_lr_final"]*extent)*t)
        wanted_lr={"xyz":position,"f_dc":options["feature_lr"],"f_rest":options["feature_lr"]/20,
                   "opacity":options["opacity_lr"],"scaling":options["scaling_lr"],"rotation":options["rotation_lr"]}
        if set(row["lr"])!=set(wanted_lr) or any(abs(row["lr"][key]-value)>plan["full_acceptance"]["LR_absolute_tolerance"] for key,value in wanted_lr.items()):
            raise ValueError("Segment LR differs at iteration"+str(row["iteration"]))
    for method, key in (("densify_and_prune","densification_steps"),("reset_opacity","opacity_reset_steps")):
        wanted = [i for i in plan["full_acceptance"][key] if start < i <= end]
        if [e["iteration"] for e in trace["events"] if e["method"] == method] != wanted:
            raise ValueError("Segment schedule differs: " + method)
    return {"start_exclusive":start,"end_inclusive":end,"steps":len(rows),"exact_frame_sequence":True,
            "finite":True,"LR_schedule":"PASS","schedule_triggers":"PASS"}


def run_case(output, folder, resume, max_seconds, stop_after, diagnostic, hard_seconds):
    folder.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,"-u","-B",str(Path(__file__).resolve()),"_worker","--output",str(output),
               "--observer",str(folder/"observer"),"--max-seconds",str(max_seconds),"--stop-after",str(stop_after)]
    if resume: command.append("--resume")
    if diagnostic: command.append("--diagnostic")
    save(folder/"started.json",{"argv":command,"job_id":os.environ.get("SLURM_JOB_ID"),"created_utc":datetime.now(timezone.utc).isoformat()})
    begin = time.monotonic()
    with (folder/"worker.log").open("x") as log:
        child = subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        # p4 normally stops itself at max_seconds. This fallback still allows
        # safe checkpoint save if a step or startup takes unexpectedly long.
        control = full.wait_with_recovery(child,max(1,hard_seconds-120),begin+hard_seconds,
                                          lambda name,value:save(folder/(name+".json"),value))
    if control["forced_kill"] or control["exit_code"] != 0: raise RuntimeError("Worker failed; preserve partial state and stop")
    plan = read(PLAN); current = checkpoint_summary(Path(output)/"checkpoints/latest.pth",plan["dataset_fingerprint"])
    trace = read(folder/"observer/trace.json")
    if trace["error"] is not None or trace["entry_state"] is None or trace["exit_state"] is None:
        raise ValueError("Incomplete boundary observer")
    start = trace["starting_checkpoint"]["iteration"] if resume else 0
    assert_state(current["state"],trace["exit_state"])
    status = read(Path(output)/"training_status.json")
    if status["iteration"] != current["iteration"] or status["status"] not in {"complete","paused_at_safe_boundary"}:
        raise ValueError("Status/checkpoint boundary mismatch")
    if stop_after and current["iteration"] != stop_after: raise ValueError("Probe did not stop at exact complete-update boundary")
    checked = check_slice(trace,start,current["iteration"],plan)
    save(folder/"boundary_audit.json",{"status":"PASS_EXACT_ENTRY_EXIT_RECOVERY_STATE", "checkpoint":current,"slice":checked,
                                      "process_control":control,"wall_seconds":time.monotonic()-begin})
    return current,trace,checked


def probe():
    plan = verify_frozen(); full.gpu_guard()
    folder = OUT/"probe"
    if folder.exists(): raise FileExistsError("No automatic probe retry")
    folder.mkdir(); started=time.monotonic()
    try:
        first=folder/"first"; model=first/"training"
        a,ta,_=run_case(model,first,False,300,600,True,300)
        boundary=archive_checkpoint(model,"probe_000600",plan,a["checkpoint_id"])
        outcomes={}
        for role in ("resume_a","resume_b"):
            case=folder/role; output=case/"training"
            # run_case owns its case folder; place the clone first then use a
            # separate observer/run folder inside it.
            clone_boundary(boundary,output)
            remaining=plan["probe"]["hard_seconds"]-(time.monotonic()-started)
            if remaining < 45: raise TimeoutError("Probe overall hard budget exhausted")
            state,trace,slice_info=run_case(output,case/"run",True,180,650,True,min(240,remaining))
            archived=archive_checkpoint(output,"probe_"+role+"_000650",plan,state["checkpoint_id"])
            outcomes[role]={"checkpoint":state,"trace":trace,"slice":slice_info,"archive":archived}
        left,right=outcomes["resume_a"]["trace"],outcomes["resume_b"]["trace"]
        if [r["lr"] for r in left["rows"]] != [r["lr"] for r in right["rows"]]: raise ValueError("Reloaded fork LR sequence mismatch")
        max_loss=max(abs(x["loss"]-y["loss"]) for x,y in zip(left["rows"],right["rows"]))
        save(folder/"completed.json",{"status":"PASS_ACTUAL_RESUME_BOUNDARY_AND_FORK_REPLAY", "job_id":os.environ["SLURM_JOB_ID"],
             "criteria_sha256":sha(PLAN),"wall_seconds":time.monotonic()-started,"boundary_iteration":600,"end_iteration":650,
             "first_checkpoint":boundary,"branches":{k:{key:v[key] for key in ("checkpoint","slice","archive")} for k,v in outcomes.items()},
             "exact_initial_entry_and_RNG_verified":True,"exact_restored_optimizer_and_queue":True,
             "frame_sequence_and_LR_match":True,"fork_end_state_exact":left["exit_state"]==right["exit_state"],
             "fork_max_loss_difference":max_loss,
             "scope":"Restoration/continuity PASS; floating training trajectories can diverge after identical reload. No numerical tolerance changed, no whole30k equivalence claim."})
        atomic_json(OUT/"progress.json",{"status":"READY_FOR_SEGMENT","completed_iteration":0,"next_segment_index":1})
        print(json.dumps({"status":"PASS_ACTUAL_RESUME_BOUNDARY_AND_FORK_REPLAY","wall_seconds":time.monotonic()-started}))
    except Exception as exc:
        save(folder/"failure.json",{"type":type(exc).__name__,"message":str(exc),"job_id":os.environ.get("SLURM_JOB_ID")})
        atomic_json(OUT/"progress.json",{"status":"FAILED","where":"probe","automatic_retry":False});raise


def segment(index,max_seconds):
    if type(index) is not int or not 1 <= index <= MAX_SEGMENTS or not math.isfinite(max_seconds) or not 1 <= max_seconds <= SEGMENT_MAX_SECONDS[index-1]:
        raise ValueError("Segment index1..3 and max_seconds bounded by1200/1200/720 required")
    started=time.monotonic();plan=verify_frozen();full.gpu_guard()
    if read(OUT/"probe/completed.json")["status"] != "PASS_ACTUAL_RESUME_BOUNDARY_AND_FORK_REPLAY": raise ValueError("Real resume probe required")
    progress=read(OUT/"progress.json")
    if progress.get("status") != "READY_FOR_SEGMENT" or progress.get("next_segment_index") != index:
        raise ValueError("Prior segment not verified or continuation blocked")
    previous=None
    if index>1:
        previous=read(OUT/f"segments/{index-1:04d}/receipt.json")
        if not previous["safe_checkpoint_verified"] or previous["completed_iteration"] >= TOTAL: raise ValueError("Invalid previous boundary")
        if sha(TRAIN/"checkpoints/latest.pth") != previous["archive_checkpoint_sha256"]: raise ValueError("Current recovery state differs from preserved previous boundary")
    elif TRAIN.exists(): raise FileExistsError("First formal debug run must start fresh")
    folder=OUT/f"segments/{index:04d}"
    try:
        current,trace,slice_info=run_case(TRAIN,folder,index>1,max_seconds,0,False,max_seconds+165)
        expected_start=previous["completed_iteration"] if previous else 0
        if slice_info["start_exclusive"] != expected_start: raise ValueError("Segment continuity mismatch")
        if previous and current["protocol_hash"] != previous["protocol_hash"]: raise ValueError("Recovery protocol hash changed")
        archive=archive_checkpoint(TRAIN,f"segment_{index:04d}_step_{current['iteration']:06d}",plan,current["checkpoint_id"])
        done=current["iteration"]==TOTAL
        receipt={"status":"FULL_30000_REACHED" if done else "SEGMENT_COMPLETE","index":index,
            "iterations_start_exclusive":expected_start,"iterations_end_inclusive":current["iteration"],
            "completed_iteration":current["iteration"],"training_completed":done,"safe_checkpoint_verified":True,
            "archive_checkpoint_path":archive["path"],"archive_checkpoint_sha256":archive["sha256"],"archive":archive,
            "protocol_hash":current["protocol_hash"],"checkpoint_id":current["checkpoint_id"],
            "criteria_sha256":sha(PLAN),"job_id":os.environ["SLURM_JOB_ID"],"wall_seconds":time.monotonic()-started,
            "max_seconds":max_seconds,"trace_sha256":sha(folder/"observer/trace.json"),"slice":slice_info,
            "allocation_budget":"Controlled by caller:actual+reserved trainingGPUseconds<=3900; at most3segments25/25/15min."}
        save(folder/"receipt.json",receipt)
        # The controller writes PARTIAL_BUDGET_EXHAUSTED on index3 if unfinished.
        # Keep this marker actionable for that bounded handoff; index4 is rejected.
        status="AWAITING_AGGREGATE" if done else "READY_FOR_SEGMENT"
        atomic_json(OUT/"progress.json",{"status":status,"completed_iteration":current["iteration"],"next_segment_index":index+1,
                                       "latest_receipt":str(folder/"receipt.json"),"protocol_hash":current["protocol_hash"]})
        print(json.dumps(receipt))
    except Exception as exc:
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/"failure.json").exists(): save(folder/"failure.json",{"type":type(exc).__name__,"message":str(exc),"partial_state_preserved":True})
        atomic_json(OUT/"progress.json",{"status":"FAILED","where":f"segment{index}","automatic_retry":False});raise


def aggregate():
    # CPU-only operations may run at the end of the existing GPU allocation;
    # requiring a CPU partition here would prevent the controller's handoff.
    if not os.environ.get("SLURM_JOB_ID"): raise RuntimeError("Allocated Slurm job required for final audit")
    plan=verify_frozen()
    if (OUT/"completed.json").exists(): raise FileExistsError("Preserve prior final audit")
    progress=read(OUT/"progress.json")
    if progress.get("status") != "AWAITING_AGGREGATE" or progress.get("completed_iteration") != TOTAL:
        raise ValueError("All30000steps must finish before final aggregation")
    trace={"rows":[],"events":[]};receipts=[];last=0;protocol=None
    for index in range(1,progress["next_segment_index"]):
        folder=OUT/f"segments/{index:04d}";receipt=read(folder/"receipt.json")
        if receipt["index"]!=index or receipt["iterations_start_exclusive"]!=last or not receipt["safe_checkpoint_verified"] or receipt["criteria_sha256"]!=sha(PLAN):
            raise ValueError("Full trace has a missing/reordered boundary")
        if protocol and receipt["protocol_hash"]!=protocol:raise ValueError("Protocol hash differs across segments")
        protocol=receipt["protocol_hash"]
        if sha(folder/"observer/trace.json")!=receipt["trace_sha256"] or sha(receipt["archive_checkpoint_path"])!=receipt["archive_checkpoint_sha256"]:
            raise ValueError("Segment evidence/checkpoint archive changed")
        part=read(folder/"observer/trace.json");trace["rows"]+=part["rows"];trace["events"]+=part["events"]
        last=receipt["completed_iteration"];receipts.append(receipt)
    extent=read(OUT/"segments/0001/camera_contract.json")["extent"]
    if read(OUT/"segments/0001/camera_contract.json") != read(plan["first_camera_reference"]):
        raise ValueError("Full camera/extent contract differs from accepted short run")
    checked=full.check_trace(trace,read(room.OUT/"expected_camera_sequence.json"),plan["native_options"],extent,plan["full_acceptance"])
    final=checkpoint_summary(TRAIN/"checkpoints/latest.pth",plan["dataset_fingerprint"])
    if final["iteration"]!=TOTAL or final["protocol_hash"]!=protocol:raise ValueError("Final recovery boundary mismatch")
    import numpy as np
    from plyfile import PlyData
    point=TRAIN/"point_cloud/iteration_30000/point_cloud.ply";meta=read(point.parent/"metadata.json")
    vertex=PlyData.read(str(point),mmap=True)["vertex"].data
    if meta["iteration"]!=TOTAL or meta["active_sh_degree"]!=3 or meta["ply_sha256"]!=sha(point) or len(vertex)!=meta["gaussians"] or not all(np.isfinite(vertex[k]).all() for k in vertex.dtype.names):
        raise ValueError("Final SH3PLY incomplete/nonfinite")
    save(OUT/"full_trace.json",trace)
    result={"status":"PASS_COMPLETE_DEBUG_30K_CONTINUITY","completed_iteration":TOTAL,"criteria_sha256":sha(PLAN),"segments":receipts,
        "trace_audit":checked,"final_checkpoint":final,"final_PLY":freeze_record(point),"final_gaussians":len(vertex),
        "full_trace_sha256":sha(OUT/"full_trace.json"),"protocol_hash":protocol,"job_id":os.environ["SLURM_JOB_ID"],
        "strict_rotation_update":"FAIL retained; whole-trajectory numerical equivalence UNVERIFIED.",
        "next":"Native independent39frame evaluation in this same debug namespace."}
    save(OUT/"completed.json",result)
    atomic_json(OUT/"progress.json",{"status":"TRAINING_VERIFIED_AWAITING_EVALUATION","completed_iteration":TOTAL,"next_segment_index":len(receipts)+1})
    print(json.dumps({"status":result["status"],"segments":len(receipts),"final_gaussians":len(vertex)}))


def evaluate():
    start=time.monotonic();plan=verify_frozen();runtime=full.gpu_guard();room.official.verify_cache()
    if os.environ.get("SLURM_JOB_PARTITION") != "debug": raise RuntimeError("This evaluation explicitly requires debug")
    done=read(OUT/"completed.json")
    if done["status"]!="PASS_COMPLETE_DEBUG_30K_CONTINUITY" or done["criteria_sha256"]!=sha(PLAN):raise ValueError("Verified debug training required")
    point=Path(done["final_PLY"]["path"])
    if sha(point)!=done["final_PLY"]["sha256"]:raise ValueError("Final debug PLY changed")
    folder=OUT/"evaluation";folder.mkdir(exist_ok=False);model=folder/"model";dest=model/"point_cloud/iteration_30000";dest.mkdir(parents=True)
    (dest/"point_cloud.ply").symlink_to(point)
    cfg=argparse.Namespace(sh_degree=3,source_path=str(room.official.DATA),model_path=str(model),images="images_2",depths="",resolution=-1,
                           white_background=False,train_test_exp=False,data_device="cuda",eval=True)
    (model/"cfg_args").write_text(str(cfg)+"\n")
    try:
        for stage in ("render","metrics"):
            remaining=480-(time.monotonic()-start)-20
            if remaining<5:raise TimeoutError("Evaluation hard budget exhausted")
            with (folder/(stage+".log")).open("x") as log:
                subprocess.run([sys.executable,"-u","-B",str(Path(__file__).resolve()),"_native_child","--native-stage",stage],
                               cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
        frames=full.verify_images(model,plan)
        metrics=read(model/"results.json");per_view=read(model/"per_view.json")
        means=full.validate_metrics(metrics,per_view,plan["full_acceptance"]["native_PNG_names"],plan["full_acceptance"]["metric_mean_absolute_tolerance"])
        save(folder/"frames.json",frames)
        old=read(room.official.OUT/"metrics/completed.json")["metrics"]["ours_30000"]
        result={"status":"PASS_DEBUG_MODEL_NATIVE_EVALUATION_39PAIRS","runtime":runtime,"criteria_sha256":sha(PLAN),
            "training_receipt_sha256":sha(OUT/"completed.json"),"metrics":metrics,"aggregation":means,"frame_count":len(frames),
            "metric_convention":"Pinned official PNG PSNR/SSIM/LPIPS-VGG rawRGB[0,1]; no p4 evaluator.",
            "descriptive_old_native_difference":{m:metrics["ours_30000"][m]-old[m] for m in ("PSNR","SSIM","LPIPS")},
            "results_sha256":sha(model/"results.json"),"per_view_sha256":sha(model/"per_view.json"),"frames_sha256":sha(folder/"frames.json"),
            "wall_seconds":time.monotonic()-start,"quality_equivalence":"UNVERIFIED; no posthoc score tolerance.","formal_project_table_replaced":False}
        save(folder/"completed.json",result)
        atomic_json(OUT/"progress.json",{"status":"TRAINING_AND_NATIVE_EVALUATION_COMPLETE","completed_iteration":TOTAL})
        print(json.dumps({"status":result["status"],"metrics":metrics}))
    except Exception as exc:
        save(folder/"failure.json",{"type":type(exc).__name__,"message":str(exc),"partial_outputs_preserved":True});raise


def self_test():
    import copy
    import numpy as np
    import torch
    from unittest.mock import patch
    checks={}
    # Exercise the actual byte-level restoration gate with a native-shaped
    # capture, including Adam step/moments/LR and all density statistics.
    rng={"python":random.Random(0).getstate(),"numpy":np.random.RandomState(0).get_state(),
         "torch":torch.Generator().manual_seed(0).get_state(),"cuda":[torch.tensor([1,2,3],dtype=torch.uint8)]}
    capture=(0,torch.arange(6,dtype=torch.float32).reshape(2,3),torch.zeros(2,1,3),
             torch.zeros(2,15,3),torch.ones(2,3),torch.ones(2,4),torch.ones(2,1),
             torch.zeros(2),torch.zeros(2,1),torch.ones(2,1),
             {"state":{0:{"step":torch.tensor(600.),"exp_avg":torch.zeros(2,3),"exp_avg_sq":torch.ones(2,3)}},
              "param_groups":[{"lr":.001,"params":[0],"name":"xyz","eps":1e-15}]},1.5)
    complete=summary_state(capture,rng,[1,0],["a","b"],torch,np)
    assert_state(summary_state(copy.deepcopy(capture),copy.deepcopy(rng),[1,0],["a","b"],torch,np),complete)
    checks["native_capture_exact_copy"]=True
    for index in range(1,10):
        changed=copy.deepcopy(capture);changed[index].view(-1)[0]+=1
        checks["detect_parameter_or_density_field_"+str(index)]=summary_state(changed,rng,[1,0],["a","b"],torch,np)!=complete
    for field in ("step","exp_avg","exp_avg_sq"):
        changed=copy.deepcopy(capture);changed[10]["state"][0][field].view(-1)[0]+=1
        checks["detect_Adam_"+field]=summary_state(changed,rng,[1,0],["a","b"],torch,np)!=complete
    changed=copy.deepcopy(capture);changed[10]["param_groups"][0]["lr"]*=.9
    checks["detect_optimizer_LR"]=summary_state(changed,rng,[1,0],["a","b"],torch,np)!=complete
    for stream in ("python","numpy","torch","cuda"):
        changed=copy.deepcopy(rng)
        if stream=="python":changed[stream]=random.Random(1).getstate()
        elif stream=="numpy":changed[stream]=np.random.RandomState(1).get_state()
        elif stream=="torch":changed[stream][0]^=1
        else:changed[stream][0][0]^=1
        checks["detect_RNG_"+stream]=summary_state(capture,changed,[1,0],["a","b"],torch,np)!=complete
    checks["dictionary_order_is_not_state"]=tree_digest({"a":1,"b":2},torch,np)==tree_digest({"b":2,"a":1},torch,np)
    checks["shape_is_state"]=tree_digest(torch.ones(2,3),torch,np)!=tree_digest(torch.ones(3,2),torch,np)
    checks["dtype_is_state"]=tree_digest(torch.ones(2,dtype=torch.float32),torch,np)!=tree_digest(torch.ones(2,dtype=torch.float64),torch,np)
    checks["never_initializes_CUDA_for_CPU_hashing"]=not torch.cuda.is_initialized()
    options={"position_lr_max_steps":30000,"position_lr_init":.00016,"position_lr_final":.0000016,
             "feature_lr":.0025,"opacity_lr":.025,"scaling_lr":.005,"rotation_lr":.001}
    slice_plan={"native_options":options,"first_camera_reference":"synthetic_camera",
                "full_acceptance":{"LR_absolute_tolerance":1e-14,"densification_steps":[600,700],"opacity_reset_steps":[]}}
    fixture={"rows":[],"events":[{"iteration":600,"method":"densify_and_prune"}]}
    for step in (599,600,601):
        t=step/30000
        rate=math.exp(math.log(options["position_lr_init"]*2)*(1-t)+math.log(options["position_lr_final"]*2)*t)
        fixture["rows"].append({"iteration":step,"camera":"image","loss":.1,"l1":.1,"points":5,
                                "lr":{"xyz":rate,"f_dc":.0025,"f_rest":.0025/20,"opacity":.025,"scaling":.005,"rotation":.001}})
    def fake_read(path):return {"extent":2.} if str(path)=="synthetic_camera" else ["image"]*TOTAL
    with patch(__name__+".read",side_effect=fake_read):
        checks["slice_crosses_density_boundary_positive"]=check_slice(fixture,598,601,slice_plan)["steps"]==3
        for kind in ("missing_step","camera","NaN","LR","missing_density"):
            bad=copy.deepcopy(fixture)
            if kind=="missing_step":bad["rows"].pop()
            elif kind=="camera":bad["rows"][1]["camera"]="wrong"
            elif kind=="NaN":bad["rows"][1]["loss"]=float("nan")
            elif kind=="LR":bad["rows"][1]["lr"]["xyz"]*=.9
            else:bad["events"]=[]
            try:check_slice(bad,598,601,slice_plan)
            except ValueError:checks["reject_slice_"+kind]=True
            else:raise AssertionError("Slice validation accepted "+kind)
    state={"gaussians_and_optimizer_sha256":"a","RNG_sha256":{"python":"a"},"remaining_camera_indices":[1,2],"camera_order":["a","b"]}
    assert_state(copy.deepcopy(state),state);checks["exact_state_positive"]=True
    for key,value in (("gaussians_and_optimizer_sha256","bad"),("RNG_sha256",{"python":"bad"}),("remaining_camera_indices",[2,1]),("camera_order",["b","a"])):
        other=copy.deepcopy(state);other[key]=value
        try:assert_state(other,state)
        except ValueError:checks["reject_changed_"+key]=True
        else:raise AssertionError(key)
    checks["target_fixed30000"]=TOTAL==30000
    checks["max_three_segments_65min"]=MAX_SEGMENTS==3 and sum(SEGMENT_WALL_MINUTES)==65
    for index,seconds in ((0,1200),(4,1200),(1,1201),(1,0),(3,721),(1,float("nan"))):
        try:segment(index,seconds)
        except ValueError:checks[f"reject_invalid_segment_{index}_{seconds}"]=True
        else:raise AssertionError("Invalid segment entered execution")
    checks["no_training_imports"]=not any(k=="p4" or k.startswith("p4.") for k in sys.modules)
    if not all(checks.values()):raise AssertionError(checks)
    print(json.dumps({"status":"PASS","count":len(checks),"checks":checks},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","probe","segment","aggregate","evaluate","self-test","_worker","_native_child"))
    parser.add_argument("--archive-root",type=Path,default=ARCHIVE_DEFAULT)
    parser.add_argument("--authorization-evidence",type=Path)
    parser.add_argument("--index",type=int)
    parser.add_argument("--max-seconds",type=float,default=1200)
    parser.add_argument("--output",type=Path);parser.add_argument("--observer",type=Path)
    parser.add_argument("--resume",action="store_true");parser.add_argument("--diagnostic",action="store_true")
    parser.add_argument("--stop-after",type=int,default=0);parser.add_argument("--native-stage",choices=("render","metrics"))
    args=parser.parse_args()
    if args.mode=="prepare":
        if args.authorization_evidence is None:parser.error("--authorization-evidence required")
        prepare(args.archive_root,args.authorization_evidence)
    elif args.mode=="probe":probe()
    elif args.mode=="segment":segment(args.index,args.max_seconds)
    elif args.mode=="aggregate":aggregate()
    elif args.mode=="evaluate":evaluate()
    elif args.mode=="self-test":self_test()
    elif args.mode=="_worker":worker(args.output,args.observer,args.resume,args.max_seconds,args.stop_after,args.diagnostic)
    else:
        if args.native_stage is None:parser.error("--native-stage required")
        full.native_child(args.native_stage,OUT/"evaluation/model")
