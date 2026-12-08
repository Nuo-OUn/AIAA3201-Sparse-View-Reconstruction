"""Bounded native GSFixer execution with recovery at update/whole-clip boundaries.

This runner does not apply scientific patches. --source-root chooses the native
or explicitly corrected checkout. Native training statements and generation
statements are executed unchanged, with AST-inserted boundary callbacks. Full
GPU equivalence remains a separate deployment gate after CPU regression tests.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time
import traceback
import types

import torch

try:
    from .state import (ReplayDataLoader, StatefulRegSet, atomic_json, atomic_torch,
                        capture_gaussians, restore_gaussians, restore_rng, rng_state,
                        sha256, tree_to)
except ImportError:
    from state import (ReplayDataLoader, StatefulRegSet, atomic_json, atomic_torch,
                       capture_gaussians, restore_gaussians, restore_rng, rng_state,
                       sha256, tree_to)


class SegmentComplete(Exception):
    """A normal, recoverable segment endpoint (exit status 75)."""


def fingerprint_source(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".cu", ".cpp", ".h", ".so") and "__pycache__" not in path.parts:
            files[path.relative_to(root).as_posix()] = sha256(path)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": files}


def compile_with_boundaries(method, kind):
    """Only insert runtime callbacks; do not rewrite loss/schedule expressions."""
    source = textwrap.dedent(inspect.getsource(method))
    tree = ast.parse(source)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    function.decorator_list = []
    inserted = 0
    if kind == "train":
        for node in ast.walk(function):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "iteration":
                node.body.append(ast.parse("self._p4_iteration_boundary(iteration, locals())").body[0])
                inserted += 1
        assert inserted == 1, "Unsupported upstream training loop"
    elif kind == "sparse_generation":
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and ast.unparse(node.targets[0]) == "self.random_pose":
                assert ast.unparse(node.value) == "self.generate_360_degree_poses(iteration)"
                node.value = ast.parse("self._p4_generation_pose(iteration)", mode="eval").body
                inserted += 1
            if isinstance(node, ast.For) and ast.unparse(node.target) == "(start_index, overlap)":
                assert ast.unparse(node.iter) == "zip(start_indices, overlaps)"
                node.iter = ast.parse("self._p4_remaining_clips(start_indices, overlaps)", mode="eval").body
                node.body.insert(0, ast.parse("self._p4_before_clip(start_index)").body[0])
                node.body.append(ast.parse("self._p4_clip_boundary(start_index)").body[0])
                inserted += 1
        assert inserted == 2, "Unsupported upstream sparse-generation loop"
    else:
        raise ValueError(kind)
    ast.fix_missing_locations(tree)
    namespace = dict(method.__globals__)
    exec(compile(tree, inspect.getsourcefile(method) + ":p4_boundaries", "exec"), namespace)
    return namespace[function.name], hashlib.sha256(source.encode()).hexdigest()


@contextlib.contextmanager
def native_loaders():
    import datasets
    original_loader, original_regset = torch.utils.data.DataLoader, datasets.RegSet
    torch.utils.data.DataLoader, datasets.RegSet = ReplayDataLoader, StatefulRegSet
    try:
        yield
    finally:
        torch.utils.data.DataLoader, datasets.RegSet = original_loader, original_regset


def assert_preloaded_dataset(dataset):
    """Fail closed if upstream starts doing random transformations in workers."""
    if not hasattr(dataset, "data_list") or len(dataset.data_list) != len(dataset):
        raise RuntimeError("Continuation requires native deterministic preloaded Dataset")
    before = rng_state()
    for index in range(len(dataset)):
        if dataset[index] is not dataset.data_list[index]:
            raise RuntimeError("Dataset __getitem__ must return its preloaded entry unchanged")
    after = rng_state()
    assert before["python"] == after["python"]
    assert torch.equal(before["torch_cpu"], after["torch_cpu"])
    assert before["numpy"][0] == after["numpy"][0]
    assert (before["numpy"][1] == after["numpy"][1]).all()
    assert before["numpy"][2:] == after["numpy"][2:]


class Continuation:
    def __init__(self, manager, native, options, provenance, started):
        self.manager, self.native, self.options = manager, native, options
        self.root = options.output_run.resolve()
        self.provenance, self.started = provenance, started
        self.stop_requested = False
        self.state = {"iteration": 0, "schedule_index": 0, "phase": "training",
                      "generation": None, "clips": [], "checkpoint_serial": 0,
                      "optimizer_updates": 0, "completed_clip_seconds": [],
                      "cumulative_segment_seconds": 0.0, "training_elapsed_seconds": 0.0}
        self.latest = None
        self.last_regset_size = 0
        self.segment_origin = 0
        self.max_observed_clip = options.estimated_clip_seconds
        self.scalar_stream = None
        train, train_hash = compile_with_boundaries(native.TrainManager.train, "train")
        manager.train = types.MethodType(train, manager)
        manager._p4_iteration_boundary = self.iteration_boundary
        self.train_hash = train_hash
        if manager.args.repair:
            generation, generation_hash = compile_with_boundaries(native.OutpaintSparse.run, "sparse_generation")
            self.generation_method, self.generation_hash = generation, generation_hash
        else:
            self.generation_method, self.generation_hash = None, None

    def status(self, state, **extra):
        atomic_json(self.root / "runtime_status.json", {
            "status": state, "iteration": self.state["iteration"],
            "optimizer_updates": self.state["optimizer_updates"],
            "phase": self.state["phase"], "schedule_index": self.state["schedule_index"],
            "next_clip": (self.state["generation"] or {}).get("next_clip"),
            "elapsed_segment_seconds": time.monotonic() - self.started,
            "source_sha256": self.provenance["source_sha256"],
            "protocol_sha256": self.provenance["protocol_sha256"],
            "latest_checkpoint": self.latest, **extra})

    def save(self, reason):
        save_started = time.monotonic()
        if self.scalar_stream is not None:
            self.scalar_stream.flush()
            os.fsync(self.scalar_stream.fileno())
        scene = self.manager.scene
        self.state["checkpoint_serial"] += 1
        payload = {"schema_version": 1, "provenance": self.provenance,
                   "runtime": dict(self.state),
                   "gaussians": capture_gaussians(scene.gaussians),
                   "loaders": {name: getattr(scene, name).state_dict() for name in
                               ("trainloader", "renderloader", "valloader")},
                   "regset": scene.regset.state_dict(include_data=False),
                   "ema_loss_for_log": self.manager.ema_loss_for_log,
                   "ema_Ll1depth_for_log": self.manager.ema_Ll1depth_for_log,
                   "rng": rng_state(), "reason": reason,
                   "segment_elapsed_seconds": time.monotonic() - self.started,
                   "parent_checkpoint": self.latest}
        name = f"checkpoint_{self.state['checkpoint_serial']:06d}_iter{self.state['iteration']:06d}.pt"
        self.latest = atomic_torch(self.root / "checkpoints" / name, payload)
        atomic_json(self.root / "latest_checkpoint.json", self.latest)
        duration = time.monotonic() - save_started
        if duration > self.options.checkpoint_margin_seconds:
            raise RuntimeError(f"Checkpoint exceeded reserved exit margin: {duration:.1f}s")
        return self.latest

    def restore(self):
        pointer = self.root / "latest_checkpoint.json"
        if not pointer.exists():
            return False
        self.latest = json.loads(pointer.read_text())
        path = Path(self.latest["path"])
        path.resolve().relative_to(self.root)
        if sha256(path) != self.latest["sha256"]:
            raise RuntimeError("Checkpoint checksum mismatch")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["provenance"] != self.provenance:
            raise RuntimeError("Source, environment, protocol, adapter or native configuration changed")
        self.state = saved["runtime"]
        self.state["cumulative_segment_seconds"] += saved["segment_elapsed_seconds"]
        device = self.manager.scene.gaussians._xyz.device
        restore_gaussians(self.manager.scene.gaussians, saved["gaussians"], self.manager.args.opt, device)
        scene = self.manager.scene
        for name, loader_saved in saved["loaders"].items():
            iterator = getattr(scene, name).load_state_dict(loader_saved)
            setattr(scene, name + "_iter", iterator)
        scene.regset.clear()
        for clip in self.state["clips"]:
            clip_path = Path(clip["path"])
            clip_path.resolve().relative_to(self.root)
            if sha256(clip_path) != clip["sha256"]:
                raise RuntimeError("Generated clip checksum mismatch")
            values = torch.load(clip_path, map_location="cpu", weights_only=False)
            if values["source_sha256"] != self.provenance["source_sha256"] or values["protocol_sha256"] != self.provenance["protocol_sha256"]:
                raise RuntimeError("Generated clip provenance mismatch")
            scene.regset.data.extend(values["data"])
        scene.regset.load_state_dict(saved["regset"])
        self.manager.ema_loss_for_log = saved["ema_loss_for_log"]
        self.manager.ema_Ll1depth_for_log = saved["ema_Ll1depth_for_log"]
        self.max_observed_clip = max([self.options.estimated_clip_seconds] + self.state["completed_clip_seconds"])
        restore_rng(saved["rng"])
        self.segment_origin = self.state["iteration"]
        return True

    def should_stop(self, upcoming_seconds=0.0):
        elapsed = time.monotonic() - self.started
        return (self.stop_requested or elapsed >= self.options.max_seconds or
                elapsed + upcoming_seconds + self.options.checkpoint_margin_seconds >= self.options.hard_stop_seconds)

    def stop(self, reason):
        self.save(reason)
        self.status("SEGMENT_COMPLETE", reason=reason)
        raise SegmentComplete(reason)

    def iteration_boundary(self, iteration, observed=None):
        if observed is not None:
            # Read detached scalars after the native update. Do not recompute
            # losses, change gradients, or draw from any model RNG. A crash may
            # leave an uncommitted tail; aggregation uses the final checkpoint
            # and the latest occurrence of each absolute iteration.
            if self.scalar_stream is None:
                folder = self.root / "training_logs"
                folder.mkdir(parents=True, exist_ok=True)
                self.scalar_stream = (folder / f"segment_{time.time_ns()}_{os.getpid()}.jsonl").open("x", buffering=65536)
            scalar = lambda v: float(v.detach().item()) if torch.is_tensor(v) else float(v)
            total = scalar(observed.get("total_loss", observed["loss"]))
            active = (self.manager.args.repair and iteration > self.manager.args.start_diffusion_iter
                      and iteration < self.manager.args.diffusion_until)
            generated = scalar(observed["reg_loss"]) if active and "reg_loss" in observed else None
            weight = scalar(observed["reg_weight"]) if active and "reg_weight" in observed else 0.0
            row = {"iteration": iteration, "native_total_loss": total,
                   "native_ema_loss": float(self.manager.ema_loss_for_log),
                   "generated_loss": generated, "generated_weight": weight,
                   "real_loss_derived_from_total": total-weight*generated if generated is not None else total,
                   "train_image": observed.get("viewpoint", {}).get("image_name"),
                   "gaussian_count": len(self.manager.scene.gaussians._xyz),
                   "learning_rates": [{"name":g.get("name"),"lr":g["lr"]}
                                      for g in self.manager.scene.gaussians.optimizer.param_groups]}
            self.scalar_stream.write(json.dumps(row, allow_nan=False)+"\n")
        now = time.monotonic()
        self.state["training_elapsed_seconds"] += now - self.last_training_boundary
        self.last_training_boundary = now
        assert iteration == self.state["iteration"] + 1, "Absolute iteration discontinuity"
        self.state["iteration"] = iteration
        # Native train.py performs backward but no optimizer step at final iter.
        if iteration < self.manager.args.iterations:
            self.state["optimizer_updates"] += 1
        if iteration % 100 == 0:
            self.status("RUNNING")
        artificial = self.options.stop_after_updates and iteration - self.segment_origin >= self.options.stop_after_updates
        if self.should_stop() or artificial:
            self.stop("bounded_training_endpoint" if not artificial else "explicit_continuation_test_endpoint")

    def generation_pose(self, outpaint, iteration):
        generation = self.state["generation"]
        assert generation["round"] == iteration
        if generation.get("random_pose") is None:
            generation["random_pose"] = outpaint.generate_360_degree_poses(iteration)
        return generation["random_pose"]

    def remaining_clips(self, starts, overlaps):
        begin = self.state["generation"]["next_clip"]
        self.state["generation"]["total_clips"] = len(starts)
        return list(zip(starts, overlaps))[begin:]

    def before_clip(self, start_index):
        estimate = self.max_observed_clip * self.options.clip_safety_factor
        if self.should_stop(estimate):
            self.stop("insufficient_safe_time_for_next_complete_clip")
        self.last_regset_size = len(self.manager.scene.regset)
        self.clip_started = time.monotonic()
        self.status("GENERATING", start_index=int(start_index), reserved_clip_seconds=estimate)

    def clip_boundary(self, start_index):
        generation = self.state["generation"]
        cursor = generation["next_clip"]
        data = self.manager.scene.regset.data[self.last_regset_size:]
        duration = time.monotonic() - self.clip_started
        destination = self.root / "generated_clips" / f"round_{generation['round']:02d}" / f"clip_{cursor:03d}.pt"
        if destination.exists():
            # A prior process may have died after this atomic clip save but before
            # checkpoint publication. Never overwrite it; retain as orphan evidence.
            destination = destination.with_name(destination.stem + f"_retry_{self.state['checkpoint_serial']:06d}" + destination.suffix)
            if destination.exists():
                raise RuntimeError("Unresolved generated clip retry collision")
        record = atomic_torch(destination, {
            "data": tree_to(data, "cpu"), "round": generation["round"],
            "clip_index": cursor, "start_index": int(start_index),
            "parent_model_checkpoint": generation["parent_model_checkpoint"],
            "source_sha256": self.provenance["source_sha256"],
            "protocol_sha256": self.provenance["protocol_sha256"],
            "generation_seconds": duration})
        self.state["clips"].append(record)
        generation["next_clip"] += 1
        self.state["completed_clip_seconds"].append(duration)
        self.max_observed_clip = max(self.max_observed_clip, duration)
        self.save("complete_generated_clip")
        if self.should_stop():
            self.status("SEGMENT_COMPLETE", reason="bounded_generation_endpoint")
            raise SegmentComplete("bounded_generation_endpoint")

    def generate(self):
        outpaint = self.native.OutpaintSparse(self.manager.extrapolator, self.manager.scene, self.manager.args)
        outpaint.run = types.MethodType(self.generation_method, outpaint)
        outpaint._p4_generation_pose = lambda iteration: self.generation_pose(outpaint, iteration)
        outpaint._p4_remaining_clips = self.remaining_clips
        outpaint._p4_before_clip = self.before_clip
        outpaint._p4_clip_boundary = self.clip_boundary
        outpaint.run(self.state["generation"]["round"])

    def run(self):
        args = self.manager.args
        if self.latest is None and self.state["iteration"] == 0:
            initial = self.save("initial_model_before_updates")
            atomic_json(self.root / "initial_model.json", {"checkpoint":initial,
                        "scope":"Verify paired Gaussian initialization separately from each method's RNG stream"})
        if args.repair:
            schedule = [0] + list(range(args.start_diffusion_iter, args.diffusion_until + 1, args.diffusion_every))
            assert len(schedule) > 1 and schedule == sorted(set(schedule))
            assert args.diffusion_until <= args.iterations, "Unsupported extended generation schedule"
        else:
            schedule = [0, args.iterations]
        self.status("RUNNING", resumed=bool(self.latest), native_sample_steps=schedule)
        while self.state["schedule_index"] < len(schedule) - 1:
            index = self.state["schedule_index"]
            end = min(schedule[index + 1], args.iterations)
            if self.state["phase"] == "training":
                if self.should_stop():
                    self.stop("bounded_stage_start")
                self.last_training_boundary = time.monotonic()
                self.manager.train(self.state["iteration"], end)
                if end >= args.iterations:
                    self.manager.scene.save(end)  # native run_with_repair repeats save here
                    self.state["schedule_index"] += 1
                    break
                self.manager.scene.regset.clear()
                self.state["clips"] = []
                self.state["phase"] = "generation"
                self.state["generation"] = {"round": index, "next_clip": 0, "random_pose": None,
                                            "parent_model_checkpoint": None}
                parent = self.save("generation_parent_model")
                self.state["generation"]["parent_model_checkpoint"] = parent
            if self.state["phase"] == "generation":
                if self.state["generation"]["parent_model_checkpoint"] is None:
                    self.state["generation"]["parent_model_checkpoint"] = self.latest
                self.generate()
                self.state["phase"] = "training"
                self.state["generation"] = None
                self.state["schedule_index"] += 1
                self.save("generation_round_complete")
        if self.state["iteration"] < args.iterations:
            self.state["phase"] = "training"
            self.last_training_boundary = time.monotonic()
            self.manager.train(self.state["iteration"], args.iterations)
        assert self.state["iteration"] == args.iterations
        self.state["phase"] = "complete"
        self.save("complete")
        pointcloud = self.root / "native_model" / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
        atomic_json(self.root / "selected_model.json", {
            "status": "COMPLETE", "selection": "predeclared final native iteration; no score-based model selection",
            "pointcloud": str(pointcloud), "pointcloud_sha256": sha256(pointcloud),
            "iteration": args.iterations, "optimizer_updates": self.state["optimizer_updates"],
            "active_sh_degree": self.manager.scene.gaussians.active_sh_degree,
            "white_background": args.model.white_background,
            "train_test_exp": args.model.train_test_exp,
            "diagnostic": self.provenance.get("diagnostic", False),
            "training_elapsed_seconds": self.state["training_elapsed_seconds"],
            "generation_elapsed_seconds": sum(self.state["completed_clip_seconds"]),
            "source_sha256": self.provenance["source_sha256"],
            "protocol_sha256": self.provenance["protocol_sha256"],
            "parent_recovery_checkpoint": self.latest})
        self.status("COMPLETE", native_final_iteration=args.iterations,
                    segment_seconds=time.monotonic() - self.started)


def main():
    # Acquisition is a CPU stage. A missing local model must fail instead of
    # silently downloading while an expensive GPU allocation waits.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    os.environ["TORCH_HOME"] = str(Path(__file__).resolve().parents[3] / ".cache/torch")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config-json", type=Path, required=True, help="JSON list of native CLI args, or object with argv list")
    parser.add_argument("--protocol-json", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    parser.add_argument("--adapter-module", default=None, help="Module exposing configure(native,args)")
    parser.add_argument("--python-path", action="append", default=[])
    parser.add_argument("--max-seconds", type=float, default=1200)
    parser.add_argument("--hard-stop-seconds", type=float, default=1680)
    parser.add_argument("--checkpoint-margin-seconds", type=float, default=120)
    parser.add_argument("--estimated-clip-seconds", type=float, default=0,
                        help="Required measured whole-clip runtime before reconstruction with repair")
    parser.add_argument("--clip-safety-factor", type=float, default=1.3)
    parser.add_argument("--stop-after-updates", type=int, default=0, help="GPU continuation regression only")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    started = time.monotonic()
    if not (0 < options.max_seconds < options.hard_stop_seconds <= 1680):
        raise ValueError("Segments require 0 < useful bound < hard bound <= 1680 seconds")
    if options.checkpoint_margin_seconds <= 0 or options.clip_safety_factor < 1:
        raise ValueError("Exit margin and clip safety factor must be conservative")
    if not options._worker:
        # The parent owns the absolute wall-clock limit even if a CUDA call hangs
        # or a whole clip outlasts its measured reserve. Kill only our child; the
        # last atomically published checkpoint stays valid. A forced stop needs
        # attention (124), not an unbounded automatic retry loop.
        command = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:] + ["--_worker"]
        process = subprocess.Popen(command)
        previous_handlers = {}
        def forward_signal(signum, frame):
            if process.poll() is None:
                try:
                    process.send_signal(signum)
                except ProcessLookupError:
                    pass
        for sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, "SIGUSR1", signal.SIGTERM)):
            if sig not in previous_handlers:
                previous_handlers[sig] = signal.signal(sig, forward_signal)
        try:
            return process.wait(timeout=options.hard_stop_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)
            atomic_json(options.output_run.resolve() / "supervisor_status.json", {
                "status": "FAILED_HARD_WALLTIME", "exit_code": 124,
                "hard_stop_seconds": options.hard_stop_seconds,
                "recovery": "Use the latest atomic checkpoint after inspecting the overrun; automatic retries must pause."})
            return 124
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    source = options.source_root.resolve()
    if (source / "Reconstruction/train.py").is_file():
        source = source / "Reconstruction"
    options.output_run = options.output_run.resolve()
    options.output_run.mkdir(parents=True, exist_ok=True)
    # POSIX advisory lock is released by the OS even after a forced job kill.
    # This runner is for the authorized Linux HPC, not local GPU execution.
    import fcntl
    run_lock = (options.output_run / "runtime.lock").open("a+")
    try:
        fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        run_lock.close()
        raise RuntimeError("Another runtime process owns this output directory") from error
    config_path, protocol_path = options.config_json.resolve(), options.protocol_json.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    native_argv = config["argv"] if isinstance(config, dict) else config
    if not isinstance(native_argv, list) or not all(isinstance(value, str) for value in native_argv):
        raise ValueError("Native argv must be a JSON list of strings")
    if any(value in native_argv for value in ("--start_checkpoint", "-m", "--model_path")):
        raise ValueError("Runtime owns model output and checkpoint continuation options")
    for path in options.python_path:
        sys.path.insert(0, str(Path(path).resolve()))
    sys.path.insert(0, str(source))
    os.chdir(source)
    fingerprint = fingerprint_source(source)
    manifest_path = options.output_run / "source_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != fingerprint:
        raise RuntimeError("Native source manifest changed; preserve this run and use a new namespace")
    if not manifest_path.exists():
        atomic_json(manifest_path, fingerprint)
    spec = importlib.util.spec_from_file_location("p4_gsfixer_native_train", source / "train.py")
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    old_argv = sys.argv
    try:
        sys.argv = [str(source / "train.py")] + native_argv + ["-m", str(options.output_run / "native_model")]
        args = native.config_args()
    finally:
        sys.argv = old_argv
    if args.outpaint_type != "sparse":
        raise ValueError("This verified continuation path supports sparse GSFixer only")
    if args.repair and options.estimated_clip_seconds <= 0:
        raise ValueError("Measure a full official clip first; provide --estimated-clip-seconds")
    adapter_provenance = None
    if options.adapter_module:
        adapter = importlib.import_module(options.adapter_module)
        adapter_provenance = adapter.configure(native, args)
    provenance = {"source_sha256": fingerprint["sha256"], "config_sha256": sha256(config_path),
                  "protocol_sha256": sha256(protocol_path), "adapter": adapter_provenance,
                  "diagnostic": json.loads(protocol_path.read_text()).get("kind", "").startswith("DIAGNOSTIC"),
                  "runtime_source_sha256": fingerprint_source(Path(__file__).resolve().parent)["sha256"],
                  "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                  "native_argv": native_argv}
    existing = options.output_run / "provenance.json"
    if existing.exists() and json.loads(existing.read_text()) != provenance:
        raise RuntimeError("Run provenance changed before initialization")
    atomic_json(existing, provenance)
    native.safe_state(args.quiet)
    with native_loaders():
        manager = native.TrainManager(args)
    assert_preloaded_dataset(manager.scene.trainset)
    assert_preloaded_dataset(manager.scene.valset)
    runtime = Continuation(manager, native, options, provenance, started)
    runtime.restore()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: setattr(runtime, "stop_requested", True))
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, lambda signum, frame: setattr(runtime, "stop_requested", True))
    try:
        runtime.run()
    except SegmentComplete:
        return 75
    except Exception as error:
        # A failure mid-update/clip is not checkpointed as if it were valid.
        runtime.status("FAILED", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        if runtime.scalar_stream is not None:
            runtime.scalar_stream.close()
        if manager.tb_writer is not None:
            manager.tb_writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
