"""Executable Scale399 cache/features/selection stages, without any submission.

Heavy entry points require an exact-spec execution authorization and a Slurm
allocation. Preparation functions only inspect manifests. The legacy frozen
sampler, descriptor, ranking target and Frame head are reused without a new
quality definition or a DP calibration.

Training spec: project_root, output, endpoint, training_protocol, training_seed,
source_files, preprocessing(pointer), train_scenes, validation_scenes, entries.
Each entry binds scene/view/parent_iteration/subset/plan(pointer)/parent(pointer),
samples_root and source_pair. Exactly one deterministic existing path is used
per scene/view/parent stage. train_scenes + validation_scenes are the 112 repair
training scenes, never the 28 locked test scenes. A dino block binds code path,
code_files pointers, and weights pointer when features are requested.

Reference selection spec adds reference_spec(pointer), reference_complete
(pointer), output, dino, preprocessing, source_files, methods. methods maps
Random_Frame/QSS_Frame to independent output folders; scorer(pointer) is needed
only for QSS. Reference inference sees sparse training references, no target GT.

Preferred DAG: export-reference(1 GPU, no scorer dependency) creates bundle index
once. select-bundles(CPU) spec binds bundle_index(pointer), method, output and
scorer(pointer, QSS only). Random therefore starts before the scorer is ready.
train-scorer(CPU) spec binds features_complete(pointer), train_scenes,
validation_scenes, seed, output and optional offline ablation. Both CPU actions
still need exact-spec authorization and an allocated CPU job. No GPU is touched.
"""
from __future__ import annotations
import copy
import csv
import gc
import importlib
import io
import json
import os
import signal
import subprocess
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from scale399_qss import (POLICY, MODES, read, checked, pointer, digest, canonical_hash,
    cache_key, cache_lease, atomic_json, exact_candidates, build_features,
    select_bundle, train_frame, require_execution)


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        stream.write(value); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def qualified_pair(entry):
    return f"{entry['scene']}__v{entry['view']}__s{entry['parent_iteration']}__{entry['source_pair'].split('__')[-1]}"


def choose_training_entries(preparations, train_scenes, validation_scenes, *, require_complete=True):
    """Choose paths from actual admission receipts, not invented eight-path grids.

    preparation item: scene, view, samples_root, pairs=[{plan,parent,...}].
    It must contain every stage. This deterministic choice never reads metrics.
    """
    if set(train_scenes) & set(validation_scenes):
        raise ValueError("Training/validation scenes overlap")
    allowed = set(train_scenes) | set(validation_scenes)
    entries = []
    for item in preparations:
        scene, view = item["scene"], item["view"]
        if scene not in allowed or view not in (3, 6, 9):
            raise ValueError("Scorer candidate preparation outside admitted split")
        for stage in (7000, 17000, 27000):
            choices = []
            for record in item["pairs"]:
                plan = read(checked(record["plan"]))
                if plan["parent_iteration"] == stage:
                    validate_training_plan(plan, scene, stage)
                    checked(record["parent"])
                    choices.append((plan["pair"], record))
            choices.sort(key=lambda p: p[0])
            if not choices: raise ValueError(f"Missing scorer candidates: {scene}/v{view}/{stage}")
            index = int(canonical_hash(["scale399-qss", scene, view, stage]), 16) % len(choices)
            source_pair, record = choices[index]
            data = Path(item["samples_root"]) / "data" / source_pair
            entries.append(dict(scene=scene, view=view, parent_iteration=stage,
                subset="train" if scene in train_scenes else "validation", source_pair=source_pair,
                samples_root=item["samples_root"], plan=record["plan"], parent=record["parent"],
                input_receipts={m: pointer(data / m / "complete.json") for m in MODES},
                control=pointer(data / "normal/control.pt")))
    expected = ({(s, v, i) for s in allowed for v in (3, 6, 9) for i in (7000, 17000, 27000)}
                if require_complete else {(p["scene"],p["view"],i) for p in preparations for i in (7000,17000,27000)})
    actual = [(e["scene"], e["view"], e["parent_iteration"]) for e in entries]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Scorer data must have exactly one path per scene/view/stage")
    return sorted(entries, key=lambda e: (e["scene"], e["view"], e["parent_iteration"]))


def validate_training_plan(plan, scene, stage):
    if plan["role"] != "train" or plan["scene"] != scene or plan["parent_iteration"] != stage:
        raise ValueError("Scorer labels may only use admitted repair-training scenes")
    modes = plan["modes"]
    if set(modes) != set(MODES) or any(len(modes[m]) != 49 for m in MODES):
        raise ValueError("Malformed three-mode training camera plan")
    if any(f["source_split"] != "train" for mode in MODES for f in modes[mode]):
        raise ValueError("Even context-only training candidates must not use locked evaluation images")
    mapping = exact_candidates([f["camera_id"] for f in modes["normal"]],
                               {m: [f["camera_id"] for f in modes[m]] for m in MODES})
    for t, row in enumerate(mapping):
        anchor = modes["normal"][t]
        for mode, i in row.items():
            f = modes[mode][i]
            if f["source_split"] != "train" or f["camera"] != anchor["camera"] or f["rgb"] != anchor["rgb"]:
                raise ValueError("Candidate alignment substitutes another physical camera/GT")
    return mapping


def aggregate_features(completions, output, train_scenes, validation_scenes):
    """CPU join of independently produced scene/view/stage feature shards."""
    if set(train_scenes) & set(validation_scenes): raise ValueError("Scorer split leakage")
    features, keys, adapters = [], [], []
    for ptr in completions:
        done = read(checked(ptr))
        if done["status"] != "PASS" or done["GT_in_features"]:
            raise ValueError("Incomplete or GT-contaminated features")
        if set(done["train_scenes"]) != set(train_scenes) or set(done["validation_scenes"]) != set(validation_scenes):
            raise ValueError("Scorer feature shard uses another split")
        if len(done["features"]) != len(done["entries"]): raise ValueError("Missing feature shard rows")
        for feature, entry in zip(done["features"], done["entries"]):
            checked(feature)
            keys.append((entry["scene"], entry["view"], entry["parent_iteration"]))
            features.append(feature)
        adapters.append(done["adapter"])
    expected = {(s, v, stage) for s in list(train_scenes)+list(validation_scenes)
                for v in (3,6,9) for stage in (7000,17000,27000)}
    if set(keys) != expected or len(keys) != len(expected): raise ValueError("Scorer feature coverage incomplete or duplicated")
    if not adapters or any(p != adapters[0] for p in adapters): raise ValueError("Feature shards used different repairers")
    result = dict(status="PASS", features=features, adapter=adapters[0], train_scenes=train_scenes,
                  validation_scenes=validation_scenes, sources=completions, GT_in_features=False)
    atomic_json(output,result)
    return result


def verify_sources(spec):
    for ptr in spec["source_files"].values(): checked(ptr)
    checked(spec["preprocessing"])


def training_identity(spec, entry, endpoint, plan, mode):
    refs = [plan["modes"]["normal"][i]["rgb"] for i in (0,48)]
    value = dict(scene=entry["scene"], view=entry["view"], parent_sha256=entry["parent"]["sha256"],
        adapter_sha256=endpoint["adapter"]["sha256"], camera_manifest_sha256=entry["plan"]["sha256"],
        references_sha256=canonical_hash(refs), seed=43, sampling_steps=50, mode=mode,
        preprocessing_sha256=spec["preprocessing"]["sha256"], resolution=[480,720], frames=49,
        repair_updates=1000, reference_trajectory_sha256=entry["parent"]["sha256"])
    cache_key(value)
    return value


def training_request(spec):
    return dict(endpoint=spec["endpoint"], protocol=spec["training_protocol"], entries=spec["entries"],
                preprocessing=spec["preprocessing"], source_files=spec["source_files"])


def configure(spec, gpu=True):
    verify_sources(spec)
    sys.path.insert(0, spec["project_root"])
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure as original
    original()
    import torch
    if gpu and (torch.cuda.device_count() != 1 or "A800" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("This stage requires one allocated A800")
    torch.set_num_threads(4)


def make_dino(spec):
    """Original feature extraction with explicitly bound code and original weights."""
    import qss_prepare
    from qss_model import DinoFeatures
    dino = spec["dino"]
    code = Path(dino["code"]).resolve()
    if not dino["code_files"]: raise ValueError("Unpinned DINO source tree")
    for ptr in dino["code_files"]:
        if not checked(ptr).resolve().is_relative_to(code): raise ValueError("DINO source outside pinned tree")
    weight = checked(dino["weights"])
    if weight.name != "dinov2_vitb14_pretrain.pth": raise ValueError("Wrong DINO backbone weights")
    qss_prepare.DINO_CODE = code
    extractor = DinoFeatures(weight.parent)
    if any(p.requires_grad for p in extractor.model.parameters()): raise ValueError("DINO backbone unfrozen")
    return extractor


def training_setup(spec):
    """Bind the original inference module to new W0 and actual prepared inputs."""
    from scale399_reconstruction import verify_endpoint
    endpoint = verify_endpoint(spec)
    protocol_path = checked(spec["training_protocol"])
    if read(protocol_path)["updates_per_model"] != 1000:
        raise ValueError("Frozen inference must read the exact 1000-step training protocol")
    root = Path(spec["output"]) / "candidates"
    request = training_request(spec)
    if (root / "prepared.json").exists() and read(root / "prepared.json")["request"] != request:
        raise ValueError("Candidate namespace belongs to another frozen run")
    seen = set(); folders = {}; tasks = []
    allowed = set(spec["train_scenes"]) | set(spec["validation_scenes"])
    if set(spec["train_scenes"]) & set(spec["validation_scenes"]): raise ValueError("Scene leakage")
    for entry in spec["entries"]:
        if entry["scene"] not in allowed or entry["view"] not in (3, 6, 9): raise ValueError("Invalid scorer entry")
        expected = "train" if entry["scene"] in spec["train_scenes"] else "validation"
        if entry["subset"] != expected: raise ValueError("Wrong scorer subset")
        plan = read(checked(entry["plan"]))
        validate_training_plan(plan, entry["scene"], entry["parent_iteration"])
        checked(entry["parent"])
        checked(entry["control"])
        pair = qualified_pair(entry)
        if pair in seen: raise ValueError("Scorer output collision")
        seen.add(pair)
        folders[pair] = Path(entry["samples_root"]) / "data" / entry["source_pair"]
        modified = dict(plan, pair=pair)
        atomic_json(root / "planning/pairs" / (pair + ".json"), modified)
        for mode in MODES:
            input_receipt = checked(entry["input_receipts"][mode])
            if input_receipt.resolve() != (folders[pair] / mode / "complete.json").resolve():
                raise ValueError("Input receipt outside the admitted preparation namespace")
            receipt = read(input_receipt)
            if receipt["status"] != "PASS" or receipt["role"] != "train" or receipt["test_access"]:
                raise ValueError("Training conditioning is incomplete or reads locked test")
            refs = [plan["modes"][mode][i]["camera_id"] for i in (0,48)]
            if len(receipt["reference_ids"]) != 2 or receipt["reference_ids"] != refs:
                raise ValueError("Training conditioning references do not match actual mode endpoints")
            checked(receipt["condition"])
            tasks.append(dict(pair=pair, model="W0", mode=mode, seed=43, task=pair + "__W0__" + mode + "__s43"))
    atomic_bytes(root / "protocol.json", protocol_path.read_bytes())
    atomic_json(root / "training/W0/endpoint_1000.json", endpoint)
    atomic_json(root / "planning/inference.json", tasks)
    atomic_json(root / "prepared.json", dict(status="PASS", request=request))
    common = importlib.import_module("scripts.consistency_gs_scale_20261025.common")
    inference = importlib.import_module("scripts.consistency_gs_scale_20261025.inference")
    for name, module in (("inference", inference), ("inference_common", common)):
        if Path(module.__file__).resolve() != checked(spec["source_files"][name]).resolve():
            raise ValueError("Loaded sampler source is not the pinned source")
        module.RUN = root
        module.GROUPS = {"W0": (0., spec["training_seed"])}
        module.folder = lambda pair, mode: folders[pair] / mode
    return inference, root, endpoint, tasks


def candidate_training(spec):
    import torch
    from allocation import remaining_seconds
    inference, root, endpoint, tasks = training_setup(spec)
    records = []
    with cache_lease(root):
        for task in tasks:
            gate = root / "generation" / task["task"] / "complete.json"
            atomic_json(root / "progress.json", dict(stage="CANDIDATE_GENERATION", done=len(records), total=len(tasks), task=task))
            if not gate.exists():
                remain = remaining_seconds()
                if remain < 900: return 75
                os.environ.update(TEACHGS_SOFT_SECONDS=str(remain-360), TEACHGS_HARD_SECONDS=str(remain-120))
                code = inference.run(task["task"])
                if code: return code
            done = read(gate)
            if done["status"] != "PASS" or done["steps"] != 50 or done["seed"] != 43:
                raise ValueError("Incomplete frozen sampler result")
            if done["identity"]["adapter"] != endpoint["adapter"] or done["identity"]["task"] != task:
                raise ValueError("Candidate result from another model/task")
            saved = torch.load(checked(done["cache"]), map_location="cpu", weights_only=False)
            plan = read(root / "planning/pairs" / (task["pair"] + ".json"))
            if saved["camera_ids"] != [f["camera_id"] for f in plan["modes"][task["mode"]]]:
                raise ValueError("Generated training cameras do not match original physical IDs")
            if list(saved["rgb_uint8"].shape) != [49, 480, 720, 3] or saved["rgb_uint8"].dtype != torch.uint8:
                raise ValueError("Frozen sampler output representation changed")
            entry = next(e for e in spec["entries"] if qualified_pair(e) == task["pair"])
            identity = training_identity(spec, entry, endpoint, read(checked(entry["plan"])), task["mode"])
            side = gate.parent / "scale399_candidate.json"
            record = dict(status="PASS", identity=identity, cache_key=cache_key(identity), cache=done["cache"],
                          complete=pointer(gate), input_receipt=entry["input_receipts"][task["mode"]],
                          parent=entry["parent"], control=entry["control"])
            if side.exists() and read(side) != record: raise ValueError("Candidate extended provenance changed")
            atomic_json(side, record)
            records.append(pointer(gate)); del saved
        atomic_json(root / "complete.json", dict(status="PASS", records=records, videos=len(records),
                    adapter=endpoint["adapter"], repair_updates=1000, generation_updates=0))
    return 0


def training_features(spec):
    import torch
    from allocation import remaining_seconds
    from qss_features import photo, blur_energy, cameras_of
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch
    _, root, endpoint, tasks = training_setup(spec)
    cache = read(root / "complete.json")
    if cache["status"] != "PASS" or cache["videos"] != len(tasks): raise ValueError("Missing candidates")
    extractor = make_dino(spec); records = []
    out = Path(spec["output"]) / "features"
    with cache_lease(out):
        for entry in spec["entries"]:
            pair = qualified_pair(entry); folder = out / pair; gate = folder / "complete.json"
            request = dict(entry=entry, adapter=endpoint["adapter"], dino=spec["dino"], preprocessing=spec["preprocessing"])
            if gate.exists():
                done = read(gate)
                if done["request"] != request: raise ValueError("Feature cache protocol changed")
                checked(done["features"]); records.append(done["features"]); continue
            if remaining_seconds() < 900: return 75
            plan = read(checked(entry["plan"])); frames = plan["modes"]
            mapping = validate_training_plan(plan, entry["scene"], entry["parent_iteration"])
            sources, rgb, metrics = {}, {}, {}
            for mode in MODES:
                receipt = read(root / "generation" / (pair + "__W0__" + mode + "__s43") / "complete.json")
                side = read(root / "generation" / (pair + "__W0__" + mode + "__s43") / "scale399_candidate.json")
                expected = training_identity(spec, entry, endpoint, plan, mode)
                if side["cache"] != receipt["cache"] or side["cache_key"] != cache_key(expected):
                    raise ValueError("Scorer feature source has incomplete provenance")
                sources[mode] = receipt["cache"]
                value = torch.load(checked(receipt["cache"]), map_location="cpu", weights_only=False)
                rgb[mode] = value["rgb_uint8"].permute(0, 3, 1, 2).float()/255
                metrics[mode] = {r["index"]: r for r in read(checked(receipt["metrics"]))["rows"]}
            data = Path(entry["samples_root"]) / "data" / entry["source_pair"] / "normal"
            control = torch.load(checked(entry["control"]), map_location="cpu", weights_only=False)
            ids = [f["camera_id"] for f in frames["normal"]]
            if control["camera_ids"] != ids: raise ValueError("Defect render camera mismatch")
            references = [frames["normal"][i] for i in (0, 48)]
            refs = torch.stack([photo(f) for f in references])
            packet = build_features(extractor, rgb, control["control_rgb"], refs, cameras_of(frames["normal"]),
                mapping, entry["parent_iteration"], endpoint_reference_ids=[f["camera_id"] for f in references],
                allowed_reference_ids=read(data / "complete.json")["reference_ids"])
            labels = torch.full((49, 3, 2), float("nan")); blur = torch.zeros(49, 3); gt_blur = torch.zeros(49)
            for t, row in enumerate(mapping):
                if t in (0, 48): continue
                target = photo(frames["normal"][t]); gt_blur[t] = blur_energy(target)
                for mode, i in row.items():
                    metric = metrics[mode][i]
                    if metric["camera_id"] != ids[t]: raise ValueError("Ranking target is a nearby, not identical, camera")
                    j = MODES.index(mode)
                    labels[t, j] = torch.tensor([float((rgb[mode][i] - target).abs().mean()), metric["lpips_vgg"]])
                    blur[t, j] = blur_energy(rgb[mode][i])
            identity = dict(scene=entry["scene"], view=entry["view"], parent_sha256=entry["parent"]["sha256"],
                adapter_sha256=endpoint["adapter"]["sha256"], camera_manifest_sha256=entry["plan"]["sha256"],
                references_sha256=canonical_hash([f["rgb"] for f in references]), seed=43, sampling_steps=50,
                preprocessing_sha256=spec["preprocessing"]["sha256"], resolution=[480, 720], frames=49,
                repair_updates=1000, reference_trajectory_sha256=entry["parent"]["sha256"])
            cache_key(dict(identity, mode="normal"))
            packet.update(labels=labels, blur=blur, gt_blur=gt_blur, scene=entry["scene"], subset=entry["subset"],
                view=entry["view"], parent_iteration=entry["parent_iteration"], pair=pair, camera_ids=ids,
                sources=sources, identity=identity, GT_scope="repair training scenes; labels only")
            ptr = atomic_torch(folder / "features.pt", packet)
            atomic_json(gate, dict(status="PASS", features=ptr, request=request)); records.append(ptr)
            atomic_json(out / "progress.json", dict(done=len(records), total=len(spec["entries"]), pair=pair))
            del rgb, packet, control; gc.collect(); torch.cuda.empty_cache()
        atomic_json(out / "complete.json", dict(status="PASS", features=records, adapter=endpoint["adapter"],
                    entries=spec["entries"], train_scenes=spec["train_scenes"], validation_scenes=spec["validation_scenes"], GT_in_features=False))
    return 0


class TargetReadBarrier:
    def __init__(self, plan):
        self.active = True; self.denied = []; self.opened = []
        self.allowed = {str(Path(x["rgb"]["path"]).resolve()) for x in plan["splits"]["train_registered"]}
        self.targets = {str(Path(x["rgb"]["path"]).resolve()) for key, rows in plan["splits"].items()
                        if key != "train_registered" for x in rows} - self.allowed
        self.folders = {str(Path(p).parent) for p in self.targets}

    def hook(self, event, args):
        if not self.active or event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)): return
        path = str(Path(os.fsdecode(args[0])).resolve())
        if path in self.targets or "/real_target" in path.replace("\\", "/") or "/evaluation/" in path.replace("\\", "/"):
            self.denied.append(path); raise PermissionError("Scoring attempted to read target GT")
        if any(Path(path).is_relative_to(Path(folder)) for folder in self.folders):
            if path not in self.allowed:
                self.denied.append(path); raise PermissionError("Image is not an allowed sparse reference")
            self.opened.append(path)


def reference_selection(spec, export_only=False):
    """Extract exact historical Frame inputs from the NEW triple reference branch.

    All paths are exported once to strict cache manifests; Random and Frame use
    these same bytes/physical cameras. Frozen reference GS states are restored,
    never a Normal branch's later GS state or either selected branch's state.
    """
    import numpy as np
    import torch
    from scripts.gsfixer_reproduction_20261012.runtime.state import restore_gaussians, atomic_torch, rng_state, restore_rng
    from scale399_reconstruction import bind, load_three_mode, validate_spec, validate_camera_manifest
    reference_spec = read(checked(spec["reference_spec"]))
    if reference_spec["method"] != "Reference_ThreeMode": raise ValueError("Wrong candidate trajectory")
    completion = read(checked(spec["reference_complete"]))
    counts = validate_spec(reference_spec)
    if completion["status"] != "PASS" or completion["iteration"] != 27000 or completion["mode_videos"] != 3*sum(counts):
        raise ValueError("Candidate reference trajectory incomplete")
    camera_manifest = validate_camera_manifest(read(checked(completion["camera_manifest"])),reference_spec)
    if len(completion["records"]) != 3*sum(counts): raise ValueError("Missing reference source receipts")
    pinned_receipts = {str(checked(p).resolve()) for p in completion["records"]}
    if len(pinned_receipts) != len(completion["records"]): raise ValueError("Duplicated reference source receipts")
    modules, reference_out, _ = bind(reference_spec)
    plan = read(reference_out / "native/planning/scenes.json")[reference_spec["scene"]]
    barrier = TargetReadBarrier(plan); sys.addaudithook(barrier.hook)
    out = Path(spec["output"])
    methods = {} if export_only else spec["methods"]
    request = {k: spec[k] for k in ("reference_spec", "reference_complete", "dino", "preprocessing", "source_files")}
    request["methods"] = methods
    request["export_only"] = export_only
    request["scorer"] = spec.get("scorer")
    if set(methods) - {"Random_Frame", "QSS_Frame"} or (not methods and not export_only):
        raise ValueError("Unsupported selected reconstruction branch")
    try:
        with cache_lease(out):
            if (out / "prepared.json").exists() and read(out / "prepared.json")["request"] != request:
                raise ValueError("Partial reference features belong to another protocol")
            atomic_json(out / "prepared.json", dict(status="PASS", request=request))
            if (out / "complete.json").exists():
                result = read(out / "complete.json")
                if result["request"] != request: raise ValueError("Reference feature namespace changed")
                for ptr in result["selections"]: checked(ptr)
                return 0
            safe = copy.deepcopy(plan)
            safe["splits"] = {"train_registered": safe["splits"]["train_registered"], "validation": [], "test": []}
            native, args = modules["worker"].native_module(safe, out / "scoring_runtime")
            manager = object.__new__(native.TrainManager); manager.args = args; manager.extrapolator = None
            manager.scene = modules["scene"].Scene(args, safe, out / "scoring_runtime")
            manager.init_constants(); manager.init_ema_log()
            triple = load_three_mode(reference_spec, reference_out / "native")
            source = reference_out / "native/cases" / (reference_spec["scene"] + "__" + reference_spec["group"])
            parents = [read(p) for p in (source / "milestones").glob("*.json")]
            # Native endpoint cameras are interpolated and may use a shared K;
            # do not pretend their geometry hash is the real reference's ID.
            # The exact reference is established from the sparse image actually
            # opened by the unchanged native get_ref_views implementation.
            id_by_file = {str(Path(row["rgb"]["path"]).resolve()): row["camera_id"] for row in safe["splits"]["train_registered"]}
            allowed_ids = list(id_by_file.values())
            reference_ptrs = [row["rgb"] for row in safe["splits"]["train_registered"]]
            for ptr in reference_ptrs: checked(ptr)
            extractor = make_dino(spec) if export_only or "QSS_Frame" in methods else None
            bundles = []; selected = {method: [] for method in methods}
            adapter = read(checked(reference_spec["endpoint"]))["adapter"]
            for rnd, count in enumerate(counts):
                folders = [source / "mode_clips" / f"r{rnd}_c{ci}" for ci in range(count)]
                shas = {read(f / "normal.json")["identity"]["parent"] for f in folders}
                if len(shas) != 1: raise ValueError("Paths in a repair round use different parent states")
                matches = [p for p in parents if p["sha256"] == next(iter(shas))]
                if not matches: raise ValueError("Frozen reference GS checkpoint is missing")
                parent = matches[0]
                state = torch.load(checked(parent), map_location="cpu", weights_only=False)
                restore_gaussians(manager.scene.gaussians, state["gaussians"], args.opt, "cuda"); del state
                before = rng_state(); endpoint_reads = []
                original_refs = native.OutpaintSparse.get_ref_views
                def observed_refs(instance, *args, **kwargs):
                    start = len(barrier.opened)
                    result = original_refs(instance, *args, **kwargs)
                    files = list(dict.fromkeys(barrier.opened[start:]))
                    if len(files) != len(result[0]) or any(p not in id_by_file for p in files):
                        raise ValueError("Cannot prove actual sparse reference inputs")
                    endpoint_reads.extend(id_by_file[p] for p in files)
                    return result
                native.OutpaintSparse.get_ref_views = observed_refs
                try: records = triple["generation"].native_clips(manager, native, safe, rnd)
                finally:
                    native.OutpaintSparse.get_ref_views = original_refs
                    restore_rng(before)
                if len(records) != count: raise ValueError("Actual interpolation path count changed")
                if len(endpoint_reads) != 2*count: raise ValueError("Reference count changed")
                for ci, (normal, ref0, ref1) in enumerate(records):
                    folder = folders[ci]; export = out / "bundles" / f"r{rnd}_c{ci}"
                    views = triple["policy"].mode_views(normal)
                    maps = {m: [triple["policy"].camera_id(c) for c in views[m]] for m in MODES}
                    if maps != camera_manifest["rounds"][rnd]["mode_camera_ids"][ci]:
                        raise ValueError("Reference candidate cameras differ from the admitted manifest")
                    mapping = exact_candidates(maps["normal"], maps)
                    endpoint_ids = endpoint_reads[2*ci:2*ci+2]
                    if not set(endpoint_ids) <= set(allowed_ids): raise ValueError("Video endpoints are not allowed sparse real references")
                    cameras = [dict(K=np.asarray(c.K).tolist(), w2c=np.asarray(c.w2c).tolist()) for c in normal]
                    base = dict(scene=reference_spec["scene"], view=reference_spec["view"], parent_sha256=parent["sha256"],
                        adapter_sha256=adapter["sha256"], camera_manifest_sha256=canonical_hash(dict(maps=maps, cameras=cameras)),
                        references_sha256=canonical_hash(reference_ptrs), seed=43, sampling_steps=50,
                        preprocessing_sha256=spec["preprocessing"]["sha256"], resolution=[480, 720], frames=49,
                        repair_updates=1000, reference_trajectory_sha256=spec["reference_complete"]["sha256"])
                    bundle_path = export / "bundle.json"
                    if bundle_path.exists():
                        prior = read(bundle_path)
                        actual_sources = {m: read(folder / (m + ".json"))["cache"] for m in MODES}
                        if prior["identity_base"] != base or prior["sources"] != actual_sources or prior["reference_ids"] != endpoint_ids:
                            raise ValueError("Resumed reference packet has changed dependencies")
                        bundles.append(pointer(bundle_path))
                        for method, destination in methods.items():
                            select_bundle(bundle_path, Path(destination) / f"r{rnd}_c{ci}", method,
                                          scorer=spec["scorer"] if method == "QSS_Frame" else None)
                            selected[method].append(pointer(Path(destination) / f"r{rnd}_c{ci}" / "complete.json"))
                        continue
                    sources, sidecars, rgb = {}, {}, {}
                    for mode in MODES:
                        if str((folder / (mode + ".json")).resolve()) not in pinned_receipts:
                            raise ValueError("Candidate receipt was not in the completed reference trajectory")
                        receipt = read(folder / (mode + ".json")); legacy = receipt["identity"]
                        if legacy["adapter"] != adapter["sha256"] or legacy["parent"] != parent["sha256"] or legacy["seed"] != 43 or legacy["mode"] != mode:
                            raise ValueError("Historical cache substituted into a new model experiment")
                        if legacy["protocol"] != digest(reference_out / "native/protocol.json"):
                            raise ValueError("Candidate generation protocol differs from the admitted reference")
                        value = torch.load(checked(receipt["cache"]), map_location="cpu", weights_only=False)
                        if value["identity"] != legacy or value["camera_ids"] != maps[mode]: raise ValueError("Native cache identity changed")
                        if list(value["rgb"].shape) != [49, 480, 720, 3] or not torch.isfinite(value["rgb"]).all():
                            raise ValueError("Malformed reference RGB")
                        rgb[mode] = value["rgb"]; sources[mode] = receipt["cache"]
                        identity = dict(base, mode=mode); key = cache_key(identity)
                        sidepath = export / (mode + "_identity.json")
                        atomic_json(sidepath, dict(status="PASS", cache=receipt["cache"], identity=identity, cache_key=key,
                                                   camera_ids=maps[mode], legacy_receipt=pointer(folder / (mode + ".json"))))
                        sidecars[mode] = pointer(sidepath)
                    # Retain only camera objects/slots; original candidate pixels stay in source caches.
                    containers = [dict(cam_info=c, camera_id=maps["normal"][t], slot_id=triple["sampling"].slot_id(rnd, ci, t)) for t, c in enumerate(normal)]
                    rowptr = atomic_torch(export / "target_rows.pt", dict(data=containers))
                    feature = None
                    if extractor is not None:
                        renderer = native.OutpaintSparse(None, manager.scene, args)
                        with torch.no_grad(): defects = renderer.get_render_results(normal).float().cpu()
                        defects[0], defects[-1] = ref0, ref1
                        packet = build_features(extractor, {m: x.permute(0, 3, 1, 2) for m, x in rgb.items()}, defects,
                            torch.stack([ref0, ref1]), cameras, mapping, (7000, 17000, 27000)[rnd],
                            endpoint_reference_ids=endpoint_ids, allowed_reference_ids=allowed_ids)
                        packet.update(camera_ids=maps["normal"], sources=sources, identity=base, parent_iteration=(7000, 17000, 27000)[rnd])
                        feature = atomic_torch(export / "features.pt", packet)
                    atomic_json(bundle_path, dict(identity_base=base, sources=sources, candidate_receipts=sidecars,
                        target_rows=rowptr, target_camera_ids=maps["normal"], feature_packet=feature, parent=parent,
                        allowed_reference_ids=allowed_ids, reference_ids=endpoint_ids, trajectory_policy=POLICY, round=rnd, clip=ci, seed=43))
                    bundles.append(pointer(bundle_path))
                    for method, destination in methods.items():
                        select_bundle(bundle_path, Path(destination) / f"r{rnd}_c{ci}", method,
                                      scorer=spec["scorer"] if method == "QSS_Frame" else None)
                        selected[method].append(pointer(Path(destination) / f"r{rnd}_c{ci}" / "complete.json"))
                    atomic_json(out / "progress.json", dict(stage="FRAME_SELECTION", paths=len(bundles), total=sum(counts), round=rnd, clip=ci))
                    del rgb, containers; gc.collect(); torch.cuda.empty_cache()
            selections = []
            for method, destination in methods.items():
                if len(selected[method]) != sum(counts): raise ValueError("Missing selected paths")
                path = Path(destination) / "complete.json"
                atomic_json(path, dict(status="PASS", method=method, round_clip_counts=counts, records=selected[method],
                    source=spec["reference_complete"], frames=49*sum(counts), GT_used=False, policy=POLICY))
                selections.append(pointer(path))
            if barrier.denied or not set(barrier.opened) <= barrier.allowed: raise ValueError("Target GT read barrier failed")
            atomic_json(out / "complete.json", dict(status="PASS", request=request, selections=selections, bundles=bundles,
                target_GT_reads=0, sparse_reference_files=sorted(set(barrier.opened)), paths=sum(counts), round_clip_counts=counts))
        return 0
    finally:
        barrier.active = False


def select_export(spec, *, selector=None):
    """CPU-only small-head/random selection, after a shared DINO/GS export job."""
    from scripts.consistency_gs_scale_20261025.common import native_imports
    # Candidate tensors contain the original native CameraInfo named tuples.
    # Register their exact vendor modules without constructing a GPU model.
    native_imports()
    index = read(checked(spec["bundle_index"]))
    if index["status"] != "PASS" or index["target_GT_reads"] != 0:
        raise ValueError("Reference export incomplete or target GT was read")
    method = spec["method"]
    if method not in ("Random_Frame", "QSS_Frame"): raise ValueError(method)
    counts = index["round_clip_counts"]
    expected = {(r,c) for r,n in enumerate(counts) for c in range(n)}
    records, seen, csv_rows = [], set(), []
    out = Path(spec["output"])
    request = dict(bundle_index=spec["bundle_index"], method=method, scorer=spec.get("scorer"))
    with cache_lease(out):
        if (out / "prepared.json").exists() and read(out / "prepared.json")["request"] != request:
            raise ValueError("Selection namespace belongs to another scoring rule")
        atomic_json(out / "prepared.json", dict(status="PASS", request=request))
        for ptr in index["bundles"]:
            path = checked(ptr); bundle = read(path); key = (bundle["round"], bundle["clip"])
            if key in seen or key not in expected: raise ValueError("Duplicated or unexpected reference path")
            seen.add(key)
            dest = out / f"r{key[0]}_c{key[1]}"
            result = select_bundle(path, dest, method, scorer=spec.get("scorer"), device="cpu",
                                   selector=selector)
            for row in result["decisions"]:
                source = bundle["sources"][row["mode"]]
                csv_rows.append(dict(scene=bundle["identity_base"]["scene"],view=bundle["identity_base"]["view"],
                    round=key[0],parent_iteration=(7000,17000,27000)[key[0]],clip=key[1],camera_id=row["camera_id"],
                    method=method,selected_mode=row["mode"],source_frame=row["source_frame"],score=row["score"],
                    available=json.dumps(row["available"]),candidate_indices=json.dumps(row["candidate_indices"],sort_keys=True),
                    candidate_scores=json.dumps(row["all_scores"],sort_keys=True),source_path=source["path"],source_sha256=source["sha256"],
                    candidate_parent_sha256=bundle["parent"]["sha256"],selected_pixels_unchanged=True))
            records.append(pointer(dest / "complete.json"))
            atomic_json(out / "progress.json", dict(done=len(records),total=sum(counts),method=method))
            gc.collect()
        if seen != expected: raise ValueError("Reference path coverage is incomplete")
        buffer=io.StringIO(newline="")
        writer=csv.DictWriter(buffer,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
        atomic_bytes(out / "selection.csv",buffer.getvalue().encode("utf-8"))
        atomic_json(out / "complete.json", dict(status="PASS", method=method, round_clip_counts=counts,
            records=records, request=request, source=index["request"]["reference_complete"],
            frames=49*sum(counts), GT_used=False, policy=POLICY, head_device="cpu", selection_csv=pointer(out / "selection.csv")))
    return 0


def candidate_feature_envelope(spec_path, spec):
    """Release the frozen diffusion process before allocating DINO features."""
    from allocation import remaining_seconds
    from scale399_reconstruction import verify_endpoint
    verify_sources(spec)
    endpoint = verify_endpoint(spec)
    root = Path(spec["output"])
    prepared = root / "candidates/prepared.json"
    if prepared.exists() and read(prepared)["request"] != training_request(spec):
        raise ValueError("Existing candidate allocation belongs to another specification")
    for action, gate in (("candidate-training", root / "candidates/complete.json"),
                         ("feature-training", root / "features/complete.json")):
        if gate.exists():
            done = read(gate)
            if done.get("status") != "PASS" or done["adapter"] != endpoint["adapter"]:
                raise ValueError("Completed stage belongs to another repairer")
            if action == "candidate-training":
                if done["videos"] != 3*len(spec["entries"]): raise ValueError("Candidate completion coverage changed")
                for ptr in done["records"]: checked(ptr)
            else:
                if done["entries"] != spec["entries"]: raise ValueError("Feature completion coverage changed")
                for ptr in done["features"]: checked(ptr)
            continue
        remain = remaining_seconds()
        if remain < 900:
            publish_feature_resume(spec_path);return 75
        env = dict(os.environ, TEACHGS_SOFT_SECONDS=str(remain-360), TEACHGS_HARD_SECONDS=str(remain-120))
        child = subprocess.Popen([spec["python"], "-u", str(Path(__file__).resolve()), action,
                                  str(Path(spec_path).resolve())], env=env, cwd=spec["project_root"])
        handlers = {}
        for signum in (signal.SIGUSR1, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, lambda received, _: child.send_signal(received))
        try: code = child.wait()
        finally:
            for signum, handler in handlers.items(): signal.signal(signum, handler)
        if code:
            if code==75:publish_feature_resume(spec_path)
            return code
        if not gate.exists() or read(gate).get("status") != "PASS":
            raise RuntimeError("Feature stage returned without a complete receipt")
    return 0


def publish_feature_resume(spec_path):
    """Commit a small manifest of real atomic sampler/features progress.

    Original Segment checkpoint_receipt + latest pointers provide saved DDIM
    steps. Completed videos count51 (50 DDIM + decode/eval), each feature packet
    adds one. No runtime_status value is used as recoverable evidence.
    """
    spec=read(spec_path);root=Path(spec["output"]);base=root/"candidates"
    prepared=base/"prepared.json"
    if not prepared.exists():return False
    if read(prepared)["request"]!=training_request(spec):raise ValueError("Continuation candidate specification changed")
    endpoint=read(checked(spec["endpoint"]))
    records=[];progress=0
    for entry in spec["entries"]:
        pair=qualified_pair(entry)
        for mode in MODES:
            task=pair+"__W0__"+mode+"__s43";folder=base/"generation"/task
            done=folder/"complete.json";receipt=folder/"checkpoint_receipt.json"
            if done.exists():
                value=read(done)
                if value.get("status")!="PASS" or value.get("steps")!=50 or value.get("seed")!=43:
                    raise ValueError("Invalid completed candidate continuation source")
                if value["identity"]["adapter"]!=endpoint["adapter"] or value["identity"]["task"]["task"]!=task:
                    raise ValueError("Continuation candidate identity changed")
                checked(value["cache"]);checked(value["metrics"])
                records.append(dict(kind="candidate_complete",receipt=pointer(done),cache=value["cache"],metrics=value["metrics"]))
                progress+=51
            elif receipt.exists():
                value=read(receipt);latest=read(folder/"latest.json");checked(latest)
                if value.get("status")!="CHECKPOINTED" or value.get("complete_state") is not True or value["protocol_sha256"]!=digest(base/"protocol.json"):
                    raise ValueError("Sampler checkpoint is not a committed full state")
                if value["progress"]["task"]!=task or not 0<=value["progress"]["next_step"]<=50:
                    raise ValueError("Invalid persisted DDIM progress")
                artifacts=value["artifacts"]
                if len(artifacts)!=1 or artifacts[0]["sha256"]!=latest["sha256"] or artifacts[0]["bytes"]!=latest["bytes"]:
                    raise ValueError("Sampler checkpoint receipt differs from latest state")
                if not checked(latest).resolve().is_relative_to(folder.resolve()):raise ValueError("Sampler checkpoint outside its task")
                records.append(dict(kind="candidate_checkpoint",receipt=pointer(receipt),checkpoint=latest))
                progress+=value["progress"]["next_step"]
        feature=root/"features"/pair/"complete.json"
        if feature.exists():
            value=read(feature)
            if value.get("status")!="PASS" or value["request"]["entry"]!=entry or value["request"]["adapter"]!=endpoint["adapter"]:
                raise ValueError("Feature continuation belongs to another candidate")
            checked(value["features"]);records.append(dict(kind="feature_complete",receipt=pointer(feature),features=value["features"]))
            progress+=1
    if progress<=0:return False
    manifest=root/"resume_checkpoint.json"
    atomic_json(manifest,dict(status="PASS",spec_sha256=digest(spec_path),progress=progress,records=records,
        sources="original_atomic_sampler_states_and_completed_features",not_runtime_status=True))
    atomic_json(root/"resume_ready.json",dict(status="PASS",spec_sha256=digest(spec_path),progress=progress,checkpoint=pointer(manifest)))
    return True


def run(action, spec_path):
    key = "scorer_specs" if action == "train-scorer" else "feature_specs"
    require_execution(spec_path, key)
    spec = read(spec_path)
    if action == "candidate-and-feature": return candidate_feature_envelope(spec_path, spec)
    configure(spec, gpu=action not in ("train-scorer", "select-bundles"))
    if action == "candidate-training": return candidate_training(spec)
    if action == "feature-training": return training_features(spec)
    if action == "select-reference": return reference_selection(spec)
    if action == "export-reference": return reference_selection(spec, export_only=True)
    if action == "select-bundles": return select_export(spec)
    if action == "train-scorer":
        summary = read(checked(spec["features_complete"]))
        if summary["status"] != "PASS": raise ValueError("Features incomplete")
        train_frame(summary["features"], spec["output"], train_scenes=spec["train_scenes"],
            validation_scenes=spec["validation_scenes"], adapter_sha256=summary["adapter"]["sha256"],
            seed=spec["seed"], ablation=spec.get("ablation", "full"), device="cpu")
        return 0
    raise ValueError(action)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("candidate-and-feature", "candidate-training", "feature-training", "export-reference", "select-bundles", "select-reference", "train-scorer"))
    parser.add_argument("spec")
    args = parser.parse_args()
    raise SystemExit(run(args.action, args.spec))
