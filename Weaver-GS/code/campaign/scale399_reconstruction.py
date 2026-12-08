"""Manifest-driven adapters to the existing native GS optimizer, preparation only.

Runtime actions are intended for a later authorized allocation. This module
cannot submit jobs. Reference support stops immediately after the 27k repair
round; it is not a 400th formal reconstruction/evaluation.
"""
from __future__ import annotations
import ast
import copy
import gc
import importlib
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types
from scale399_qss import POLICY, MODES, read, checked, pointer, digest, atomic_json, require_execution, canonical_hash, exact_candidates

ACTIVE = None
CAMERA_POLICY = "pin_native_paths_then_freeze_exact_camera_ids_before_diffusion"


class ReferenceReady(Exception):
    pass


def validate_spec(spec):
    if spec["method"] not in ("G1_Normal", "W0_Normal", "Random_Frame", "QSS_Frame", "Reference_ThreeMode", "GSFixer_Official"):
        raise ValueError("Unsupported method")
    if spec["view"] not in (3, 6, 9) or spec["seed"] != 43:
        raise ValueError("Unfrozen sparse-view/seed configuration")
    rounds = spec["rounds"]
    if [r["iteration"] for r in rounds] != [7000, 17000, 27000]:
        raise ValueError("Repair stages changed")
    counts = []
    for row in rounds:
        ids = row.get("target_camera_ids")
        if ids is not None:
            from native_join_correspondence import duplicates
            if not ids or any(len(x) != 49 or duplicates(x) not in ([], [[15, 16]]) for x in ids):
                raise ValueError("Need admitted 49-frame native occurrence manifests")
            count = len(ids)
            if "clip_count" in row and row["clip_count"] != count: raise ValueError("Camera count differs from native budget")
        else:
            if spec["method"] in ("Random_Frame", "QSS_Frame"):
                raise ValueError("Selected branches need the completed reference's exact camera manifest")
            if spec.get("camera_manifest_policy") != CAMERA_POLICY or not spec.get("native_plan") or not spec.get("native_path_budget"):
                raise ValueError("Unresolved camera IDs require pinned native paths and exact pre-diffusion capture")
            count = row.get("clip_count", 0)
            if not isinstance(count,int) or count <= 0 or len(row.get("path_sha256", "")) != 64:
                raise ValueError("Unpinned native path budget")
        counts.append(count)
    if spec["method"] in ("Random_Frame", "QSS_Frame", "Reference_ThreeMode") and spec["trajectory_policy"] != POLICY:
        raise ValueError("Feedback protocol changed")
    if spec["method"] == "Reference_ThreeMode" and spec.get("formal_reconstruction", True):
        raise ValueError("Reference trajectory is support, not a formal 30k experiment")
    return counts


def materialize_reconstruction_spec(task, parent_preparation, endpoint, inputs):
    """CPU binding from completed data preparation; never invents camera IDs.

    task supplies task_id/scene/view/method (reference_candidates selects the
    support method automatically). inputs supplies output, project_root, python,
    p4_python, training_protocol(pointer), training_seed, manifest_sha256,
    source_files and three_mode_sources. Selected methods additionally supply
    selection_complete(pointer). Initial Normal/reference tasks bind actual
    native plan/budget; the unchanged camera builder freezes IDs before repair.
    """
    prep_path = checked(parent_preparation); preparation = read(prep_path)
    if preparation.get("status") != "PASS" or preparation["scene"] != task["scene"] or preparation["view"] != task["view"]:
        raise ValueError("Preparation belongs to another scene/view")
    if preparation.get("formal_30k_result") is not False or "7000" not in preparation["parents"]:
        raise ValueError("Missing admitted sparse 7k parent")
    checked(preparation["parents"]["7000"])
    native_root = prep_path.parent / "native_parents" / task["scene"]
    plan_ptr = pointer(native_root / "planning/scenes.json")
    plan = read(checked(plan_ptr))[task["scene"]]
    budget_ptr = pointer(native_root / "native_path_budget.json"); budget = read(checked(budget_ptr))
    if budget.get("status") != "PASS" or budget.get("derived_from_native") is not True or budget["frames_per_clip"] != 49:
        raise ValueError("Native path budget has not been admitted")
    counts = budget["round_clip_counts"]
    if len(counts) != 3 or len(plan["paths"]) != 3 or budget["pose_counts"] != [len(p) for p in plan["paths"]]:
        raise ValueError("Native path budget and frozen paths differ")
    if len(plan["splits"]["train_registered"]) != task["view"]:
        raise ValueError("Native parent uses a different sparse view")
    checked(plan["parent"]); checked(plan["ply"])
    method = "Reference_ThreeMode" if task.get("stage") == "reference_candidates" else task["method"]
    model = "G1" if method == "G1_Normal" else "W0"
    ep = read(checked(endpoint))
    if ep.get("model", model) != model: raise ValueError("Repair endpoint belongs to the wrong model")
    rounds = [dict(iteration=i,clip_count=n,path_sha256=canonical_hash(p)) for i,n,p in zip((7000,17000,27000),counts,plan["paths"])]
    spec = dict(task_id=task["task_id"], scene=task["scene"],view=task["view"],method=method,group=model,seed=43,
        endpoint=endpoint,native_reference=str(native_root),native_plan=plan_ptr,native_path_budget=budget_ptr,
        parent_preparation=parent_preparation,native_template=pointer(native_root / "planning/native_template.json"),
        native_source_freeze=pointer(native_root / "planning/source_freeze.json"),rounds=rounds,
        input_camera_names=[r["image_name"] for r in plan["splits"]["train_registered"]],
        trajectory_policy=POLICY,camera_manifest_policy=CAMERA_POLICY,formal_reconstruction=method!="Reference_ThreeMode",
        **{k:inputs[k] for k in ("output","project_root","python","p4_python","training_protocol","training_seed","manifest_sha256","source_files","three_mode_sources")})
    if method in ("Random_Frame", "QSS_Frame"):
        sel_path = checked(inputs["selection_complete"]); selection = read(sel_path)
        if selection["status"] != "PASS" or selection["method"] != method or selection["round_clip_counts"] != counts:
            raise ValueError("Selected frames are incomplete or use another protocol")
        reference = read(checked(selection["source"]))
        reference_endpoint = read(checked(reference["endpoint"]))
        if reference_endpoint["adapter"]["sha256"] != ep["adapter"]["sha256"] or reference_endpoint["checkpoint"]["sha256"] != ep["checkpoint"]["sha256"]:
            raise ValueError("Selected candidate pool belongs to another repair model")
        camera = read(checked(reference["camera_manifest"]))
        if camera["source_plan"]["sha256"] != plan_ptr["sha256"] or camera["view"] != task["view"] or camera["scene"] != task["scene"]:
            raise ValueError("Selected candidate camera plan differs from this reconstruction's plan")
        for r,row in enumerate(rounds):
            if camera["rounds"][r]["path_sha256"] != row["path_sha256"]: raise ValueError("Reference paths changed")
            row["target_camera_ids"] = camera["rounds"][r]["target_camera_ids"]
        spec.update(selection=str(sel_path.parent),selection_complete=inputs["selection_complete"],candidate_camera_manifest=reference["camera_manifest"])
    verify_endpoint(spec); validate_spec(spec)
    for ptr in list(spec["source_files"].values())+list(spec["three_mode_sources"].values()): checked(ptr)
    return spec


def transform_worker(source, counts, *, cached=False, reference=False):
    """Only endpoint validation, explicit receipt count, and generation hook vary.

    Comparison after replacing those exact nodes proves all native optimizer,
    sampling, checkpoint, and evaluation statements are retained unchanged.
    """
    tree = ast.parse(source)
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    runtime = next(n for n in run.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
    generate = next(n for n in runtime.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    allowed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and ast.unparse(node) == "saved['completed_updates'] == 960":
            node.comparators[0] = ast.Constant(1000); allowed.append("endpoint")
        elif isinstance(node, ast.Compare) and ast.unparse(node) == "len(runtime.state['completed_clip_seconds']) == 21":
            node.comparators[0] = ast.Constant(sum(counts)); allowed.append("count_assert")
        elif isinstance(node, ast.keyword) and node.arg == "clips" and isinstance(node.value, ast.Constant) and node.value.value == 21:
            node.value = ast.Constant(sum(counts)); allowed.append("count_receipt")
    if sorted(allowed) != ["count_assert", "count_receipt", "endpoint"]:
        raise ValueError("Native worker source contract changed; inspect before adapting")
    if cached:
        replacement = ast.parse("def generate(self):\n from scale399_reconstruction import replay, admit_native_paths\n admit_native_paths(self)\n replay(self)\n").body[0]
        runtime.body[runtime.body.index(generate)] = replacement
    else:
        generate.body[:0] = ast.parse("from scale399_reconstruction import admit_native_paths\nadmit_native_paths(self)").body
        if reference:
            generate.body.extend(ast.parse("from scale399_reconstruction import finish_reference\nfinish_reference(self)").body)
    ast.fix_missing_locations(tree)
    result = ast.unparse(tree)
    compile(result, "scale399_native_worker", "exec")
    # Reconstruct inverse and compare entire trees, rather than just accepting
    # a regex substitution that could touch an optimizer/loss literal.
    inverse = copy.deepcopy(tree)
    inv_run = next(n for n in inverse.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    inv_rt = next(n for n in inv_run.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
    inv_gen = next(n for n in inv_rt.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    original = ast.parse(source)
    orig_run = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    orig_rt = next(n for n in orig_run.body if isinstance(n, ast.ClassDef) and n.name == "Runtime")
    orig_gen = next(n for n in orig_rt.body if isinstance(n, ast.FunctionDef) and n.name == "generate")
    inv_rt.body[inv_rt.body.index(inv_gen)] = copy.deepcopy(orig_gen)
    for node in ast.walk(inverse):
        if isinstance(node, ast.Compare) and ast.unparse(node) == f"len(runtime.state['completed_clip_seconds']) == {sum(counts)}":
            node.comparators[0] = ast.Constant(21)
        elif isinstance(node, ast.keyword) and node.arg == "clips" and isinstance(node.value, ast.Constant) and node.value.value == sum(counts):
            node.value = ast.Constant(21)
    if ast.dump(inverse, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise ValueError("Native science changed beyond approved adapter surface")
    return result


def verify_endpoint(spec):
    endpoint = read(checked(spec["endpoint"]))
    if spec['method']=='GSFixer_Official':
        from official_ood_policy import verify_endpoint as official_endpoint
        official_endpoint(endpoint)
        if spec['group']!='G0':raise ValueError('Official pretrained branch must bypass LoRA')
        return endpoint
    if endpoint["status"] != "PASS" or endpoint["updates"] != 1000 or endpoint["optimizer_steps"] != [1000]:
        raise ValueError("Must use final 1000 global-update endpoint")
    checked(endpoint["adapter"])
    checked(endpoint["checkpoint"])
    return endpoint


def setup(spec):
    counts = validate_spec(spec)
    endpoint = verify_endpoint(spec)
    if spec.get("selection_complete"): checked(spec["selection_complete"])
    reference = Path(spec["native_reference"])
    out = Path(spec["output"])
    plan_path = reference / "planning/scenes.json"
    if spec.get("native_plan"):
        checked(spec["native_plan"])
        if digest(plan_path) != spec["native_plan"]["sha256"]: raise ValueError("Native source plan changed")
    plan = read(plan_path)[spec["scene"]]
    if spec.get("native_path_budget"):
        budget=read(checked(spec["native_path_budget"]))
        if budget["round_clip_counts"]!=counts or budget["pose_counts"]!=[len(x) for x in plan["paths"]]:
            raise ValueError("Native path count changed after admission")
    for row, path in zip(spec["rounds"],plan["paths"]):
        if row.get("path_sha256") and row["path_sha256"] != canonical_hash(path): raise ValueError("Frozen virtual path changed")
    if len(plan["splits"]["train_registered"]) != spec["view"]:
        raise ValueError("Parent sparse inputs do not match task view")
    if [x["image_name"] for x in plan["splits"]["train_registered"]] != spec["input_camera_names"]:
        raise ValueError("Input camera split mismatch")
    checked(plan["parent"]); checked(plan["ply"])
    for row in plan["splits"]["train_registered"]: checked(row["rgb"])
    plan["scale399_round_clip_counts"] = counts
    case = dict(scene=spec["scene"], model=spec["group"], task=spec["scene"] + "__" + spec["group"],
                training_seed=spec["training_seed"])
    if spec["method"] == "Reference_ThreeMode": case["arm"] = "B"
    model = dict(adapter=endpoint["adapter"], adapter_protocol=spec["training_protocol"],
                 training_seed=spec["training_seed"], source_tag=spec["method"])
    protocol = dict(scene=spec["scene"], view=spec["view"], source=spec["endpoint"], seed=43,
                    iterations=30000, clips=sum(counts), actual_round_clip_counts=counts,
                    strategy=spec["method"], selection_GT=False, pixel_modification=False,
                    candidate_protocol=spec.get("trajectory_policy"), formal_reconstruction=spec.get("formal_reconstruction", True),
                    manifest_sha256=spec["manifest_sha256"],native_plan=spec.get("native_plan"),rounds=spec["rounds"])
    gate = out / "prepared.json"
    if gate.exists() and read(gate).get("protocol") != protocol:
        raise ValueError("Output namespace already belongs to another protocol")
    # Validate everything before touching an existing destination.
    template = read(checked(spec["native_template"]))
    freeze = read(checked(spec["native_source_freeze"]))
    atomic_json(out / "native/planning/native_template.json", template)
    atomic_json(out / "native/planning/source_freeze.json", freeze)
    atomic_json(out / "native/planning/scenes.json", {spec["scene"]: plan})
    atomic_json(out / "native/planning/cases.json", [case])
    atomic_json(out / "native/planning/models.json", {spec["group"]: model})
    atomic_json(out / "native/protocol.json", protocol)
    atomic_json(gate, dict(status="PASS", protocol=protocol, source=spec["endpoint"]))
    return out, counts


def load_three_mode(spec, destination):
    """Load hash-pinned original triple reference implementation in isolation."""
    common = types.ModuleType("scale399_reference_common")
    common.RUN = destination
    common.MODES = list(MODES)
    common.read, common.write, common.sha, common.checked = read, atomic_json, digest, checked
    names = ("policy", "sampling", "generation")
    old = {n: sys.modules.get(n) for n in ("common", *names)}
    modules = {}
    try:
        sys.modules["common"] = common
        for name in names:
            source = checked(spec["three_mode_sources"][name])
            code = source.read_text(encoding="utf-8")
            if name == "generation":
                old_assert = "assert len(records)==7"
                new_assert = "assert len(records)==plan['scale399_round_clip_counts'][round_index]"
                if code.count(old_assert) != 1:
                    raise ValueError("Triple generator path-count contract changed")
                code = code.replace(old_assert, new_assert)
            module = types.ModuleType("scale399_reference_" + name)
            module.__file__ = str(source)
            exec(compile(code, str(source), "exec"), module.__dict__)
            modules[name] = module
            sys.modules[name] = module
    finally:
        for name, module in old.items():
            if module is None: sys.modules.pop(name, None)
            else: sys.modules[name] = module
    return modules


def validate_camera_manifest(value, spec):
    counts = validate_spec(spec)
    if value.get("status") != "PASS" or value["scene"] != spec["scene"] or value["view"] != spec["view"]:
        raise ValueError("Camera manifest belongs to another scene/view")
    if value["source_plan"] != spec["native_plan"] or value["round_clip_counts"] != counts:
        raise ValueError("Camera manifest was not derived from this immutable native plan")
    if len(value["rounds"]) != 3: raise ValueError("Missing camera stages")
    for rnd,(actual,declared,count) in enumerate(zip(value["rounds"],spec["rounds"],counts)):
        if actual["iteration"] != declared["iteration"] or actual["path_sha256"] != declared["path_sha256"]:
            raise ValueError("Camera trajectory changed")
        targets = actual["target_camera_ids"]
        if len(targets) != count or len(actual["mode_camera_ids"]) != count: raise ValueError("Camera path coverage changed")
        for ids,maps in zip(targets,actual["mode_camera_ids"]):
            if any(len(maps[m])!=49 for m in MODES): raise ValueError("Mode camera frame count changed")
            exact_candidates(ids,maps)
            if maps["normal"] != ids or maps["reverse"] != ids[::-1]: raise ValueError("Native mode-camera identity changed")
        if declared.get("target_camera_ids") is not None and declared["target_camera_ids"] != targets:
            raise ValueError("Selected supervision targets differ from the native target cameras")
    return value


def admit_native_paths(runtime):
    """Run the original camera builder before the first expensive repair.

    Rendering is disabled by original native_clips; only allowed sparse refs
    and camera geometry are read. All three rounds are captured at once and
    RNG is restored exactly. Actual IDs, never placeholders, become immutable.
    """
    from scripts.gsfixer_reproduction_20261012.runtime.state import rng_state, restore_rng
    from scripts.gsfixer_multimode_reconstruction_20261023.common import equal_state
    spec = ACTIVE; counts = validate_spec(spec)
    gate = runtime.root / "camera_manifest.json"
    if gate.exists():
        validate_camera_manifest(read(gate),spec)
        return
    destination = Path(spec["output"]) / "native"
    plan = read(destination / "planning/scenes.json")[spec["scene"]]
    triple = load_three_mode(spec,destination)
    rounds = []
    for rnd,count in enumerate(counts):
        before = rng_state()
        try: records = triple["generation"].native_clips(runtime.manager,runtime.native,plan,rnd)
        finally: restore_rng(before)
        if not equal_state(before,rng_state()): raise ValueError("Camera admission changed native RNG")
        if len(records) != count: raise ValueError("Actual native camera count differs from the admitted budget")
        targets,mode_maps = [],[]
        for normal,_,_ in records:
            views=triple["policy"].mode_views(normal)
            maps={m:[triple["policy"].camera_id(c) for c in views[m]] for m in MODES}
            exact_candidates(maps["normal"],maps)
            targets.append(maps["normal"]);mode_maps.append(maps)
        rounds.append(dict(iteration=(7000,17000,27000)[rnd],path_sha256=canonical_hash(plan["paths"][rnd]),
                           target_camera_ids=targets,mode_camera_ids=mode_maps))
        del records
    value=dict(status="PASS",scene=spec["scene"],view=spec["view"],round_clip_counts=counts,rounds=rounds,
        source_plan=spec["native_plan"],camera_builder=spec["three_mode_sources"],before_any_diffusion=True,
        native_rng_unchanged=True,target_GT_used=False,pixel_generation=False)
    if any(len(set(ids)) != len(ids) for rnd in rounds for ids in rnd['target_camera_ids']):
        from native_join_correspondence import POLICY as JOIN_POLICY
        value['camera_occurrence_policy'] = JOIN_POLICY
    validate_camera_manifest(value,spec)
    atomic_json(gate,value)


def finish_reference(runtime):
    if runtime.state["generation"]["round"] != 2:
        return
    counts = validate_spec(ACTIVE)
    if runtime.state["iteration"] != 27000 or len(runtime.state["completed_clip_seconds"]) != sum(counts):
        raise ValueError("Reference trajectory stopped before final complete generation")
    records = []
    cameras = validate_camera_manifest(read(runtime.root / "camera_manifest.json"),ACTIVE)
    for rnd, count in enumerate(counts):
        for ci in range(count):
            folder = runtime.root / "mode_clips" / f"r{rnd}_c{ci}"
            bundle = read(folder / "complete.json")
            if bundle["status"] != "PASS" or bundle["mode_videos"] != 3 or bundle["fusion_stats"]:
                raise ValueError("Reference source is not original triple-mode generation")
            if bundle["mode_maps"] != cameras["rounds"][rnd]["mode_camera_ids"][ci]:
                raise ValueError("Generated reference camera IDs changed after admission")
            for mode in MODES:
                receipt = read(folder / (mode + ".json"))
                checked(receipt["cache"])
                if receipt["identity"]["adapter"] != runtime.provenance["models"]["adapter"]["sha256"]:
                    raise ValueError("Reference used another repairer")
                records.append(pointer(folder / (mode + ".json")))
    ptr = runtime.save("scale399_reference_27k_generation_complete")
    atomic_json(runtime.root / "reference_complete.json", dict(status="PASS", iteration=27000,
                formal_reconstruction=False, no_30k_evaluation=True, path_bundles=sum(counts),
                mode_videos=3*sum(counts), records=records, checkpoint=ptr, policy=POLICY,
                manifest_sha256=ACTIVE["manifest_sha256"], endpoint=ACTIVE["endpoint"],
                camera_manifest=pointer(runtime.root / "camera_manifest.json")))
    raise ReferenceReady()


def replay(runtime):
    import torch
    from scripts.gsfixer_reproduction_20261012.runtime.state import atomic_torch, rng_state
    from scripts.gsfixer_multimode_reconstruction_20261023.common import equal_state
    spec = ACTIVE
    counts = validate_spec(spec)
    g = runtime.state["generation"]
    rnd = g["round"]
    g["total_clips"] = counts[rnd]
    selection = Path(spec["selection"])
    ready = read(selection / "complete.json")
    if ready["status"] != "PASS" or ready["method"] != spec["method"] or ready["round_clip_counts"] != counts:
        raise ValueError("Selection is incomplete or from a different experiment")
    records = {str(Path(p["path"]).resolve()): p for p in ready["records"]}
    atomic_json(runtime.root / "cached_generator.json", dict(status="PASS", actual_diffusion_loaded=False,
                endpoint=spec["endpoint"], selection=pointer(selection / "complete.json"), policy=POLICY))
    for ci in range(g["next_clip"], counts[rnd]):
        if runtime.should_stop(120): runtime.stop("before_cached_selection")
        before, started = rng_state(), time.monotonic()
        receipt_path = selection / f"r{rnd}_c{ci}" / "complete.json"
        receipt = read(checked(records[str(receipt_path.resolve())]))
        data = torch.load(checked(receipt["selected"]), map_location="cpu", weights_only=False)
        rows = data["data"]
        if not data["original_pixels_exact"] or data["GT_used"] or receipt["policy"] != POLICY:
            raise ValueError("Invalid selected original frames")
        if [r["camera_id"] for r in rows] != spec["rounds"][rnd]["target_camera_ids"][ci]:
            raise ValueError("Native target cameras changed")
        runtime.manager.scene.regset.populate(rows)
        ptr = atomic_torch(runtime.root / "generated_clips" / f"round_{rnd:02d}" / f"clip_{ci:03d}.pt",
              dict(data=rows, source_sha256=runtime.provenance["source_sha256"],
                   protocol_sha256=runtime.provenance["protocol_sha256"], round=rnd, clip_index=ci))
        runtime.state["clips"].append(ptr)
        runtime.state["completed_clip_seconds"].append(time.monotonic()-started)
        g["next_clip"] = ci+1
        if not equal_state(before, rng_state()): raise ValueError("Selection modified native RNG")
        atomic_json(runtime.root / "clip_receipts" / f"r{rnd}_c{ci}.json", dict(status="PASS", clip=ptr,
                    selection=pointer(receipt_path), frames=len(rows), native_parent=g["parent_model_checkpoint"],
                    candidate_parent=receipt["candidate_parent"], native_rng_unchanged=True))
        runtime.save("complete_scale399_selected_clip")
        runtime.status("CACHED_SELECTION", round=rnd, clip=ci)
        del data, rows
        gc.collect(); torch.cuda.empty_cache()
    if len(runtime.manager.scene.regset.data) != 49*counts[rnd]:
        raise ValueError("Pseudo-supervision exposure changed")


def bind(spec, *, spec_sha256=None):
    global ACTIVE
    ACTIVE = spec
    sys.path.insert(0, spec["project_root"])
    from scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v2.entry import configure
    configure()
    out, counts = setup(spec)
    modules = {n: importlib.import_module("scripts.consistency_gs_scale_reconstruction_20261026." + n)
               for n in ("common", "scene", "evaluation", "diagnosis", "worker", "p4_probe")}
    from scale399_preparation import transform_probe_split_source
    probe=modules["p4_probe"];probe_path=Path(probe.__file__)
    if not any(checked(p).resolve()==probe_path.resolve() for p in spec["source_files"].values()):
        raise ValueError("Native p4 probe source must be pinned in reconstruction_sources")
    exec(compile(transform_probe_split_source(probe_path.read_text(encoding="utf-8")),str(probe_path),"exec"),probe.__dict__)
    def verify():
        for p in spec["source_files"].values(): checked(p)
        verify_endpoint(spec)
    for module in modules.values():
        module.RUN = out / "native"
        module.verify_freeze = verify
    modules["diagnosis"].install()
    from scripts.gsfixer_reproduction_20261012.runtime import runner
    from scripts.consistency_gs_scale_reconstruction_20261026.repair_checkpoint_io_v1.policy import install
    install(runner, checked, atomic_json)
    if spec_sha256 is not None:
        original_save=runner.Continuation.save
        def save_with_resume_evidence(runtime,reason):
            checkpoint=original_save(runtime,reason)
            progress=max(0,runtime.state["iteration"]-7000)*10000+len(runtime.state["completed_clip_seconds"])
            atomic_json(out/"native_resume_candidate.json",dict(status="CHECKPOINTED",spec_sha256=spec_sha256,
                progress=progress,checkpoint=checkpoint,iteration=runtime.state["iteration"],
                completed_clips=len(runtime.state["completed_clip_seconds"]),source="successful_original_native_save"))
            return checkpoint
        runner.Continuation.save=save_with_resume_evidence
    worker_path = checked(spec["source_files"]["native_worker"])
    cached = spec["method"] in ("Random_Frame", "QSS_Frame")
    reference = spec["method"] == "Reference_ThreeMode"
    code = transform_worker(worker_path.read_text(encoding="utf-8"), counts, cached=cached, reference=reference)
    exec(compile(code, str(worker_path), "exec"), modules["worker"].__dict__)
    modules["worker"].RUN = out / "native"
    modules["worker"].verify_freeze = verify
    if reference:
        triple = load_three_mode(spec, out / "native")
        modules["scene"].PairedRegSet = triple["sampling"].paired_class(modules["scene"].PairedRegSet, "B")
        runner.Continuation.generate = lambda rt: triple["generation"].generate(rt, False)
        def reference_milestone(manager, plan, output, iteration, checkpoint):
            atomic_json(output / "reference_milestones" / f"{iteration}.json",
                        dict(status="PASS", iteration=iteration, checkpoint=checkpoint, evaluation=False))
        modules["evaluation"].evaluate = reference_milestone
    atomic_json(out / "native/adapter_binding.json", dict(status="BOUND_NOT_GPU_VERIFIED",
                original_worker=spec["source_files"]["native_worker"], only_changes=["1000 endpoint", "manifest clip count", "generation hook"],
                optimizer_AST_unchanged=True, cached=cached, reference=reference))
    return modules, out, counts


def publish_native_resume(spec_path):
    """Only committed native state grants a controlled exit75 continuation."""
    spec=read(spec_path);out=Path(spec["output"]);candidate=out/"native_resume_candidate.json"
    if not candidate.exists():return False
    evidence=read(candidate)
    if evidence.get("status")!="CHECKPOINTED" or evidence.get("spec_sha256")!=digest(spec_path):
        raise ValueError("Native continuation evidence belongs to another specification")
    if not isinstance(evidence.get("progress"),(int,float)) or evidence["progress"]<=0:return False
    checkpoint=checked(evidence["checkpoint"])
    native=out/"native/cases"/(spec["scene"]+"__"+spec["group"])
    if not checkpoint.resolve().is_relative_to(native.resolve()):raise ValueError("Native continuation checkpoint escaped its case")
    if read(native/"latest_checkpoint.json")!=evidence["checkpoint"]:raise ValueError("Native checkpoint receipt is stale")
    atomic_json(out/"resume_ready.json",dict(status="PASS",spec_sha256=digest(spec_path),progress=evidence["progress"],
        checkpoint=evidence["checkpoint"],native_evidence=pointer(candidate)))
    return True


def run(action, spec_path):
    require_execution(spec_path, "reconstruction_specs")
    spec = read(spec_path)
    if action == "envelope":
        from allocation import remaining_seconds
        out, counts = setup(spec)
        native = out / "native/cases" / (spec["scene"] + "__" + spec["group"])
        final_name = "reference_complete.json" if spec["method"] == "Reference_ThreeMode" else "complete.json"
        deadline = time.monotonic()+remaining_seconds()
        for phase, gate in (("p4probe", native / "independent_p4/complete.json"), ("native", native / final_name)):
            if gate.exists(): continue
            for cold in range(3):
                remain = deadline-time.monotonic()
                if remain < 900:
                    publish_native_resume(spec_path);return 75
                env = dict(os.environ, CGS_SOFT_SECONDS=str(remain-360), CGS_HARD_SECONDS=str(remain-120), PYTHONPATH=spec["project_root"])
                py = spec["p4_python"] if phase == "p4probe" else spec["python"]
                child = subprocess.Popen([py, "-u", str(Path(__file__).resolve()), phase, str(Path(spec_path).resolve())], env=env, cwd=spec["project_root"])
                old = signal.signal(signal.SIGUSR1, lambda *_: child.send_signal(signal.SIGUSR1))
                try: code = child.wait()
                finally: signal.signal(signal.SIGUSR1, old)
                if code == 76:
                    if phase != "native" or cold == 2: raise RuntimeError("Unexpected repeated cold restore")
                    continue
                if code:
                    if code==75:publish_native_resume(spec_path)
                    return code
                if not gate.exists(): raise RuntimeError("Worker exited without completion receipt")
                break
        final = read(native / final_name)
        if final["status"] != "PASS": raise ValueError("Native completion not PASS")
        if final_name == "complete.json" and (final["iteration"] != 30000 or final["clips"] != sum(counts)):
            raise ValueError("Incomplete formal reconstruction")
        atomic_json(out / "complete.json", dict(status="PASS", native=pointer(native / final_name),
                    formal_reconstruction=spec["method"] != "Reference_ThreeMode", task_id=spec["task_id"]))
        return 0
    modules, out, counts = bind(spec,spec_sha256=digest(spec_path))
    task = spec["scene"] + "__" + spec["group"]
    if action == "p4probe": return modules["p4_probe"].run(task)
    if action != "native": raise ValueError(action)
    try: return modules["worker"].run(task, probe=True)
    except ReferenceReady: return 0


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("p4probe", "native", "envelope"))
    p.add_argument("spec")
    args = p.parse_args()
    raise SystemExit(run(args.action, args.spec))
