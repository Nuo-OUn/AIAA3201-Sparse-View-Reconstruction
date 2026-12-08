"""Read existing experiment evidence and write an isolated stage-0 manifest.

Standard-library only: no model imports, CUDA, downloads, job submissions,
checkpoint deserialization, or modifications to old experiment artifacts.
Missing historical evidence is explicitly UNVERIFIED. Receipt claims and
independently measured file hashes are kept separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

U = "UNVERIFIED"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")
OUTPUT = "runs/validation_stage01_20261007/stage0"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fact(value=U, source=U, kind="recorded_receipt", note=None):
    result = {"value": value, "evidence": source, "kind": kind}
    if note:
        result["note"] = note
    if value == U:
        result["kind"] = "UNVERIFIED"
    return result


def names(frames):
    return [f.get("image_name", f.get("name", U)) for f in frames]


def selected(obj, keys):
    return {key: obj.get(key, U) for key in keys}


class Evidence:
    def __init__(self, root, hash_large):
        self.root = root.resolve()
        self.hash_large = hash_large
        self.files = {}
        self.cache = {}
        self.commands = []

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def label(self, value):
        p = self.path(value)
        try:
            return p.relative_to(self.root).as_posix()
        except ValueError:
            try:
                return p.resolve().relative_to(self.root.resolve()).as_posix()
            except ValueError:
                return str(p)

    def file(self, value, expected=None, expected_source=None):
        p, label = self.path(value), self.label(value)
        if label not in self.files:
            if not p.is_file():
                self.files[label] = {"path": label, "exists": False, "sha256": U}
            else:
                stat = p.stat()
                compute = self.hash_large or stat.st_size <= 64 * 1024 * 1024
                self.files[label] = {"path": label, "exists": True, "bytes": stat.st_size,
                                     "mtime_ns": stat.st_mtime_ns,
                                     "sha256": digest(p) if compute else U,
                                     "hash_status": "measured_read_only" if compute else "large_file_hash_not_requested"}
        result = dict(self.files[label])
        if expected is not None:
            result.update(receipt_sha256=expected, receipt_source=expected_source or U,
                          receipt_matches_measured=(result["sha256"] == expected)
                          if result["sha256"] != U else U)
        return result

    def read(self, value):
        label = self.label(value)
        self.file(value)
        if label not in self.cache:
            p = self.path(value)
            self.cache[label] = json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else {}
        return self.cache[label]

    def command(self, argv):
        env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
        run = subprocess.run(argv, capture_output=True, text=True, env=env, check=False)
        row = {"argv": argv, "returncode": run.returncode,
               "stdout": run.stdout.strip(), "stderr": run.stderr.strip()}
        self.commands.append(row)
        return row


def cameras(evidence, dataset):
    """Read exported camera records without importing project implementations."""
    cam_path = dataset + "/sparse/0/cameras.txt"
    image_path = dataset + "/sparse/0/images.txt"
    cam_ref, image_ref = evidence.file(cam_path), evidence.file(image_path)
    if not cam_ref["exists"] or not image_ref["exists"]:
        return {"names": U, "camera_parameters": U, "sources": [cam_ref, image_ref]}
    camera_records = []
    for line in evidence.path(cam_path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        camera_records.append({"camera_id": int(fields[0]), "model": fields[1],
                               "width": int(fields[2]), "height": int(fields[3]),
                               "parameters": [float(x) for x in fields[4:]]})
    rows, expect_image = [], True
    for line in evidence.path(image_path).read_text().splitlines():
        if line.startswith("#"):
            continue
        if expect_image:
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 10:
                raise ValueError(f"Malformed image record: {image_path}")
            rows.append({"image_id": int(fields[0]), "qw_qx_qy_qz": [float(x) for x in fields[1:5]],
                         "translation_world_to_camera": [float(x) for x in fields[5:8]],
                         "camera_id": int(fields[8]), "name": " ".join(fields[9:])})
            expect_image = False
        else:
            expect_image = True
    return {"names": [x["name"] for x in rows], "camera_parameters": camera_records,
            "camera_records": rows, "pixel_convention": "COLMAP_first_pixel_center_0.5",
            "sources": [cam_ref, image_ref]}


def scene_record(evidence, scene):
    base = f"data/prepared/{scene}"
    manifest = evidence.read(base + "/manifest.json")
    reference = evidence.read(base + "/eval_reference.json")
    verification = evidence.read(base + "/reference_verification.json")
    frames = manifest.get("frames", [])
    return {"scene": scene, "manifest": evidence.file(base + "/manifest.json"),
            "protocol": selected(manifest, ["protocol_hash", "preprocessing", "counts", "source_metadata"]),
            "frames": frames,
            "split_names": {split: names([f for f in frames if f.get("split") == split])
                            for split in ("train", "validation", "test")},
            "reference": {"artifact": evidence.file(base + "/eval_reference.json", manifest.get("eval_reference_sha256"),
                                                       base + "/manifest.json#/eval_reference_sha256"),
                          **selected(reference, ["reference_kind", "pose_convention", "pose_convention_verified",
                                                 "pose_convention_unverified", "pixel_coordinates", "source_verification"]),
                          "translation_units": "reference_trajectory_units_not_assumed_metres",
                          "frames": reference.get("frames", U),
                          "verification_receipt": verification or U,
                          "access_scope": "independent_manifest_audit_and_evaluator_only"}}


def eval_record(evidence, base):
    summary_path = base + "/summary.json"
    summary = evidence.read(summary_path)
    rows = evidence.read(base + "/per_frame.json")
    rows = rows if isinstance(rows, list) else []
    alignment = evidence.read(base + "/alignment.json")
    out = {"path": base, "summary_artifact": evidence.file(summary_path),
           "inputs_artifact": evidence.file(base + "/inputs.json"),
           "inputs": evidence.read(base + "/inputs.json"),
           "status": summary.get("status", U), "split": summary.get("split", U),
           "diagnostic": summary.get("diagnostic", U), "metrics": summary.get("metrics", U),
           "test_frame_names": fact(names(rows), base + "/per_frame.json", "observed_saved_metric_rows"),
           "per_frame_artifact": evidence.file(base + "/per_frame.json", summary.get("per_frame_sha256"),
                                                summary_path + "#/per_frame_sha256"),
           "alignment": alignment or U,
           "pose_metrics": summary.get("pose_metrics", U),
           "metric_protocol": summary.get("metric_protocol", U),
           "reference_provenance": summary.get("reference_provenance",
                                               selected(summary, ["reference_sha256", "reference_verification_override"])),
           "protocol": selected(summary, ["per_frame_alignment", "model_updated", "held_out_exposure_fit",
                                            "projection", "rendered_model", "part3_bridge_model_used"])}
    return out


def job_trace(evidence, ledger, run, dataset):
    matches = []
    for job in ledger.get("jobs", []):
        argv = job.get("command", [])
        if any(isinstance(arg, str) and (arg == run or arg.startswith(run + "/")) for arg in argv):
            matches.append(selected(job, ["request_id", "stage", "job_id", "command", "status", "elapsed_seconds",
                                          "partition", "cpus", "cpu_only", "created_at", "submitted_at", "reconciled_at"]))
    executions = []
    for p in sorted(evidence.path(run).glob("execution/*.json")):
        executions.append({"artifact": evidence.file(p), "receipt": evidence.read(p)})
    return {"ledger_source": "logs/budget_ledger.json", "matching_jobs": matches,
            "execution_receipts": executions,
            "matching_rule": "exact run path or descendant path as a complete argv token; chronological entries retained"}


def common_roles(evidence, scene, dataset, scene_info):
    path = dataset + "/manifest.json"
    manifest = evidence.read(path)
    camera = cameras(evidence, dataset)
    declared = manifest.get("input_names", names(manifest.get("frames", [])))
    training = set(scene_info["split_names"]["train"])
    holdout = set(scene_info["split_names"]["validation"] + scene_info["split_names"]["test"])
    actual_images = sorted(p.name for p in evidence.path(dataset + "/images").iterdir() if p.is_file())
    image_evidence = [evidence.file(dataset + "/images/" + f.get("name", f.get("image_name", "")),
                                    f.get("sha256", f.get("processed_sha256")), path + "#/frames")
                      for f in manifest.get("frames", [])]
    return manifest, camera, {
        "dataset_manifest": evidence.file(path),
        "prepared_scene_manifest": scene_info["manifest"],
        "input_rgb_frames": fact(declared, path + "#/input_names_or_frames"),
        "dataset_image_files": fact(actual_images, dataset + "/images", "read_only_directory_inventory"),
        "declared_frame_records": manifest.get("frames", U),
        "input_rgb_file_evidence": image_evidence,
        "available_train_split": scene_info["split_names"]["train"],
        "validation_split": scene_info["split_names"]["validation"],
        "test_split": scene_info["split_names"]["test"],
        "registered_or_exported_pose_frames": fact(camera["names"], dataset + "/sparse/0/images.txt", "parsed_actual_camera_file"),
        "pose_registration_semantics": manifest.get("registration_definition", U),
        "camera_export": camera,
        "initialization_geometry": selected(manifest, ["pose_source", "geometry_source", "scale", "geometry"]),
        "checks": {"declared_all_in_training_split": set(declared).issubset(training),
                   "heldout_rgb_in_declared_input": sorted(set(declared) & holdout),
                   "heldout_rgb_in_dataset_images": sorted(set(actual_images) & holdout),
                   "declared_matches_image_directory": sorted(declared) == actual_images},
        "actual_per_optimizer_step_rgb_sequence": fact(note="No complete historical per-step image sampling trace is present in these receipts.")}


def dependency_graph(run_id, part, dataset, run, model, evaluation, initializer):
    nodes = [{"id": run_id + ":data", "kind": "data", "path": dataset},
             {"id": run_id + ":initializer", "kind": "initializer", "path": initializer},
             {"id": run_id + ":backend", "kind": "training_backend", "path": model},
             {"id": run_id + ":renderer", "kind": "renderer", "path": evaluation + "/renders"},
             {"id": run_id + ":evaluator", "kind": "evaluator", "path": evaluation + "/summary.json"}]
    ids = [n["id"] for n in nodes]
    return {"nodes": nodes, "edges": [{"from": a, "to": b} for a, b in zip(ids, ids[1:])],
            "note": "Dependency identities are derived from the recorded run layout and linked receipts; they do not certify algorithmic correctness."}


def standard_run(evidence, ledger, scene, part, variant, stage, scene_info):
    if part == "part1":
        run = f"runs/part1/{scene}/{variant}"
        model, dataset = run + "/gs", run + "/dataset"
        initializer = run
    else:
        run = f"runs/part3/{scene}/seed2026/" + (stage if stage == "R0" else variant + "/" + stage)
        model, dataset = run, f"runs/part2/{scene}/sparse/dataset"
        initializer = f"runs/part2/{scene}/sparse"
    run_id = "/".join([part, scene, variant] + ([stage] if part == "part3" else []))
    manifest, camera, roles = common_roles(evidence, scene, dataset, scene_info)
    status = evidence.read(model + "/training_status.json")
    config = evidence.read(model + "/run_config.json")
    inputs = evidence.read(model + "/inputs.json") if part == "part3" else {}
    iteration = status.get("iteration", U)
    evaluation = model + f"/evaluation/test/iteration_{iteration}"
    recorded_cameras = evidence.read(model + "/cameras.json")
    gs_names = [x.get("img_name", U) for x in recorded_cameras] if isinstance(recorded_cameras, list) else U
    roles["gs_real_training_allowed_frames"] = fact(gs_names, model + "/cameras.json", "observed_saved_camera_list",
                                                    "This is the allowed camera set, not a complete historical optimizer sample trace.")
    weights = []
    if part == "part1":
        details = evidence.read(run + "/initialization_details.json")
        complete = evidence.read(run + "/init_complete.json")
        init = {"details": details, "details_artifact": evidence.file(run + "/initialization_details.json"),
                "complete": complete, "complete_artifact": evidence.file(run + "/init_complete.json"),
                "timing": evidence.read(run + "/timing.json")}
        roles["pose_estimation_input_frames"] = fact(roles["input_rgb_frames"]["value"], dataset + "/manifest.json")
        point_counts = details.get("point_filter", {}).get("points_per_frame")
        if isinstance(point_counts, list) and len(point_counts) == len(roles["input_rgb_frames"]["value"]):
            roles["initial_point_contributing_frames"] = fact(
                [{"name": n, "points": v} for n, v in zip(roles["input_rgb_frames"]["value"], point_counts)],
                run + "/initialization_details.json#/point_filter/points_per_frame")
        else:
            roles["initial_point_contributing_frames"] = fact(note="No per-frame contribution count in initialization receipt; no inference from registration count.")
        if details.get("checkpoint"):
            weights.append(evidence.file(details["checkpoint"], details.get("checkpoint_sha256"),
                                          run + "/initialization_details.json#/checkpoint_sha256"))
        train_source = evidence.file("p4/train.py", config.get("implementation_sha256", {}).get("train.py"),
                                     model + "/run_config.json#/implementation_sha256/train.py")
        can_infer_updates = train_source.get("receipt_matches_measured") is True and status.get("jobs_started") == 1
        steps = {"recorded_iteration": fact(iteration, model + "/training_status.json#/iteration"),
                 "configured_iterations": fact(config.get("iterations", U), model + "/run_config.json#/iterations"),
                 "actual_optimizer_updates": fact(note="Historical P1 status has no optimizer-update counter. 30,000 iteration labels are not themselves 30,000 updates."),
                 "source_inference": fact(iteration - 1 if isinstance(iteration, int) and can_infer_updates else U,
                                           "p4/train.py:553 if iteration < optimization.iterations", "source_inference_not_runtime_counter",
                                           "For one complete fresh run, the pinned loop skips optimizer.step at the final iteration. This is not independent runtime proof."),
                 "source_identity_for_inference": train_source,
                 "jobs_started": status.get("jobs_started", U)}
    else:
        init = {"type": "part2_sparse_estimated_cameras_and_leaf_geometry", "source_run": initializer,
                "source_part2_protocol_hash": manifest.get("source_part2_protocol_hash", U),
                "source_native_model_sha256": manifest.get("native_model_sha256", U),
                "reference_poses_used": manifest.get("reference_poses_used", U)}
        steps = {"recorded_iteration": fact(iteration, model + "/training_status.json#/iteration"),
                 "configured_initial_iteration": fact(config.get("initial_iteration", U), model + "/run_config.json"),
                 "configured_final_iteration": fact(config.get("final_iteration", U), model + "/run_config.json"),
                 "actual_optimizer_updates": fact(status.get("optimizer_updates", U), model + "/training_status.json#/optimizer_updates",
                                                  "recorded_runtime_counter_not_independently_replayed"),
                 "per_stage_counter_semantics": "Does not sum the parent's updates; inherited cumulative iteration is separate."}
    snapshot_path = model + f"/point_cloud/iteration_{iteration}"
    snapshot = evidence.read(snapshot_path + "/metadata.json")
    checkpoint_path = status.get("checkpoint", model + "/checkpoints/latest.pth")
    output = {"schema_version": 1, "run_id": run_id, "part": part, "scene": scene,
              "variant": variant, "stage": stage, "run_path": run,
              "source_root_identity": "hash_snapshot_not_project_Git_commit",
              "data": roles, "initialization": init,
              "backend": {"name": "official_Graphdeco_GaussianModel_and_rasterizer_with_project_training_adapter",
                          "vendor_commit_recorded": config.get("vendor_commit", U),
                          "run_config_artifact": evidence.file(model + "/run_config.json"), "run_config": config,
                          "training_protocol_artifact": evidence.file(model + "/training_protocol.json"),
                          "training_status_artifact": evidence.file(model + "/training_status.json"),
                          "training_status": status, "steps": steps,
                          "weights": weights,
                          "checkpoint": evidence.file(checkpoint_path, status.get("checkpoint_sha256"), model + "/training_status.json"),
                          "snapshot_metadata": snapshot,
                          "snapshot_ply": evidence.file(snapshot_path + "/point_cloud.ply", snapshot.get("ply_sha256"), snapshot_path + "/metadata.json")},
              "renderer": {"name": "official_3DGS_rasterizer_with_project_full_K_camera", "entrypoint": "p4/train.py:render_view",
                           "implementation_at_training": config.get("implementation_sha256", U),
                           "camera_source": "independent_reference_heldout_camera_transformed_by_training_only_Sim3",
                           "exposure": fact(config.get("exposure", U), model + "/run_config.json#/exposure"),
                           "antialiasing": fact(config.get("antialiasing", U), model + "/run_config.json#/antialiasing"),
                           "background": fact(config.get("white_background", U), model + "/run_config.json#/white_background")},
              "evaluation": eval_record(evidence, evaluation),
              "command_trace": job_trace(evidence, ledger, run, dataset),
              "dependency_graph": dependency_graph(run_id, part, dataset, run, model, evaluation, initializer)}
    if part == "part3":
        generation = evidence.read(run + "/generation/generated.json")
        rendering = evidence.read(run + "/rendering/rendered.json")
        parent = rendering.get("inputs", {}).get("parent")
        if not parent and stage != "R0":
            parent = f"runs/part3/{scene}/seed2026/" + ("R0" if stage == "R1" else variant + "/R1") + "/checkpoints/latest.pth"
        generated_views = generation.get("views", [])
        output["lineage"] = {"inputs": inputs, "inputs_artifact": evidence.file(run + "/inputs.json"),
                             "parent_checkpoint": evidence.file(parent, inputs.get("parent_checkpoint_sha256"), run + "/inputs.json")
                             if parent else {"value": "NOT_APPLICABLE_R0_HAS_NO_PARENT_CHECKPOINT"},
                             "parent_path_source": "rendering receipt" if rendering else ("stage-layout inference; digest checked separately" if parent else "not applicable"),
                             "generated_manifest": evidence.file(run + "/generation/generated.json", inputs.get("generated_manifest_sha256"), run + "/inputs.json")
                             if generation else {"value": "NOT_APPLICABLE_NO_GENERATION"},
                             "generation": generation or {"value": "NOT_APPLICABLE_NO_GENERATION"},
                             "rendering": rendering or {"value": "NOT_APPLICABLE_NO_GENERATION"}}
        output["lineage"]["generation_file_evidence"] = [
            evidence.file(run + "/generation/" + rel, expected, run + "/generation/generated.json#/files")
            for rel, expected in generation.get("files", {}).items()]
        output["lineage"]["rendering_file_evidence"] = [
            evidence.file(run + "/rendering/" + rel, expected, run + "/rendering/rendered.json#/files")
            for rel, expected in rendering.get("files", {}).items()]
        if stage != "R0" and variant in ("C1", "C2") and not generation:
            output["lineage"]["generation"] = U
            output["lineage"]["generated_manifest"] = U
        if stage != "R0" and variant in ("C1", "C2") and not rendering:
            output["lineage"]["rendering"] = U
        roles["generated_training_eligible_views"] = fact([v for v in generated_views if v.get("accepted")],
                                                          run + "/generation/generated.json") if generation else fact([], run + "/run_config.json", "recorded_no_generation_branch")
        roles["generation_conditioning_reference_frames"] = fact(sorted({v["conditioning_reference"] for v in generated_views if "conditioning_reference" in v}),
                                                                  run + "/generation/generated.json") if generation else fact([], run + "/run_config.json", "recorded_no_generation_branch")
        roles["geometric_consistency_reference_frames"] = fact(sorted({n for v in generated_views for n in v.get("reference_names", [])}),
                                                               run + "/generation/generated.json") if generation else fact([], run + "/run_config.json", "recorded_no_generation_branch")
        if parent:
            output["dependency_graph"]["nodes"].append({"id": run_id + ":parent", "kind": "parent_checkpoint", "path": str(parent)})
            output["dependency_graph"]["edges"].append({"from": run_id + ":parent", "to": run_id + ":backend"})
        if generation:
            for kind, path in (("query_render", run + "/rendering/rendered.json"), ("generator", run + "/generation/generated.json")):
                output["dependency_graph"]["nodes"].append({"id": run_id + ":" + kind, "kind": kind, "path": path})
            output["dependency_graph"]["edges"].extend([
                {"from": run_id + ":parent", "to": run_id + ":query_render"},
                {"from": run_id + ":query_render", "to": run_id + ":generator"},
                {"from": run_id + ":generator", "to": run_id + ":backend"}])
    return output


def part2_run(evidence, ledger, scene, setting, scene_info):
    run = f"runs/part2/{scene}/{setting}"
    dataset, model, evaluation = run + "/dataset", run + "/model", run + "/evaluation/test"
    manifest, camera, roles = common_roles(evidence, scene, dataset, scene_info)
    input_manifest = evidence.read(run + "/input_manifest.json")
    native_command = evidence.read(run + "/native_command.json")
    complete = evidence.read(run + "/native_complete.json")
    metadata = evidence.read(model + "/metadata.json")
    keyframes = [row.get("info", {}).get("name", U) for row in metadata.get("keyframes", [])]
    roles.update({"pose_estimation_available_input_frames": fact(names(input_manifest.get("frames", [])), run + "/input_manifest.json"),
                  "retained_native_keyframes": fact(keyframes, model + "/metadata.json#/keyframes"),
                  "gs_training_real_allowed_frames": fact(note="Final retained keyframes do not prove the complete historical mapping supervision frame set; consult native logs/source separately."),
                  "input_selection": fact(input_manifest.get("selection", U), run + "/input_manifest.json"),
                  "initial_point_contributing_frames": fact(note="Native hierarchy receipt does not store per-frame Gaussian contribution provenance.")})
    argv = native_command.get("argv", [])
    iterations = {key: argv[i + 1] for i, key in enumerate(argv[:-1]) if "iter" in str(key) or "finetune" in str(key)}
    run_id = f"part2/{scene}/{setting}"
    model_files = {name: evidence.file(model + "/" + name, expected, run + "/native_complete.json#/model_sha256")
                   for name, expected in complete.get("model_sha256", {}).items()}
    return {"schema_version": 1, "run_id": run_id, "part": "part2", "scene": scene, "variant": setting,
            "run_path": run, "source_root_identity": "hash_snapshot_not_project_Git_commit", "data": roles,
            "initialization": {"name": "official_i3dgs_bootstrap_from_RGB_with_project_compatibility_adapters",
                               "reference_poses_used": input_manifest.get("reference_poses_used", U),
                               "input_intrinsics": input_manifest.get("input_intrinsics", U),
                               "input_manifest_artifact": evidence.file(run + "/input_manifest.json"),
                               "input_manifest": input_manifest},
            "backend": {"name": "official_i3dgs_train.py", "native_command": native_command,
                        "native_command_artifact": evidence.file(run + "/native_command.json"),
                        "native_complete": complete, "native_complete_artifact": evidence.file(run + "/native_complete.json"),
                        "native_metadata": metadata, "model_files": model_files,
                        "steps": {"configured_cli_iteration_fields": fact(iterations, run + "/native_command.json#/argv"),
                                  "actual_optimizer_updates": fact(note="No complete optimizer-step counter is present. Do not multiply input/keyframe count by configured iterations."),
                                  "runtime_log": evidence.file(run + "/native.log")}},
            "renderer": {"name": "original_i3dgs_hierarchy_with_project_full_K_camera_and_global_alignment",
                         "entrypoint": "p4/part2/evaluation.py:I3DGSEvaluator", "rendered_model_path": model,
                         "uses_part3_bridge_for_rendering": False,
                         "exposure_during_training": fact(note="Not explicitly bound in current native run receipt; source audit needed."),
                         "heldout_exposure_fit": fact(evidence.read(evaluation + "/summary.json").get("held_out_exposure_fit", U), evaluation + "/summary.json")},
            "evaluation": eval_record(evidence, evaluation), "command_trace": job_trace(evidence, ledger, run, dataset),
            "dependency_graph": dependency_graph(run_id, "part2", run + "/input", run, model, evaluation, run + "/native_command.json")}


def provenance(evidence):
    configs = {}
    for name in ("vendor-lock.json", "part1.json", "part2.json", "part3.json", "core_continuation.json"):
        path = "configs/" + name
        configs[path] = {"artifact": evidence.file(path), "content": evidence.read(path)}
    vendors = []
    directories = sorted(p for p in evidence.path("vendor").iterdir() if p.is_dir() and (p / ".git").exists())
    for path in directories:
        commands = {label: evidence.command(["git", "--no-optional-locks", "-C", str(path), *args])
                    for label, args in (("head", ["rev-parse", "HEAD"]), ("origin", ["remote", "get-url", "origin"]),
                                        ("status", ["status", "--short"]), ("submodules", ["submodule", "status", "--recursive"]))}
        vendors.append({"path": evidence.label(path), "commands": commands})
    weight_receipts = []
    for path in sorted(evidence.path("weights").rglob("verified.json")):
        receipt = evidence.read(path)
        files = []
        if "files" in receipt:
            for item in receipt["files"]:
                if item.get("path"):
                    files.append({"identity": item, "file": evidence.file(item["path"], item.get("sha256"), evidence.label(path))})
        else:
            candidates = [path.parent / receipt["filename"]] if receipt.get("filename") else [p for p in path.parent.glob("*.pt")]
            for candidate in candidates:
                files.append({"identity": receipt, "file": evidence.file(candidate, receipt.get("sha256"), evidence.label(path))})
        weight_receipts.append({"artifact": evidence.file(path), "receipt": receipt, "files": files})
    environments = []
    for path in sorted(evidence.path("logs").glob("*environment*ready*.json")):
        environments.append({"artifact": evidence.file(path), "receipt": evidence.read(path),
                             "note": "Historical environment receipt; a preparation status may predate completed GPU runs. Per-run torch/CUDA records take precedence for that run."})
    for path in sorted(evidence.path("configs").glob("requirements*")):
        environments.append({"artifact": evidence.file(path), "text": path.read_text()})
    return {"project_root_git_commit": U,
            "project_root_identity_method": "frozen_file_hash_manifest_and_archive; no project Git commit fabricated",
            "freeze_files": [evidence.file(path) for path in sorted(evidence.path("runs/validation_stage01_20261007/freeze").glob("*.json"))],
            "configs": configs, "vendors": vendors, "weights": weight_receipts, "environment_receipts": environments,
            "weight_hash_mode": "measure_all_read_only" if evidence.hash_large else "measure_up_to_64MiB; larger hashes are historical receipts only",
            "unknown_semantics": "UNVERIFIED means the requested claim lacks sufficient recorded evidence; receipt values are not automatically independent validation."}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(OUTPUT))
    parser.add_argument("--hash-large", action="store_true", help="Read and hash large weights/checkpoints; never copy or deserialize them")
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    allowed = (root / OUTPUT).resolve()
    if output != allowed:
        raise ValueError(f"Output must be exactly {allowed}; old experiment paths are forbidden")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Stage-0 output is nonempty; preserve it rather than overwrite evidence")
    evidence = Evidence(root, args.hash_large)
    ledger = evidence.read("logs/budget_ledger.json")
    scenes = {scene: scene_record(evidence, scene) for scene in SCENES}
    shared = provenance(evidence)
    runs = []
    for scene in SCENES:
        for method in ("colmap", "vggt", "vggt_omega"):
            runs.append(standard_run(evidence, ledger, scene, "part1", method, "30000", scenes[scene]))
        for setting in ("full", "sparse"):
            runs.append(part2_run(evidence, ledger, scene, setting, scenes[scene]))
        runs.append(standard_run(evidence, ledger, scene, "part3", "R0", "R0", scenes[scene]))
        for branch in ("C0", "C1", "C2"):
            for stage in ("R1", "R2"):
                runs.append(standard_run(evidence, ledger, scene, "part3", branch, stage, scenes[scene]))
    if len(runs) != 36 or len({r["run_id"] for r in runs}) != 36:
        raise AssertionError("Expected 9 Part1 + 6 Part2 + 21 Part3 unique runs")
    index = {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
             "audit_scope": "existing_required_core_runs_stage0_only", "gpu_execution": False,
             "source_mutations": False, "root": str(root), "script": evidence.file(__file__),
             "argv": sys.argv, "run_count": len(runs), "counts": {p: sum(r["part"] == p for r in runs) for p in ("part1", "part2", "part3")},
             "runs": [], "provenance": "provenance.json", "artifacts": "artifacts.json", "commands": "read_commands.json"}
    for scene, data in scenes.items():
        write_json(output / "scenes" / (scene + ".json"), data)
    for run in runs:
        rel = "runs/" + run["run_id"] + ".json"
        write_json(output / rel, run)
        index["runs"].append({"id": run["run_id"], "part": run["part"], "manifest": rel,
                              "sha256": digest(output / rel),
                              "test_evaluation_status": run["evaluation"]["status"],
                              "data_checks": run["data"]["checks"]})
    write_json(output / "provenance.json", shared)
    write_json(output / "artifacts.json", {"files": evidence.files, "count": len(evidence.files)})
    write_json(output / "read_commands.json", evidence.commands)
    write_json(output / "index.json", index)
    print(json.dumps({"output": str(output), "runs": len(runs), "counts": index["counts"],
                      "artifacts": len(evidence.files), "hash_large": args.hash_large,
                      "all_saved_test_evaluations_complete": all(r["evaluation"]["status"] == "complete" for r in runs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
