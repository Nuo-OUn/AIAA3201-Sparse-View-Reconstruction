"""Read-only stage builder for isolated extra scenes and Part 1 seed repeats."""
from pathlib import Path
import re

from p4.common import ROOT, load_json, sha256
from p4.initialize import canonical_scene


def _artifact(path, field=None, value=None):
    return {"path": str(path), **({"field": field, "value": value} if field else {})}


def build_stages(config=None, root=ROOT):
    """Create formal stages; require existing smoke evidence without reusing models.

    Config files are checked-in immutable inputs. This function never rewrites
    configs or artifacts and never submits work. Every seed starts from its own
    initialization and preserves the exact standard backend and data protocol.
    """
    root = Path(root)
    cfg = config or load_json(root / "configs/part1_extensions.json")
    if sha256(root / "configs/part1.json") != cfg["source_part1_sha256"]:
        raise ValueError("Base Part 1 configuration changed; review the extension protocol explicitly")
    if set(cfg["methods"]) != {"colmap", "vggt"} or len(cfg["methods"]) != 2:
        raise ValueError("Part 1 extensions require exactly COLMAP and VGGT")
    seed_configs = {}
    for seed, entry in cfg["seed_configs"].items():
        path = Path(entry["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Seed configs must use project-relative paths")
        if sha256(root / path) != entry["sha256"]:
            raise ValueError(f"Immutable extension seed config changed: {path}")
        seed_cfg = load_json(root / path)
        if seed_cfg["seed"] != int(seed) or seed_cfg.get("status") != "locked":
            raise ValueError("Extension seed identity or lock differs")
        seed_configs[int(seed)] = (path.as_posix(), seed_cfg)
    stages, cases = [], set()

    def stage(name, command, outputs, requires=(), depends=(), cpu=False, time="00:08:00", mem="24G", **extra):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
            raise ValueError(f"Stage ID exceeds the shared scheduler contract: {name}")
        stages.append({"name": name, "command": ["bash", "scripts/run_python.sh", *command],
                       "outputs": list(outputs), "requires": list(requires), "depends": list(depends),
                       "cpu_only": cpu, "formal": True, "prefer_debug": False,
                       "time": time, "cpus": 4, "mem": mem, **extra})

    environment = _artifact("logs/environment_ready.json")
    data = _artifact("logs/data_ready.json")
    metrics = _artifact("logs/metric_assets_ready.json")
    for group in cfg["experiments"]:
        for seed in group["seeds"]:
            config_path, seed_cfg = seed_configs[seed]
            snapshots = seed_cfg["snapshot_iterations"]
            final = seed_cfg["gs_iterations"]
            if snapshots != sorted(set(snapshots)) or final not in snapshots:
                raise ValueError("Snapshot grid must be unique/increasing and include the final iteration")
            for requested_scene in group["scenes"]:
                scene = canonical_scene(requested_scene)
                if scene not in seed_cfg["scenes"]:
                    raise ValueError("Scene is outside its immutable seed config")
                prepared = f"{cfg['prepared_root']}/{scene}"
                for method in cfg["methods"]:
                    case = (scene, method, seed)
                    if case in cases:
                        raise ValueError("Duplicate Part 1 extension run")
                    cases.add(case)
                    stem = scene.lower().replace("-", "") + "_" + method + "_s" + str(seed)
                    run = f"{cfg['run_root']}/{scene}/{method}/seed_{seed}"
                    smoke = f"runs/diagnostic/DL3DV-2/{method}/gs"
                    requirements = [environment, data, _artifact(prepared + "/manifest.json"),
                                    _artifact(config_path),
                                    _artifact(smoke + "/smoke_resume_verified.json", "status", "verified"),
                                    _artifact(smoke + "/evaluation/validation/iteration_200/summary.json", "status", "complete")]
                    if method == "vggt":
                        requirements.append(_artifact("weights/vggt/verified.json"))
                    init_name = "p1x_init_" + stem
                    stage(init_name, ["-m", "p4.initialize", "--method", method, "--scene", scene,
                                      "--config", config_path, "--prepared-root", cfg["prepared_root"], "--output", run],
                          [_artifact(run + "/init_complete.json", "status", "complete")], requirements,
                          cpu=method == "colmap", time="02:00:00" if method == "colmap" else "00:30:00", mem="64G")
                    stage("p1x_train_" + stem,
                          ["scripts/train_stage.py", "--dataset", run + "/dataset", "--output", run + "/gs",
                           "--iterations", str(final), "--seed", str(seed), "--checkpoint-iterations", *map(str, snapshots),
                           "--max-seconds", str(cfg["training_max_seconds"])],
                          [_artifact(run + "/gs/training_status.json", "status", "complete")], [environment], [init_name],
                          time=cfg["training_walltime"], mem="48G", max_attempts=cfg["training_max_attempts"],
                          retry_statuses=["TIMEOUT", "PREEMPTED", "NODE_FAIL", "COMPLETED"])
                    for iteration, split in [(i, "validation") for i in snapshots] + [(final, "test")]:
                        requirements = [environment, metrics, _artifact(prepared + "/manifest.json"),
                                        _artifact(run + f"/gs/point_cloud/iteration_{iteration}/point_cloud.ply"),
                                        _artifact(run + f"/gs/point_cloud/iteration_{iteration}/metadata.json")]
                        if scene == "Re10k-1":
                            requirements.append(_artifact(prepared + "/reference_verification.json", "verified", True))
                        name = ("eval_p1x_" + stem + "_" + str(iteration)) if split == "validation" else "test_p1x_" + stem
                        stage(name, ["-m", "p4.evaluate", "--prepared", prepared, "--dataset", run + "/dataset",
                                     "--model", run + "/gs", "--iteration", str(iteration), "--split", split],
                              [_artifact(run + f"/gs/evaluation/{split}/iteration_{iteration}/summary.json", "status", "complete")],
                              requirements)
    return stages
