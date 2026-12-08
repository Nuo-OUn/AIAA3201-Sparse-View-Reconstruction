"""Inventory the frozen Stage 1 endpoints before render-only supplementation.

This is a new evidence namespace. No checkpoint, scientific configuration, or
old result is edited. In particular, a later measurement cannot recreate an
unrecorded historical training loss.
"""
from pathlib import Path
import datetime as dt
import hashlib
import json
import argparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/metrics_supplement_20261012/v1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = ROOT / "runs/project_documentation_20261011/final_model_summary.json"
    registry = ROOT / "runs/baseline_practical_closure_20261011/release_v1/result_registry.json"
    approved = {r["source_case"]: r for r in load(registry)["cases"]}
    rows = []
    for r in load(selected)["final_models"]:
        assert r["source_case"] in approved
        base = ROOT / r["model_directory"]
        native = r["part"] == "part2"
        dataset = (base / "dataset" if native else base.parent / "dataset"
                   if r["part"] == "part1" else ROOT / "runs/part2" / r["scene"] / "sparse/dataset")
        prepared = ROOT / "data/prepared" / r["scene"]
        source_summary = load(ROOT / r["source_case"] / "summary.json")
        if native:
            receipt = load(base / "native_complete.json")
            hashes = receipt["model_sha256"]
            for name, digest in hashes.items():
                assert sha(base / "model" / name) == digest
            assert source_summary["inputs"]["native_model_sha256"] == hashes
            log = base / "native.log"
            loss_lines = [line for line in log.read_text(errors="replace").splitlines()
                          if "loss" in line.lower()]
            # Only these original run directories are relevant. Do not substitute
            # TensorBoard events or traces produced by later diagnostic replays.
            scalar_files = sorted(str(p.relative_to(base)) for p in base.iterdir()
                                  if "loss" in p.name.lower() or "tfevents" in p.name.lower())
            loss_audit = {"native_log_sha256": sha(log), "matching_lines": loss_lines,
                          "scalar_named_files": scalar_files,
                          "status": "NOT_RECORDED_IN_ORIGINAL_RUN"}
        else:
            ply = base / "point_cloud" / ("iteration_" + str(r["iteration"])) / "point_cloud.ply"
            hashes = {"point_cloud.ply": sha(ply)}
            assert hashes["point_cloud.ply"] == source_summary["inputs"]["ply_sha256"]
            assert hashes["point_cloud.ply"] == r["model_hashes_recorded"]["evaluated_ply"]
            loss_audit = {"status": "ALREADY_RECORDED", "final_loss": r["final_loss"]}
        init = load(dataset / "manifest.json")
        names = init.get("input_names", init.get("requested_names", init.get("train_names")))
        if names is None:
            names = [f["name"] for f in init.get("frames", [])]
        if not names:
            raise ValueError("No explicit attempted training membership: " + str(dataset))
        manifest = load(prepared / "manifest.json")
        allowed = {f["image_name"] for f in manifest["frames"] if f["split"] == "train"}
        assert len(names) == len(set(names)) and set(names) <= allowed
        rows.append({"id": r["id"], "part": r["part"], "scene": r["scene"],
                     "label": r["display_name"], "base": str(base), "dataset": str(dataset),
                     "prepared": str(prepared), "iteration": r["iteration"],
                     "native": native, "model_hashes": hashes, "input_names": names,
                     "manifest_sha256": sha(prepared / "manifest.json"),
                     "dataset_manifest_sha256": sha(dataset / "manifest.json"),
                     "needs_validation": r["validation"]["status"] != "AVAILABLE",
                     "previous_validation": r["validation"], "previous_test": r["test"],
                     "historical_loss": loss_audit, "seed": r["seed"]})
    plan = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "scope": "Stage 1 fixed 24 endpoints; render/evaluate only, never retrain or select models",
            "local_mirror_commit": args.source_commit,
            "HPC_checkout": "deployed source mirror without .git; actual source bytes bound below",
            "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "p4").rglob("*.py"))},
            "registry_sha256": sha(registry), "selection_sha256": sha(selected),
            "metric_protocol": "Unchanged pinned project renderers: float RGB PSNR, 3DGS SSIM, LPIPS-Alex v0.1",
            "training_scopes": {
                "registered": "Every retained training camera, estimated K/pose; optimization-view fit only",
                "input_reference": "Every originally attempted training RGB (sparse stays sparse), reference cameras transformed by the same single training-only Sim3 used for held-out evaluation; separate diagnostic, not original loss",
            },
            "selection_unchanged": True, "new_training": False, "new_download_bytes": 0,
            "cost_cny": 0, "queue": "A40 debug only",
            "estimate": {"gpu_minutes": [8, 15], "hard_reservation_gpu_minutes": 30,
                         "basis": "Stage 2 30-52-frame held-out evaluations measured 6.5-16.3 seconds including startup; additional full training frames and hash checks included conservatively",
                         "queue_wait": "unknown; other jobs are not cancelled", "export_minutes": [1, 3]},
            "cases": rows}
    # New output only: changes require a new version, never overwrite the plan.
    with (OUT / "plan.json").open("x", encoding="utf8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({"cases": len(rows), "new_validation": sum(r["needs_validation"] for r in rows),
                      "train_input_frames": sum(len(r["input_names"]) for r in rows),
                      "loss_log_hits": {r["id"]: len(r["historical_loss"]["matching_lines"]) for r in rows if r["native"]},
                      "output": str(OUT)}))


if __name__ == "__main__":
    main()
