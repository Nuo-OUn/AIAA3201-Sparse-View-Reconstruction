"""Independently verify saved image identity, coverage and scalar aggregation."""
import hashlib
import json
import math
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/validation_stage01_20261007/stage1_saved_artifacts"

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def write(p, obj):
    with p.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)

def main():
    if OUT.exists():
        raise FileExistsError("Keep prior evidence intact")
    OUT.mkdir(parents=True)
    write(OUT / "criteria.json", {"declared_before_checks": True,
        "hash_and_name_equality": "exact", "arithmetic_mean_abs_tolerance": 1e-12,
        "reason": "JSON float64 saved scalars; independent math.fsum vs original NumPy reduction roundoff only",
        "scope": "all 36 existing core groups; no image metrics recomputation and no trajectory fitting",
        "script_sha256": sha(Path(__file__)), "command": sys.argv})
    rows = []
    cache = {}
    def hashed(p):
        if p not in cache:
            cache[p] = sha(p)
        return cache[p]
    for scene in ["Waymo-405841", "DL3DV-2", "Re10k-1"]:
        prep = ROOT / "data/prepared" / scene
        manifest = read(prep / "manifest.json")
        targets = {f["image_name"]: f for f in manifest["frames"] if f["split"] == "test"}
        paths = [ROOT / f"runs/part1/{scene}/{m}/gs/evaluation/test/iteration_30000" for m in ["colmap", "vggt", "vggt_omega"]]
        paths += [ROOT / f"runs/part2/{scene}/{m}/evaluation/test" for m in ["full", "sparse"]]
        paths += [ROOT / f"runs/part3/{scene}/seed2026/R0/evaluation/test/iteration_7000"]
        paths += [ROOT / f"runs/part3/{scene}/seed2026/{b}/R{r}/evaluation/test/iteration_{i}" for b in ["C0", "C1", "C2"] for r, i in [(1, 10000), (2, 13000)]]
        for base in paths:
            summary = read(base / "summary.json")
            frames = read(base / "per_frame.json")
            metrics = summary["metrics"]
            names = [f["image_name"] for f in frames]
            hashes_ok = hashed(base / "per_frame.json") == summary["per_frame_sha256"]
            for frame in frames:
                target = targets.get(frame["image_name"])
                if target is None:
                    hashes_ok = False
                    continue
                hashes_ok &= (hashed(base / frame["render_path"]) == frame["render_sha256"] and
                    hashed(prep / target["processed_path"]) == frame["target_sha256"] == target["processed_sha256"])
            finite = all(isinstance(f.get(k), (int, float)) and math.isfinite(f[k]) for f in frames for k in ["psnr_db", "ssim", "lpips_alex"])
            deltas = {k: abs(math.fsum(f[k] for f in frames) / len(frames) - metrics[k]) for k in ["psnr_db", "ssim", "lpips_alex"]} if finite else {}
            gates = {"hashes": hashes_ok, "exact_test_set": sorted(names) == sorted(targets),
                "no_duplicate_names": len(set(names)) == len(names), "complete_nondiagnostic": summary["status"] == "complete" and not summary.get("diagnostic"),
                "finite": finite, "count": len(frames) == metrics["frames"],
                "aggregation": metrics["aggregation"] == "arithmetic_mean_per_image" and finite and max(deltas.values()) <= 1e-12}
            rows.append({"case": base.relative_to(ROOT).as_posix(), "frames": len(frames), "names": names,
                "summary_sha256": hashed(base / "summary.json"), "per_frame_sha256": hashed(base / "per_frame.json"),
                "mean_absolute_differences": deltas, "gates": gates, "status": "PASS" if all(gates.values()) else "FAIL"})
    assert len(rows) == 36
    freeze = read(ROOT / "runs/validation_stage01_20261007/freeze/hpc_before.json")
    changed = [p for p, ref in freeze["files"].items() if not (ROOT / p).is_file() or sha(ROOT / p) != ref["sha256"]]
    write(OUT / "per_group.json", rows)
    result = {"status": "PASS" if all(r["status"] == "PASS" for r in rows) and not changed else "FAIL",
        "groups": len(rows), "frame_records": sum(r["frames"] for r in rows), "hashed_unique_files": len(cache),
        "max_mean_differences": {k: max(r["mean_absolute_differences"].get(k, 0) for r in rows) for k in ["psnr_db", "ssim", "lpips_alex"]},
        "old_source_files_checked": len(freeze["files"]), "changed_original_sources": changed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scope_limits": ["Source preservation is checked against this turn's snapshot, not historical experiment-time source hashes.",
                         "Hash identity and arithmetic checks do not establish training or pose correctness."]}
    write(OUT / "summary.json", result)
    print(json.dumps(result))

if __name__ == "__main__":
    main()
