"""Exact recorded-configuration and parent-identity checks; no model inference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/validation_stage01_20261007"
KEYS = ["iterations", "seed", "white_background", "vendor_commit", "optimizer", "implementation_sha256",
        "torch_version", "cuda_runtime", "pixel_center_convention", "loss", "exposure", "depth_supervision",
        "antialiasing", "snapshot_boundary", "training_images", "snapshot_iterations"]

def read(relative):
    return json.loads((OUT / relative).read_text(encoding="utf8"))

def main():
    rows = []
    for scene in ["Waymo-405841", "DL3DV-2", "Re10k-1"]:
        runs = [read(f"stage0/runs/part1/{scene}/{m}.json") for m in ["colmap", "vggt", "vggt_omega"]]
        configs = [run["backend"]["run_config"] for run in runs]
        equal = {key: all(c[key] == configs[0][key] for c in configs) for key in KEYS}
        parents = [{"branch": branch, "hash": read(f"stage0/runs/part3/{scene}/{branch}/R1.json")["lineage"]["inputs"]["parent_checkpoint_sha256"]}
                   for branch in ["C0", "C1", "C2"]]
        rows.append({"scene": scene, "scope": "saved configuration and image order; not actual runtime-step equality",
            "p1_configuration_fields_equal": equal, "status": "PASS" if all(equal.values()) else "FAIL",
            "p3_R1_shared_parent_hashes": parents,
            "p3_parent_identity_status": "PASS" if len({p["hash"] for p in parents}) == 1 else "FAIL",
            "p3_identity_limit": "Common serialized parent identity only; deserialized optimizer/RNG/resume equivalence and equal generated images not tested here."})
    result = {"criteria": "exact scalar/nested config equality; no metric thresholds", "rows": rows}
    destination = OUT / "configuration_comparison.json"
    if destination.exists():
        if read("configuration_comparison.json") != result:
            raise RuntimeError("Saved configuration-check evidence differs; never overwrite")
    else:
        with destination.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"scenes": len(rows), "all_configurations_equal": all(r["status"] == "PASS" for r in rows),
                      "all_R1_parent_hashes_equal": all(r["p3_parent_identity_status"] == "PASS" for r in rows)}))

if __name__ == "__main__":
    main()
