"""Copy a small, predeclared set of existing renders; never render or train.

Run on HPC with Python's standard library. Each scene uses the middle filename
of the approved test membership, chosen without looking at its image or score.
The original files stay in place. A hash manifest binds every display image.
"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "runs/project_documentation_20261011/qualitative"
REGISTRY = ROOT / "runs/baseline_practical_closure_20261011/release_v1/result_registry.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    rows = []
    chosen = {}
    for case in load(REGISTRY)["cases"]:
        group = case["comparison_group"].split("/")[0]
        if group == "Part3_paired_closure" and case["iteration"] != 13000:
            continue
        scene = case["scene"]
        summary_path = ROOT / case["verified_summary_path"]
        summary = load(summary_path)
        names = sorted(summary["test_names"])
        name = names[len(names) // 2]
        if scene in chosen:
            assert chosen[scene] == name
        chosen[scene] = name
        frame = next(x for x in load(summary_path.with_name("per_frame.json")) if x["image_name"] == name)
        key = case["display_name"].replace("+", "_").replace("@", "_")
        source = ROOT / case["source_case"] / frame["render_path"]
        relative = f"assets/{scene}/{key}.png"
        target = DEST / relative
        assert digest(source) == frame["render_sha256"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert digest(target) == digest(source), target
        else:
            shutil.copyfile(source, target)
        rows.append({"scene": scene, "group": group, "method": case["display_name"],
                     "image_name": name, "source": str(source.relative_to(ROOT)),
                     "display_path": relative, "sha256": digest(target),
                     "test_summary": case["verified_summary_path"],
                     "test_summary_sha256": digest(summary_path), "per_frame": frame})
    for scene, name in chosen.items():
        # Processed held-out RGB has the same bytes used by the frozen evaluator.
        source = ROOT / "data/prepared" / scene / "test/images" / name
        expected = {x["per_frame"]["target_sha256"] for x in rows if x["scene"] == scene}
        assert expected == {digest(source)}
        target = DEST / f"assets/{scene}/reference.png"
        if target.exists():
            assert digest(target) == digest(source)
        else:
            shutil.copyfile(source, target)
        rows.append({"scene": scene, "method": "reference", "image_name": name,
                     "source": str(source.relative_to(ROOT)),
                     "display_path": str(target.relative_to(DEST)).replace("\\", "/"),
                     "sha256": digest(target)})
    receipt = {"selection": "sorted(approved_test_names)[len(names)//2], before viewing scores/images",
               "source_registry": str(REGISTRY.relative_to(ROOT)).replace("\\", "/"),
               "source_registry_sha256": digest(REGISTRY), "selected_names": chosen,
               "images": rows, "image_count": len(rows),
               "bytes": sum((DEST / x["display_path"]).stat().st_size for x in rows),
               "GPU_seconds": 0, "metrics_recomputed": False}
    (DEST / "manifest.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("selected_names", "image_count", "bytes", "GPU_seconds")}))


if __name__ == "__main__":
    main()
