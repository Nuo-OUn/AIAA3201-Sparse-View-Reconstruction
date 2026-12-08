"""Read-only comparison of already saved C1/C2 R1 generated RGBs."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    rows = []
    for scene in ("Waymo-405841", "DL3DV-2", "Re10k-1"):
        root = ROOT / "runs/part3" / scene / "seed2026"
        a, b = root / "C1/R1", root / "C2/R1"
        ga = json.loads((a / "generation/generated.json").read_text())
        gb = json.loads((b / "generation/generated.json").read_text())
        ra = json.loads((a / "rendering/rendered.json").read_text())
        rb = json.loads((b / "rendering/rendered.json").read_text())
        for va, vb in zip(ga["views"], gb["views"]):
            x = np.asarray(Image.open(a / "generation" / va["rgb"]), dtype=np.int16)
            y = np.asarray(Image.open(b / "generation" / vb["rgb"]), dtype=np.int16)
            d = np.abs(x - y)
            rows.append({"scene": scene, "query": va["id"], "seeds_equal": va["seed"] == vb["seed"],
                         "K_and_pose_equal": va["K"] == vb["K"] and va["w2c"] == vb["w2c"],
                         "all_render_input_file_hashes_equal": ra["files"] == rb["files"],
                         "generated_png_hash_equal": ga["files"][va["rgb"]] == gb["files"][vb["rgb"]],
                         "max_abs_uint8": int(d.max()), "mean_abs_uint8": float(d.mean()),
                         "differing_channels_fraction": float((d > 0).mean()),
                         "source_manifests": [str(p.relative_to(ROOT)) for p in (a / "generation/generated.json", b / "generation/generated.json", a / "rendering/rendered.json", b / "rendering/rendered.json")]})
    output = ROOT / "runs/baseline_foundation_20261007/fusion/saved_generation_comparison.json"
    with output.open("x") as f:
        json.dump({"scope": "descriptive saved-output comparison, no new model execution and no accuracy gate", "rows": rows,
                   "interpretation": "Same seed/input receipts did not produce byte-identical C1/C2 RGB. Cause unverified; possible inference numerical nondeterminism. New controlled degeneration uses one identical copied RGB set.",
                   "no_original_mutation": True}, f, indent=2)
    print(str(output))


if __name__ == "__main__":
    main()
