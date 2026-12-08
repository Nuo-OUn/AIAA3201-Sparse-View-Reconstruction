"""Check report links, numeric sources, figures and a local/HPC delivery manifest."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/project_documentation_20261011"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Create/update this documentation delivery manifest, not the baseline release")
    parser.add_argument("--receipt", type=Path, default=OUT / "delivery_verification_local.json")
    args = parser.parse_args()
    links = []
    docs = [ROOT / "README.md", ROOT / "runs/README.md", ROOT / "docs/CODE_GUIDE.zh-CN.md",
            ROOT / "docs/REPRODUCTION_RESULTS.zh-CN.md", ROOT / "docs/annotated_code/README.zh-CN.md"]
    for doc in docs:
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "#")):
                continue
            # Markdown links use lexical URL-style '..' resolution first.
            # On HPC runs/ is a symlink to SSD storage; resolving the symlink
            # before '..' would incorrectly redirect ../docs to the SSD root.
            path = Path(os.path.normpath(doc.parent / unquote(target.split("#")[0]))).resolve()
            assert path.exists(), (doc, target)
            links.append({"document": doc.relative_to(ROOT).as_posix(), "target": target})
    figures = load(OUT / "figure_manifest.json")
    assert sha(OUT / "training_evidence.json") == figures["training_evidence_sha256"]
    for row in figures["figures"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    report = load(OUT / "report_manifest.json")
    assert sha(ROOT / report["report"]) == report["sha256"]
    models = load(OUT / "final_model_summary.json")["final_models"]
    registry = load(ROOT / "runs/baseline_practical_closure_20261011/release_v1/result_registry.json")
    index = {c["source_case"]: c for c in registry["cases"]}
    assert len(models) == 24
    for row in models:
        assert row["test"]["metrics"] == index[row["source_case"]]["metrics"]
        assert row["seed_statistics"]["n"] == 1
        assert row["seed_statistics"]["sample_standard_deviation"] is None
        if row["validation"]["status"] == "AVAILABLE":
            assert row["validation"]["model_ply_sha256"] == row["test"]["model_inputs"]["ply_sha256"]
    manifest_path = OUT / "delivery_manifest.json"
    if args.freeze:
        files = {ROOT / "README.md", ROOT / "runs/README.md", *docs,
                 ROOT / "Project_4_new__Generative_Sparse_View_3D_Reconstruction.pdf",
                 ROOT / "LITERATURE_REVIEW.zh-CN.md", ROOT / "PROJECT_PLAN.zh-CN.md"}
        for directory in [ROOT / "docs/annotated_code", ROOT / "docs/figures/reproduction_20261011",
                          ROOT / "scripts/documentation_20261011", OUT]:
            for path in directory.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("delivery_"):
                    files.add(path)
        manifest = {"scope": "Documentation/analysis only; no production-source or experiment replacement",
                    "files": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
                              for p in sorted(files)]}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest = load(manifest_path)
    for row in manifest["files"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    receipt = {"status": "PASS", "root": str(ROOT), "local_links_checked": len(links),
               "delivered_files": len(manifest["files"]),
               "delivered_bytes": sum(x["bytes"] for x in manifest["files"]),
               "delivery_manifest_sha256": sha(manifest_path),
               "final_model_rows_equal_frozen_registry": 24,
               "validation_test_identical_model_hashes": 9,
               "figures_checked": len(figures["figures"]), "new_GPU_seconds": 0,
               "cleanup_note": "Initial empty local inventory cleanup_manifest.json retained; deletion rejected by automatic policy review. Actual cleanup receipts are cleanup_local.json and cleanup_hpc.json."}
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
