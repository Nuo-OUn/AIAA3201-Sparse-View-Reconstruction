"""Inventory, then optionally remove only source-backed Python bytecode.

No recursive deletion, no vendor/environment/data/result cleanup. The retained
source and its hash make each removed cache explicitly reproducible.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new receipt path; do not overwrite cleanup history")
    files, directories = [], []
    for base in ("p4", "scripts", "tests"):
        for folder in (ROOT / base).rglob("__pycache__"):
            if folder.is_symlink() or not folder.is_dir():
                continue
            folder.resolve().relative_to(ROOT)
            directories.append(folder)
            for path in folder.iterdir():
                if path.is_symlink() or not path.is_file() or path.suffix != ".pyc":
                    continue
                source = folder.parent / (path.name.split(".")[0] + ".py")
                if not source.is_file():
                    continue
                path.resolve().relative_to(ROOT)
                source.resolve().relative_to(ROOT)
                files.append({"path": path.relative_to(ROOT).as_posix(),
                              "bytes": path.stat().st_size, "sha256": sha(path),
                              "retained_source": source.relative_to(ROOT).as_posix(),
                              "source_sha256": sha(source)})
    receipt = {"workspace": str(ROOT), "scope": "p4/scripts/tests source-backed pyc only",
               "files": files, "bytes": sum(x["bytes"] for x in files),
               "count": len(files), "removed_empty_directories": [], "deleted": False,
               "preserved": ["all source", "configs", "data", "weights", "logs", "runs", "envs", "vendor", ".cache"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if args.apply:
        for row in files:
            path, source = ROOT / row["path"], ROOT / row["retained_source"]
            assert sha(path) == row["sha256"] and sha(source) == row["source_sha256"]
            path.unlink()
        for folder in directories:
            if not any(folder.iterdir()):
                folder.rmdir()
                receipt["removed_empty_directories"].append(folder.relative_to(ROOT).as_posix())
        receipt["deleted"] = True
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("count", "bytes", "removed_empty_directories", "deleted")}))


if __name__ == "__main__":
    main()
