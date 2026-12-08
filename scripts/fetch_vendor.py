"""Clone only the source and CUDA submodules required for Part 1."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json

REPOS = {
    "gaussian-splatting": "https://github.com/graphdeco-inria/gaussian-splatting.git",
    "vggt": "https://github.com/facebookresearch/vggt.git",
    "vggt-omega": "https://github.com/facebookresearch/vggt-omega.git",
}


def main():
    lock_path = ROOT / "configs/vendor-lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    for name, url in REPOS.items():
        target = ROOT / "vendor" / name
        if not (target / ".git").is_dir():
            subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)
            if name in lock:
                subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", lock[name]["commit"]], check=True)
                subprocess.run(["git", "-C", str(target), "checkout", "--detach", lock[name]["commit"]], check=True)
        if name in lock:
            current = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
            if current != lock[name]["commit"]:
                raise RuntimeError(f"Vendor commit drift: {name}")
        else:
            lock[name] = {"url": url, "commit": subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()}
            atomic_json(lock_path, lock)
        if name == "gaussian-splatting":
            for module in ("diff-gaussian-rasterization", "simple-knn"):
                subprocess.run(["git", "-C", str(target), "submodule", "update", "--init", "--recursive", "--depth", "1", "submodules/" + module], check=True)
    print(json.dumps(lock, indent=2), flush=True)


if __name__ == "__main__":
    main()
