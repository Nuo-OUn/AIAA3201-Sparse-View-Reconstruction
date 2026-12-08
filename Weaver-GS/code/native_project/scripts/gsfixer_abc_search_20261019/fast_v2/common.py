"""Small bookkeeping helpers; importing this module never loads a model."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE_RUN = ROOT / "runs/gsfixer_abc_search_20261019"
RUN = BASE_RUN / "fast_v2"
LEDGER = BASE_RUN / "control/jobs.json"
OLD = ROOT / "runs/gsfixer_reproduction_20261012"
SOURCE = ROOT / "vendor/gsfixer_20261012/project_v1/Reconstruction"
SCENES = ("Waymo-405841", "DL3DV-2", "Re10k-1")
MASKS = {"R": (0, 0, 0), "F": (1, 1, 1), "A": (1, 0, 0),
         "G": (0, 1, 0), "AG": (1, 1, 0), "H": (.5, .5, .5)}
PARAMS = {"_xyz": "G", "_features_dc": "A", "_features_rest": "A",
          "_scaling": "G", "_rotation": "G", "_opacity": "O"}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def pointer(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": digest(path), "bytes": path.stat().st_size}

def utc():
    return datetime.now(timezone.utc).isoformat()

def checked(item):
    p = Path(item["path"])
    if p.stat().st_size != item["bytes"] or digest(p) != item["sha256"]:
        raise ValueError(f"Frozen artifact changed: {p}")
    return p

def native_imports():
    """Follow native import order, without importing any generation package."""
    import sys
    sys.path.insert(0, str(SOURCE))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TORCH_HOME=str(ROOT / ".cache/torch"))
    import utils.loss_utils
    import gaussian_renderer
    from datasets.gaussian_model import GaussianModel
    from utils.camera_utils import Camera, SampleCamera
    assert not any(n == "gsfixer" or n.startswith("gsfixer.") for n in sys.modules)
    return GaussianModel, Camera, SampleCamera, gaussian_renderer.render
