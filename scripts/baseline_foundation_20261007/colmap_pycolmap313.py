"""Read-only Camera.model_name alias for pycolmap 3.13's model.name enum.

Preserve the predeclared audit, thresholds and initial failing implementation.
The added property exposes existing enum metadata; no camera math is changed.
"""
import importlib.util
from pathlib import Path
import pycolmap

path = Path(__file__).with_name("colmap_checks.py")
spec = importlib.util.spec_from_file_location("frozen_colmap_checks", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
receipt = {"wrapper_sha256":m.sha(__file__), "frozen_audit_sha256":m.sha(path),
           "criteria_sha256":m.sha(m.OUT/"criteria.json"), "pycolmap_version":pycolmap.__version__,
           "reason":"Initial CPU attempt failed before scene result publication: Camera has model.name, not model_name in 3.13.0.",
           "change":"Read-only model_name property returns existing model.name enum; no numerical or data change.",
           "thresholds_unchanged":True}
m.save(m.OUT/"pycolmap313_compatibility.json",receipt)
if pycolmap.__version__ != "3.13.0" or hasattr(pycolmap.Camera,"model_name"):
    raise RuntimeError("Unexpected pycolmap API; review compatibility rather than guessing")
pycolmap.Camera.model_name = property(lambda self:self.model.name)
m.main()
