"""Select the same-source sm80 rasterizer, including fresh child processes.

The original environment contains an sm86 build used on A40. Do not replace it:
only these authorized A800 reconstruction allocations use the isolated build.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
REPAIR = ROOT / 'runs/gsfixer_multimode_reconstruction_20261023/repair_a800_v1'


def activate(repair=REPAIR):
    repair = Path(repair)
    manifest = json.loads((repair / 'overlay_manifest.json').read_text())
    assert manifest['architecture'] == '8.0' and manifest['source_unchanged'] is True
    overlay = repair / 'overlay'
    for rel, expected in manifest['files'].items():
        assert hashlib.sha256((overlay / rel).read_bytes()).hexdigest() == expected, rel
    for name, module in list(sys.modules.items()):
        if name == 'diff_gaussian_rasterization' or name.startswith('diff_gaussian_rasterization.'):
            assert Path(module.__file__).resolve().is_relative_to(overlay.resolve()), 'Wrong rasterizer already imported'
    sys.path.insert(0, str(overlay))
    paths = [str(overlay), str(ROOT)] + os.environ.get('PYTHONPATH', '').split(os.pathsep)
    os.environ['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    spec = importlib.util.find_spec('diff_gaussian_rasterization')
    assert spec and Path(spec.origin).resolve().is_relative_to(overlay.resolve())
    return manifest


def main():
    assert len(sys.argv) >= 3 and sys.argv[1] == '--module'
    module = sys.argv[2]
    assert module in {
        'scripts.gsfixer_multimode_reconstruction_20261023.worker',
        'scripts.gsfixer_multimode_weight_sweep_20261023.worker',
    }
    activate()
    sys.argv = [module] + sys.argv[3:]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
