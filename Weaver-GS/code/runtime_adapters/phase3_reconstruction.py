"""Execute the admitted reconstruction on one H100; keep native math unchanged."""
import ast
import importlib
import json
import os
from pathlib import Path
import sys


def hardware_source(source):
    from phase3_native_runtime import rewrite_device_guard

    return rewrite_device_guard(
        source, ast.In,
        'Expected exactly one native A800 execution guard',
        'Change beyond the hardware guard',
    )


def install(spec):
    import torch
    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('One cgroup-bound H100 is required')
    sys.path.insert(0, spec['project_root'])
    from phase3_native_runtime import activate_raster
    activated = []
    def activate():
        if not activated:
            activated.append(activate_raster())
        # Native p4 and GS adapters call activate repeatedly. The isolated
        # binding is idempotent only while every imported raster module stays
        # inside the same validated overlay.
        root = Path('/workspace/accelerator/exp/ConsistencyGS/qss_phase3_20261111/runtime/raster_sm90/overlay').resolve()
        for name, module in list(sys.modules.items()):
            if name == 'diff_gaussian_rasterization' or name.startswith('diff_gaussian_rasterization.'):
                if not Path(module.__file__).resolve().is_relative_to(root):
                    raise RuntimeError('Foreign raster module after binding')
        return activated[0]
    entry = importlib.import_module('scripts.gsfixer_multimode_reconstruction_20261023.repair_a800_v1.entry')
    entry.activate = activate
    activate()
    common = importlib.import_module('scripts.consistency_gs_scale_20261025.common')
    import inspect
    exec(compile(hardware_source(inspect.getsource(common.allocated)), common.__file__, 'exec'), common.__dict__)
    import scale399_reconstruction as native
    from scale399_empty_split_adapter import install as install_empty_split_guard
    install_empty_split_guard(native)
    from scale399_case_identity import install as install_case_identity
    install_case_identity(native)
    original = native.transform_worker
    def transform(source, counts, **kwargs):
        result=hardware_source(original(source, counts, **kwargs))
        if not kwargs.get('reference'):
            from phase3_final_evaluation_recovery import transform as terminal_transform
            result=terminal_transform(result)
        return result
    native.transform_worker = transform
    # The envelope's independent p4/cold-resume processes must enter this same
    # hardware adapter, not lose it when starting a fresh interpreter.
    native.__file__ = str(Path(__file__).resolve())
    sys.modules['scale399_reconstruction'] = native
    print(json.dumps(dict(stage='H100_NATIVE_BINDING', pid=os.getpid(),
                          changes=['hardware guard', 'same-source sm90 binary', 'fresh-process entry'],
                          optimizer_loss_sampling_unchanged=True)), flush=True)
    return native


if __name__ == '__main__':
    from scale399_qss import read, require_execution
    action, path = sys.argv[1:]
    require_execution(path, 'reconstruction_specs')
    spec = read(path)
    native = install(spec)
    raise SystemExit(native.run(action, path))
