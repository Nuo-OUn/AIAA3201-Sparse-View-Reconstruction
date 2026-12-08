"""Execute the unchanged candidate/feature worker through the admitted H100 runtime."""
import ast
import inspect
from pathlib import Path
import sys


def configure_source(source):
    from phase3_native_runtime import rewrite_device_guard

    return rewrite_device_guard(
        source, ast.NotIn,
        'Expected exactly one feature hardware guard',
        'Feature scientific source changed',
    )


def install(spec):
    from phase3_reconstruction import install as native_install
    # Installs the same-source sm90 extension and patches the original allocated
    # guard before inference's `from common import *` binds that function.
    native_install(spec)
    import importlib
    common=importlib.import_module("scripts.consistency_gs_scale_20261025.common")
    inference=importlib.import_module("scripts.consistency_gs_scale_20261025.inference")
    inference.allocated=common.allocated
    import scale399_features as worker
    exec(compile(configure_source(inspect.getsource(worker.configure)), worker.__file__, 'exec'), worker.__dict__)
    worker.__file__=str(Path(__file__).resolve())
    return worker


if __name__=='__main__':
    from scale399_qss import read, require_execution
    action,path=sys.argv[1:]
    require_execution(path,'feature_specs')
    if action not in ('candidate-and-feature','candidate-training','feature-training','export-reference'):
        raise ValueError('Unsupported H100 feature action')
    raise SystemExit(install(read(path)).run(action,path))
