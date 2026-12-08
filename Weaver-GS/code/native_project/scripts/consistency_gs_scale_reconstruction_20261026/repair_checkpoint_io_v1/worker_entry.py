import runpy
from .common import verify_repair, checked, write
from .policy import install

if __name__ == '__main__':
    verify_repair()
    from scripts.gsfixer_reproduction_20261012.runtime import runner
    install(runner, checked, write)
    # Preserve original early signal latch, camera checks and all training code.
    runpy.run_module('scripts.consistency_gs_scale_reconstruction_20261026.worker_entry', run_name='__main__')
