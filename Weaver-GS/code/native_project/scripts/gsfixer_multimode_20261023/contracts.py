"""The original 16-pair experiment uses the same native training contracts."""
if (__package__ or "").rpartition(".")[0]:
    from ..consistency_gs_scale_20261025 import contracts as _shared
else:
    # Native workers also load this module by filename or with scripts/ on sys.path.
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "consistency_gs_scale_20261025" / "contracts.py"
    spec = spec_from_file_location("weaver_native_training_contracts", path)
    _shared = module_from_spec(spec)
    spec.loader.exec_module(_shared)

modes = _shared.modes
common_indices = _shared.common_indices
noisy_target = _shared.noisy_target
clean_estimate = _shared.clean_estimate
consistency = _shared.consistency


def schedule(pair_ids, seed=20261023):
    assert len(pair_ids) == 16
    return _shared.schedule(pair_ids, seed)
