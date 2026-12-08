"""Small CPU-safe bookkeeping for the independent TeachGS chain."""
from pathlib import Path
from scripts.gsfixer_abc_search_20261019.fast_v2.common import (
    ROOT, SOURCE, read, write, digest, pointer, checked, utc, native_imports,
)

RUN = ROOT/'runs/teachgs_20261020'
SCENES = ('Re10k-1', 'Waymo-405841')
OLD = ROOT/'runs/gsfixer_attribution_20261019'


def verify_freeze():
    freeze = read(RUN/'planning/code_freeze.json')
    assert digest(RUN/'protocol.json') == freeze['protocol_sha256']
    for name, sha in freeze['files'].items():
        assert digest(ROOT/name) == sha, ('Frozen source changed', name)
    return freeze
