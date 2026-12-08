from ..common import *

REPAIR = RUN / 'repair_checkpoint_io_v1'


def verify_repair():
    verify_freeze()
    for relative, sha in read(REPAIR / 'source_freeze.json')['files'].items():
        assert digest(ROOT / relative) == sha, relative


def authorization():
    verify_repair()
    record = read(REPAIR / 'authorization.json')
    audit = read(checked(record['audit']))
    assert audit['status'] == 'PASS' and audit['iteration'] == 21000
    assert audit['checkpoint'] == read(RUN / 'cases' / audit['task'] / 'latest_checkpoint.json')
    return audit
