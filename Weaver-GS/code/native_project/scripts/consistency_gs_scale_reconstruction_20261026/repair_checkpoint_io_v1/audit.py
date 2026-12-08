"""Allocated CPU check of the failed attempt, full checkpoint, and all cached clips."""
import os
import sys
from .common import *


def run():
    assert os.environ.get('SLURM_JOB_ID'), 'Run this check in a CPU allocation'
    verify_repair()
    sys.path.insert(0, str(SOURCE))
    import torch
    torch.set_num_threads(2)
    task = 'S2-KITTI360-0000-0128-0367__W5_A'
    output = RUN / 'cases' / task
    envelope = read(RUN / 'control/envelopes/13343252_7.json')
    assert envelope['status'] == 'FAILED' and envelope['code'] == 1
    assert envelope['slurm_numeric_job_id'] == '13344827'
    failures = list((output / 'failures').glob('13344827_*.json'))
    assert len(failures) == 1
    failure = read(failures[0])
    assert failure['error'] == "RuntimeError('Checkpoint exceeded reserved exit margin: 210.9s')"
    ptr = read(output / 'latest_checkpoint.json')
    assert ptr['sha256'] == '4741924fb11cb8ac49a625209791cf498b6661ddb85b32cb441e2ec02eeccf85'
    payload = torch.load(checked(ptr), map_location='cpu', weights_only=False)
    runtime = payload['runtime']
    assert runtime['iteration'] == 21000 and runtime['optimizer_updates'] == 20935
    assert runtime['phase'] == 'training' and runtime['schedule_index'] == 2
    assert len(runtime['completed_clip_seconds']) == 14
    assert payload['reason'] == 'periodic_training'
    assert payload['provenance']['protocol_sha256'] == digest(RUN / 'protocol.json')
    assert payload['provenance']['source_freeze_sha256'] == digest(RUN / 'planning/source_freeze.json')
    assert payload['provenance']['case'] == read(RUN / 'planning/cases.json')[7]
    assert payload['provenance']['models'] == read(RUN / 'planning/models.json')['W5_A']
    for key in ('gaussians', 'loaders', 'regset', 'rng', 'ema_loss_for_log', 'ema_Ll1depth_for_log'):
        assert key in payload
    clip_receipts = sorted((output / 'clip_receipts').glob('*.json'))
    assert len(clip_receipts) == 14
    for receipt in clip_receipts:
        rec = read(receipt)
        assert rec['status'] == 'PASS' and rec['frames'] == 49
        checked(rec['clip']); checked(rec['video'])
    for clip in runtime['clips']:
        checked(clip)
    rec = dict(status='PASS', task=task, index=7, iteration=21000,
               checkpoint=ptr, completed_clips=14, current_round_cache_count=len(runtime['clips']),
               optimizer_updates=runtime['optimizer_updates'], protocol_sha256=digest(RUN/'protocol.json'),
               envelope=pointer(RUN/'control/envelopes/13343252_7.json'), failure=pointer(failures[0]),
               job_id=os.environ['SLURM_JOB_ID'], utc=utc(),
               claim='Full checkpoint hash/deserialization and clip hashes; actual CUDA state restore remains required')
    write(REPAIR / 'checkpoint_audit.json', rec)
    print(json.dumps(rec))


if __name__ == '__main__':
    run()
