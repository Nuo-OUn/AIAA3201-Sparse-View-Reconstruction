"""Narrow hardware amendment for the user-authorized Phase III G1 transfer."""
import os
from pathlib import Path
from scale399_training import read, checked, digest


def authorization(spec_path=None):
    path = os.environ.get('QSS_PHASE3_HARDWARE_AUTHORIZATION')
    if not path:
        raise RuntimeError('No Phase III hardware amendment')
    a = read(path)
    if (a.get('status') != 'AUTHORIZED' or a.get('cluster') != 'phase3'
            or a.get('task_id') != 'train/G1' or a.get('gpu_family') != 'H100'
            or a.get('gpus') != 4 or a.get('release') != str(Path(__file__).resolve().parent)
            or not os.environ.get('SLURMD_NODENAME', '').startswith('ACD')
            or not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID')):
        raise RuntimeError('Phase III amendment does not match this release/allocation')
    spec = checked(a['spec'])
    if spec_path is not None and digest(spec_path) != a['spec']['sha256']:
        raise RuntimeError('Phase III task specification changed')
    runtime = read(checked(a['runtime_probe']))
    if (runtime.get('status') != 'PASS' or runtime.get('gpu', '').find('H100') < 0
            or runtime.get('compute_capability') != [9, 0]):
        raise RuntimeError('H100 runtime not validated')
    paired = read(checked(a['paired_initialization']))
    if paired.get('status') != 'PASS' or paired.get('model') != 'W0':
        raise RuntimeError('Missing verified W0 initialization')
    original = read(spec)
    if original.get('model') != 'G1' or original.get('task_id') != 'train/G1':
        raise RuntimeError('Hardware amendment limited to the original G1 task')
    return a


def verify_initialization(identity):
    a = authorization()
    paired = read(checked(a['paired_initialization']))
    for key in ('initial_hash', 'seed', 'global_conditions', 'global_video_versions',
                'world_size', 'lr', 'consistency_weight', 'schedule_sha256',
                'data_sha256', 'protocol_sha256', 'dependency_sources',
                'official_weights_content_sha256'):
        if identity.get(key) != paired.get(key):
            raise RuntimeError('Phase III/Phase II paired initialization differs: ' + key)

