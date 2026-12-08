"""Paired, repair-only G1/W0 training; import and planning never launch compute.

Reuse the admitted model, LoRA injection, conditioning, diffusion targets and
AdamW implementation. Only scheduling, distributed gradient averaging and
checkpoint ownership differ from consistency_gs_scale_20261025.training.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

VIEWS = (3, 6, 9)
STAGES = (7000, 17000, 27000)
UPDATES = 1000
GLOBAL_CONDITIONS = 4
REQUIRED_SOURCES = {
    'scripts/consistency_gs_scale_20261025/training.py',
    'scripts/consistency_gs_scale_20261025/common.py',
    'scripts/consistency_gs_scale_20261025/contracts.py',
    'scripts/tracegs_reproduction_20261021/adapters.py',
    'scripts/tracegs_reproduction_20261021/pilot.py',
    'scripts/teachgs_20261020/controller.py',
    'scripts/gsfixer_joint_denoising_20261021/common.py',
}
REQUIRED_DEPENDENCIES = {'diffusers.schedulers.scheduling_ddim', 'diffusers.configuration_utils',
                         'gsfixer.cogvideo.crosstransformer3d'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def checked(ptr):
    p = Path(ptr['path'])
    if p.stat().st_size != ptr['bytes'] or digest(p) != ptr['sha256']:
        raise ValueError(f'Artifact identity mismatch: {p}')
    return p


def validate_protocol(spec):
    if spec['model'] not in ('G1', 'W0'):
        raise ValueError('Only G1 and W0 are authorized')
    for key, expected in [('updates', UPDATES), ('global_conditions', GLOBAL_CONDITIONS)]:
        if spec[key] != expected:
            raise ValueError(f'{key} must be {expected}')
    world = spec.get('world_size', 4)
    if world not in (1, 2, 4) or world * spec.get('local_accumulation', 1) != 4:
        raise ValueError('world_size * local_accumulation must equal four conditions')
    if spec.get('consistency_weight', 0) != 0 or spec.get('learning_rate', 1e-5) != 1e-5:
        raise ValueError('Repair-only loss and original learning rate are fixed')
    if spec.get('seed', 20261023) != 20261023:
        raise ValueError('The paired historical training seed is fixed')
    return world


def build_schedule(pairs, training_scenes, seed=20261023):
    """4000 condition draws; all 112 x 3 x 3 cells covered before repeats.

    The same materialized schedule is consumed by BOTH models. Temporal mode
    mapping is the only difference; noise draws/timesteps/dropout stay paired.
    """
    scenes = sorted(training_scenes)
    if len(scenes) != 112 or len(set(scenes)) != 112:
        raise ValueError('Exactly 112 distinct training scene IDs required')
    cells = collections.defaultdict(list)
    for p in pairs:
        key = (p['scene'], int(p['view']), int(p['stage']))
        if key[0] not in scenes or key[1] not in VIEWS or key[2] not in STAGES:
            raise ValueError(f'Out-of-protocol training cell: {key}')
        cells[key].append(p['pair'])
    required = {(s, v, t) for s in scenes for v in VIEWS for t in STAGES}
    if set(cells) != required:
        raise ValueError(f'Missing training cells: {sorted(required - set(cells))[:8]}')
    rng = random.Random(seed)
    rng.shuffle(scenes)
    rows = []
    for i in range(UPDATES * GLOBAL_CONDITIONS):
        cycle, slot = divmod(i, len(scenes))
        scene = scenes[slot]
        view = VIEWS[(cycle + slot) % 3]
        stage = STAGES[(cycle // 3 + slot) % 3]
        options = sorted(cells[scene, view, stage])
        rows.append(dict(condition_index=i, update=i // 4 + 1, slot=i % 4,
                         pair=options[rng.randrange(len(options))], scene=scene,
                         view=view, stage=stage, parent_iteration=stage,
                         augmentation='reverse' if (cycle + slot) % 2 == 0 else 'nonuniform',
                         timestep=rng.randrange(1000),
                         noise_seeds=[rng.randrange(2**31), rng.randrange(2**31)],
                         text_dropout=rng.random() < .1, receiver=0))
    return dict(seed=seed, updates=UPDATES, global_conditions=4,
                rows=rows, source='paired original two-video repair schedule',
                condition_count=len(rows), video_versions=len(rows) * 2)


def local_rows(schedule, update, rank, world):
    if world not in (1, 2, 4) or not 0 <= rank < world or not 1 <= update <= UPDATES:
        raise ValueError('Invalid rank/world/update')
    rows = schedule['rows'][(update - 1) * 4:update * 4]
    if len(rows) != 4 or {r['update'] for r in rows} != {update}:
        raise ValueError('Corrupt global update boundary')
    return [copy.deepcopy(r) for r in rows[rank::world]]


def mode_pair(model, row):
    if model not in ('G1', 'W0') or row['augmentation'] not in ('reverse', 'nonuniform'):
        raise ValueError('Invalid paired arm')
    return ('normal', 'normal' if model == 'G1' else row['augmentation'])


def schedule_audit(schedule, manifest):
    rows = schedule['rows']
    if len(rows) != 4000 or schedule['video_versions'] != 8000:
        raise ValueError('1000 global updates must process 4000 conditions / 8000 videos')
    for i, row in enumerate(rows):
        if row['condition_index'] != i or row['update'] != i // 4 + 1 or row['slot'] != i % 4:
            raise ValueError('Schedule ordering mismatch')
        p = manifest['pairs'][row['pair']]
        if any(p[k] != row[k] for k in ('scene', 'view', 'stage')):
            raise ValueError('Schedule points at a different data cell')
        if p['scene'] not in manifest['train_scenes']:
            raise ValueError('Test/development scene entered training')
        if not (0 <= row['timestep'] < 1000) or len(row['noise_seeds']) != 2:
            raise ValueError('Invalid diffusion schedule')
    if len(set(manifest['train_scenes'])) != 112:
        raise ValueError('112 scenes required')
    if set(manifest['train_scenes']) & set(manifest.get('test_scenes', [])):
        raise ValueError('Train/test overlap')
    counts = collections.Counter(r['scene'] for r in rows)
    cells = collections.Counter((r['scene'], r['view'], r['stage']) for r in rows)
    if len(counts) != 112 or len(cells) != 1008 or max(counts.values()) - min(counts.values()) > 1:
        raise ValueError('Unbalanced or incomplete scene/view/stage coverage')
    return dict(status='PASS', conditions=4000, video_versions=8000,
                per_scene=dict(counts), per_view=dict(collections.Counter(r['view'] for r in rows)),
                per_stage=dict(collections.Counter(r['stage'] for r in rows)),
                cells=len(cells), cell_count_range=[min(cells.values()), max(cells.values())])


def validate_data_manifest(manifest):
    """Lightweight metadata gate; full tensor/provenance proof belongs to data preflight."""
    scenes = set(manifest['train_scenes'])
    if len(scenes) != 112 or scenes & set(manifest.get('test_scenes', [])):
        raise ValueError('Invalid 112/28 scene isolation')
    for pair, p in manifest['pairs'].items():
        if p['scene'] not in scenes or p['view'] not in VIEWS or p['stage'] not in STAGES:
            raise ValueError(f'Invalid training pair cell: {pair}')
        allowed = set(p['input_camera_ids'])
        if len(allowed) != p['view'] or set(p['modes']) != {'normal', 'reverse', 'nonuniform'}:
            raise ValueError(f'Incomplete sparse inputs or temporal modes: {pair}')
        for mode, rec in p['modes'].items():
            if not rec['reference_camera_ids'] or not set(rec['reference_camera_ids']) <= allowed:
                raise ValueError(f'Forbidden condition reference: {pair}/{mode}')
            if len(rec['camera_ids']) != 49 or rec['target_gt_in_condition'] or rec['gt_kind'] != 'exact_real_camera':
                raise ValueError(f'Invalid camera/GT contract: {pair}/{mode}')
            for key in ('condition', 'clean'):
                ptr = rec[key]
                if not {'path', 'sha256', 'bytes'} <= set(ptr) or len(ptr.get('sha256', '')) != 64 or ptr.get('bytes', 0) <= 0:
                    raise ValueError(f'Incomplete tensor pointer: {pair}/{mode}/{key}')
    return dict(status='PASS', pairs=len(manifest['pairs']), metadata_only=True)


def require_execution(spec, spec_path):
    """Explicit campaign release gate; imports and preparation cannot execute."""
    auth_path = os.environ.get('SCALE399_EXECUTION_AUTHORIZATION')
    if not os.environ.get('SLURM_JOB_ID') or not auth_path:
        raise RuntimeError('Training requires a Slurm allocation AND explicit campaign authorization')
    auth = read(auth_path)
    if auth.get('status') != 'AUTHORIZED' or digest(spec_path) not in auth.get('training_specs', []):
        raise RuntimeError('Training spec is not authorized')
    preflight = read(checked(spec['preflight']))
    if preflight.get('status') != 'PASS' or not preflight.get('official_base_verified'):
        raise RuntimeError('Official base / data preflight has not passed')
    weights = spec.get('official_weights_manifest')
    if not weights or preflight.get('official_weights_manifest_sha256') != weights['sha256']:
        raise RuntimeError('Official full-weight manifest is not bound to preflight')
    checked(weights)


def validate_official_weights(spec):
    """Hash the complete local base-model directory before model loading (rank0).

    Manifest fields: kind='official_gsfixer_pretrained', official_revision,
    model_root, files[{path,bytes,sha256}]. Paths must be the actual original
    GSFixer directory, with no omitted shard/config or added warm-start weights.
    """
    manifest = read(checked(spec['official_weights_manifest']))
    root = (Path(spec['project_root']) / 'weights/gsfixer_20261012/GSFixer').resolve()
    if manifest.get('kind') != 'official_gsfixer_pretrained' or not manifest.get('official_revision'):
        raise ValueError('Missing official pretrained checkpoint provenance')
    if Path(manifest['model_root']).resolve() != root:
        raise ValueError('Official model root changed')
    expected, content = set(), []
    for ptr in manifest.get('files', []):
        path = Path(ptr['path']).resolve()
        if not path.is_relative_to(root) or path in expected:
            raise ValueError('Invalid/duplicate official weight pointer')
        checked(ptr)
        expected.add(path)
        content.append((path.relative_to(root).as_posix(), ptr['bytes'], ptr['sha256']))
    actual = {p.resolve() for p in root.rglob('*') if p.is_file()}
    if not expected or actual != expected:
        raise ValueError('Official weight manifest does not cover the complete model directory')
    content_hash = hashlib.sha256(json.dumps(sorted(content), separators=(',', ':')).encode()).hexdigest()
    return dict(status='PASS', official_revision=manifest['official_revision'],
                content_sha256=content_hash, files=len(expected))


def validate_paired_initializations(g1, w0):
    """Publisher gate after both fresh initialization receipts are available."""
    if g1.get('model') != 'G1' or w0.get('model') != 'W0':
        raise ValueError('Expected G1/W0 initialization pair')
    for receipt in (g1, w0):
        if receipt.get('status') != 'PASS' or receipt.get('fresh_lora') is not True or receipt.get('optimizer_initial_entries') != 0:
            raise ValueError('Not a fresh initialization')
    for key in ('initial_hash', 'seed', 'global_conditions', 'global_video_versions', 'lr',
                'consistency_weight', 'schedule_sha256', 'data_sha256', 'protocol_sha256',
                'dependency_sources', 'official_weights_content_sha256'):
        if not g1.get(key) == w0.get(key) or key not in g1 or key not in w0:
            raise ValueError('Unpaired training initialization: ' + key)
    return dict(status='PASS', initial_hash=g1['initial_hash'],
                official_weights_content_sha256=g1['official_weights_content_sha256'])


def validate_checkpoint_contract(state, spec, initial_hash):
    identity = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if state.get('spec_identity_sha256') != identity:
        raise RuntimeError('Checkpoint contract changed; full training spec differs')
    expected = (spec['protocol_sha256'], spec['schedule']['sha256'], spec['data_manifest']['sha256'],
                spec.get('world_size', 4), initial_hash, spec['model'])
    actual = tuple(state[k] for k in ('protocol_sha256', 'schedule_sha256', 'data_sha256',
                                     'world_size', 'initial_hash', 'model'))
    if expected != actual:
        raise RuntimeError('Checkpoint contract changed; refusing resume')
    steps = state['completed_updates']
    if not 0 <= steps <= 1000 or len(state['records']) != steps or len(state['rank_rng']) != expected[3]:
        raise RuntimeError('Incomplete checkpoint progress or rank RNG')
    if steps and state['records'][-1]['global_optimizer_steps'] != steps:
        raise RuntimeError('Checkpoint record/update mismatch')


def envelope(spec_path):
    spec = read(spec_path)
    validate_protocol(spec)
    require_execution(spec, spec_path)
    import fcntl  # Linux allocation only; preparation imports remain portable.
    out = Path(spec['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'training_allocation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _envelope_locked(spec_path)


def _envelope_locked(spec_path):
    """Run torchrun inside an existing allocation; never invokes Slurm.

    torchrun converts nonzero child codes to exit1. A generation-bound terminal
    receipt lets this envelope distinguish deliberate 75/76 from real failures.
    """
    spec = read(spec_path)
    world = validate_protocol(spec)
    require_execution(spec, spec_path)
    out = Path(spec['output_dir'])
    restarts = 0
    deadline = str(time.time() + float(spec.get('wall_seconds', 9 * 3600)) - 300)
    active_launch = None
    def request_stop(*_):
        if active_launch is not None:
            atomic_json(out / 'stop_request.json', dict(launch=active_launch))
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    while True:
        launch = f'{os.environ["SLURM_JOB_ID"]}-{os.getpid()}-{time.time_ns()}'
        active_launch = launch
        env = dict(os.environ, SCALE399_TRAIN_LAUNCH=launch, SCALE399_TRAIN_DEADLINE=deadline)
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                   f'--nproc_per_node={world}', str(Path(__file__).resolve()), '--spec', str(spec_path),
                   '--execute-authorized', '--worker']
        status = subprocess.run(command, env=env).returncode
        if status:
            return status  # Never reinterpret a model/process failure as resumable.
        terminal = read(out / 'allocation_exit.json')
        if terminal['launch'] != launch or terminal['spec_sha256'] != digest(spec_path):
            raise RuntimeError('Missing/stale training terminal receipt')
        requested = terminal['requested_exit_code']
        if requested in (75, 76):
            checked(terminal['checkpoint'])
            if terminal['updates'] <= 0:
                raise RuntimeError('Refuse controlled continuation without actual saved progress')
        if requested == 76:
            if restarts or terminal['updates'] != 8:
                raise RuntimeError('Unexpected repeat of mandatory cold restart')
            restarts += 1
            continue
        if requested not in (0, 75):
            raise RuntimeError('Unexpected worker outcome')
        return requested


def run(spec_path):
    spec = read(spec_path)
    world = validate_protocol(spec)
    require_execution(spec, spec_path)
    if not os.environ.get('SCALE399_TRAIN_LAUNCH'):
        raise RuntimeError('Use the allocation envelope, not a bare training worker')
    # Set before the first CUDA context exists.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import gc
    import importlib
    import numpy as np
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if int(os.environ.get('WORLD_SIZE', '1')) != world:
        raise RuntimeError('torchrun world size differs from frozen effective batch')
    torch.cuda.set_device(local_rank)
    if 'A800' not in torch.cuda.get_device_name(local_rank):
        from phase3_hardware import authorization
        authorization(spec_path)
        if ('H100' not in torch.cuda.get_device_name(local_rank)
                or torch.cuda.get_device_capability(local_rank) != (9, 0)):
            raise RuntimeError('Expected an explicitly authorized H100')
    if world > 1:
        dist.init_process_group('nccl')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    seed = spec.get('seed', 20261023)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    project = Path(spec['project_root']).resolve()
    if not REQUIRED_SOURCES <= set(spec['science_sources']):
        raise ValueError('Historical model/repair/LoRA source identities not frozen')
    for relative, expected in spec['science_sources'].items():
        if digest(project / relative) != expected:
            raise ValueError(f'Historical source changed: {relative}')
    sys.path.insert(0, str(project))
    base = importlib.import_module('scripts.consistency_gs_scale_20261025.training')
    common = importlib.import_module('scripts.consistency_gs_scale_20261025.common')
    # Native model/condition math is reused, old run/single-GPU assertions are not.
    common.ROOT = base.ROOT = project
    common.SOURCE = project / 'vendor/gsfixer_20261012/project_v1/Reconstruction'
    # These import no model weights; verify the actual runtime dependency origins.
    common.native_imports()
    if not REQUIRED_DEPENDENCIES <= set(spec.get('dependency_sources', {})):
        raise ValueError('DDIM/model dependency source identities not frozen')
    for module_name, expected in spec['dependency_sources'].items():
        module = importlib.import_module(module_name)
        if digest(Path(module.__file__).resolve()) != expected:
            raise ValueError('Dependency source changed: ' + module_name)
    weight_admission = [None]
    if rank == 0:
        try:
            weight_admission[0] = validate_official_weights(spec)
        except Exception as error:
            weight_admission[0] = dict(status='FAIL', error=f'{type(error).__name__}: {error}')
    if world > 1:
        dist.broadcast_object_list(weight_admission, src=0)
    if weight_admission[0]['status'] != 'PASS':
        raise RuntimeError('Official base verification failed: ' + weight_admission[0]['error'])
    base.SEED = seed
    base.WEIGHTS = {'G1': 0., 'W0': 0.}
    manifest = read(checked(spec['data_manifest']))
    schedule = read(checked(spec['schedule']))
    validate_data_manifest(manifest)
    audit = schedule_audit(schedule, manifest)
    out = Path(spec['output_dir'])
    protocol_hash = spec['protocol_sha256']
    schedule_hash = spec['schedule']['sha256']
    data_hash = spec['data_manifest']['sha256']
    verified = set()

    def artifact(ptr):
        identity = (ptr['path'], ptr['sha256'], ptr['bytes'])
        if identity not in verified:
            checked(ptr); verified.add(identity)
        return Path(ptr['path'])

    # Trainer.__init__ uses only the first schedule pair to load DDIM config.
    original_read = base.read
    base.read = lambda p: [schedule['rows'][0]] if Path(p).name == f'schedule_{seed}.json' else original_read(p)

    class PairedTrainer(base.Trainer):
        def data(self, pair, mode):
            key = (pair, mode)
            if key not in self.input_cache:
                self.input_cache.clear()
                p = manifest['pairs'][pair]
                if p['scene'] not in manifest['train_scenes'] or p['scene'] in manifest.get('test_scenes', []):
                    raise ValueError('Forbidden training scene')
                rec = p['modes'][mode]
                allowed = set(p['input_camera_ids'])
                if len(allowed) != p['view'] or not set(rec['reference_camera_ids']) <= allowed:
                    raise ValueError('Condition reference outside allowed sparse inputs')
                if rec['target_gt_in_condition'] or rec['gt_kind'] != 'exact_real_camera':
                    raise ValueError('Invalid supervision/condition separation')
                c = torch.load(artifact(rec['condition']), map_location='cpu', weights_only=False)
                t = torch.load(artifact(rec['clean']), map_location='cpu', weights_only=False)
                if c['camera_ids'] != t['camera_ids'] or c['camera_ids'] != rec['camera_ids']:
                    raise ValueError('Physical camera identities differ')
                if len(c['camera_ids']) != 49 or 'real RGB' not in t['kind']:
                    raise ValueError('Expected 49 frames and genuine RGB supervision')
                self.input_cache[key] = c, t['clean']
            return self.input_cache[key]

    native = PairedTrainer(0.)
    opt = base.optimizer(native.params)
    hashes = [None] * world
    if world > 1:
        dist.all_gather_object(hashes, native.initial_hash)
    else:
        hashes[0] = native.initial_hash
    if len(set(hashes)) != 1 or opt.state:
        raise RuntimeError('Ranks did not start from identical fresh LoRA/AdamW')
    identity = dict(status='PASS', model=spec['model'], initial_hash=native.initial_hash,
                    fresh_lora=True, official_base=spec['preflight'], seed=seed,
                    official_weights_content_sha256=weight_admission[0]['content_sha256'],
                    spec_sha256=digest(spec_path), protocol_sha256=protocol_hash, data_sha256=data_hash,
                    spec=dict(path=str(Path(spec_path).resolve()), bytes=Path(spec_path).stat().st_size, sha256=digest(spec_path)),
                    dependency_sources=spec['dependency_sources'],
                    global_conditions=4, global_video_versions=8, world_size=world,
                    lr=1e-5, consistency_weight=0., schedule_sha256=schedule_hash,
                    optimizer_initial_entries=0, source=spec['science_sources'])
    if os.environ.get('QSS_PHASE3_HARDWARE_AUTHORIZATION'):
        from phase3_hardware import verify_initialization
        verify_initialization(identity)
    if rank == 0:
        if (out / 'initialization.json').exists() and read(out / 'initialization.json') != identity:
            raise RuntimeError('Output directory belongs to a different training identity')
        atomic_json(out / 'initialization.json', identity)
        atomic_json(out / 'schedule_audit.json', audit)
        # The other model's publisher may validate paired step0 before either
        # training run finishes. Expose only this new campaign receipt.
        from scale399_artifacts import expose_new_campaign_artifacts
        initial_path = out / 'initialization.json'
        expose_new_campaign_artifacts({'initialization':dict(path=str(initial_path),
            bytes=initial_path.stat().st_size, sha256=digest(initial_path)),
            'producer_spec':identity['spec']}, out.parents[1])
    if world > 1:
        dist.barrier()

    completed, records, seconds = 0, [], 0.
    resumed = (out / 'checkpoint.json').exists()
    if resumed:
        receipt = read(out / 'checkpoint.json')
        state = torch.load(checked(receipt['checkpoint']), map_location='cpu', weights_only=False)
        validate_checkpoint_contract(state, spec, native.initial_hash)
        base.ad.load_role(native.model, 'warm', state['adapter'])
        opt.load_state_dict(copy.deepcopy(state['optimizer']))
        completed, records, seconds = state['completed_updates'], state['records'], state['seconds']
        if completed and {int(v['step']) for v in opt.state.values()} != {completed}:
            raise RuntimeError('Checkpoint optimizer/update disagreement')
        if base.fingerprint(base.ad.export_role(native.model, 'warm')) != base.fingerprint(state['adapter']):
            raise RuntimeError('Adapter restore changed tensor values')
        if base.fingerprint(base.tree(opt.state_dict())) != base.fingerprint(state['optimizer']):
            raise RuntimeError('AdamW restore changed tensor values')
        base.rng_restore(state['rank_rng'][rank])
        if base.fingerprint(base.rng_state()) != base.fingerprint(state['rank_rng'][rank]):
            raise RuntimeError('Rank RNG restore differs')
        if rank == 0:
            atomic_json(out / 'cold_restore_pass.json', dict(status='PASS', exact=True,
                model=spec['model'], updates=completed, pid=os.getpid(), world_size=world,
                checkpoint=receipt['checkpoint'], optimizer=True, adapter=True, all_rank_rng=True))
        del state

    stop_requested = False
    def stop_signal(*_):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGUSR1, stop_signal)
    deadline = float(os.environ['SCALE399_TRAIN_DEADLINE'])

    def terminal(code):
        if rank == 0:
            atomic_json(out / 'allocation_exit.json', dict(launch=os.environ['SCALE399_TRAIN_LAUNCH'],
                requested_exit_code=code, updates=completed, spec_sha256=digest(spec_path),
                checkpoint=read(out / 'checkpoint.json')['checkpoint'], job=os.environ['SLURM_JOB_ID']))
        if world > 1:
            dist.barrier(); dist.destroy_process_group()
        return 0

    def save(reason):
        rngs = [None] * world
        if world > 1:
            dist.all_gather_object(rngs, base.rng_state())
        else:
            rngs[0] = base.rng_state()
        if rank == 0:
            state = dict(adapter=base.ad.export_role(native.model, 'warm'), optimizer=base.tree(opt.state_dict()),
                         completed_updates=completed, records=records, seconds=seconds, rank_rng=rngs,
                         protocol_sha256=protocol_hash, schedule_sha256=schedule_hash, data_sha256=data_hash,
                         world_size=world, initial_hash=native.initial_hash, model=spec['model'],
                         spec_identity_sha256=hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())
            checkpoint = out / 'checkpoints' / f'update_{completed:04d}.pt'
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tmp = checkpoint.with_name(checkpoint.name + '.tmp')
            with tmp.open('wb') as f:
                torch.save(state, f); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, checkpoint)
            ptr = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size, sha256=digest(checkpoint))
            atomic_json(out / 'checkpoint.json', dict(status='PASS', checkpoint=ptr, updates=completed, reason=reason))
            # Keep last two rolling states plus declared archival endpoints.
            rolling = sorted((out / 'checkpoints').glob('update_*.pt'))
            for old in rolling[:-2]:
                step = int(old.stem.split('_')[-1])
                if step not in (8, 250, 500, 750, 1000):
                    old.unlink()
            atomic_json(out / 'loss.json', records)
        if world > 1:
            dist.barrier()

    # A zero-update identity check is part of the real allocation, not a pilot.
    if completed == 0:
        row = local_rows(schedule, 1, rank, world)[0]
        row['augmentation'] = mode_pair(spec['model'], row)[1]
        saved_rng = base.rng_state()
        items, _ = native.inputs(row, spec['model'])
        with torch.no_grad():
            original = native.forward(items[0][1], items[0][0], row, role='base').cpu()
            fresh = native.forward(items[0][1], items[0][0], row, role='warm').cpu()
        if not torch.equal(original, fresh):
            raise RuntimeError('Fresh zero-B LoRA changed base prediction')
        del original, fresh, items
        base.rng_restore(saved_rng)

    while completed < UPDATES:
        reserve = max(180., max([r['seconds_max_rank'] for r in records[-8:]], default=180.) * 1.5)
        request = out / 'stop_request.json'
        requested = request.exists() and read(request).get('launch') == os.environ['SCALE399_TRAIN_LAUNCH']
        stop = torch.tensor(int(stop_requested or requested or time.time() + reserve > deadline), device='cuda')
        if world > 1:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            save('Graceful allocation continuation; no partial optimizer update')
            return terminal(75)
        started = time.monotonic()
        opt.zero_grad(set_to_none=True)
        batch = local_rows(schedule, completed + 1, rank, world)
        loss_rows = []
        torch.cuda.reset_peak_memory_stats()
        for row in batch:
            modes = mode_pair(spec['model'], row)
            row['augmentation'] = modes[1]
            items, _ = native.inputs(row, spec['model'])
            repairs = []
            for condition, noisy, target in items:
                prediction = native.forward(noisy, condition, row)
                # Same original Lrepair mean; accumulation and rank averaging
                # give exactly mean over the eight global video versions.
                unscaled = (prediction.float() - target.cuda()).square().mean()
                repairs.append(float(unscaled.detach()))
                (unscaled / (2 * len(batch))).backward()
                del prediction, unscaled
                gc.collect(); torch.cuda.empty_cache()
            loss_rows.append(dict(condition_index=row['condition_index'], scene=row['scene'], view=row['view'],
                                  stage=row['stage'], timestep=row['timestep'], modes=modes, repair_losses=repairs))
        for p in native.params.values():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError('Missing or nonfinite LoRA gradient')
            if world > 1:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world)
        gradient_norm = base.norm(native.params.values())
        if not math.isfinite(gradient_norm) or gradient_norm <= 0:
            raise RuntimeError('Nonfinite or zero global gradient')
        if any(p.grad is not None for p in native.model.parameters() if not p.requires_grad):
            raise RuntimeError('Frozen base received gradients')
        if any(p._version != native.base_versions[n] for n, p in native.model.named_parameters() if not p.requires_grad):
            raise RuntimeError('Frozen base mutated')
        opt.step()
        if not all(torch.isfinite(p).all() for p in native.params.values()):
            raise RuntimeError('Nonfinite updated adapter')
        if not all(torch.isfinite(v).all() for state in opt.state.values() for v in state.values() if torch.is_tensor(v)):
            raise RuntimeError('Nonfinite AdamW state')
        opt.zero_grad(set_to_none=True)
        completed += 1
        local_stats = dict(seconds=time.monotonic() - started, conditions=loss_rows,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(), rank=rank)
        stats = [None] * world
        if world > 1:
            dist.all_gather_object(stats, local_stats)
        else:
            stats[0] = local_stats
        duration = max(x['seconds'] for x in stats)
        seconds += duration
        flat = [r for x in stats for r in x['conditions']]
        if len(flat) != 4:
            raise RuntimeError('Global condition count changed')
        records.append(dict(update=completed, seconds_max_rank=duration,
                            repair_mean=sum(sum(x['repair_losses']) for x in flat) / 8,
                            gradient_norm=gradient_norm, conditions=sorted(flat, key=lambda x: x['condition_index']),
                            ranks=stats, videos_committed=completed * 8, conditions_committed=completed * 4,
                            consistency_weight=0., global_optimizer_steps=completed))
        save('Committed one complete global AdamW update')
        if rank == 0:
            atomic_json(out / 'progress.json', dict(status='RUNNING', updates=completed, target=1000,
                conditions=completed * 4, video_versions=completed * 8, actual_seconds=seconds,
                last=records[-1], pid=os.getpid(), job=os.environ['SLURM_JOB_ID']))
        # Mandatory real process restart after 8 updates; caller must resume the
        # same allocation with torchrun, not submit a duplicate experiment.
        if completed == 8 and not (out / 'cold_restore_pass.json').exists():
            return terminal(76)
    if rank == 0:
        if not (out / 'cold_restore_pass.json').exists():
            raise RuntimeError('No real-process cold restore evidence')
        adapter = out / 'adapter_1000.pt'
        tmp = adapter.with_name(adapter.name + '.tmp')
        torch.save(dict(adapter_state=base.ad.export_role(native.model, 'warm'), completed_updates=1000,
                        group=spec['model'], initial_hash=native.initial_hash, protocol_sha256=protocol_hash), tmp)
        os.replace(tmp, adapter)
        ptr = dict(path=str(adapter), bytes=adapter.stat().st_size, sha256=digest(adapter))
        atomic_json(out / 'endpoint_1000.json', dict(status='PASS', adapter=ptr, updates=1000,
            checkpoint=read(out / 'checkpoint.json')['checkpoint'], optimizer_steps=[1000], model=spec['model'],
            initial_hash=native.initial_hash, official_weights_content_sha256=weight_admission[0]['content_sha256'],
            actual_conditions=4000, actual_video_versions=8000, global_batch=4, world_size=world))
        atomic_json(out / 'complete.json', dict(status='PASS', model=spec['model'], updates=1000,
            endpoint=read(out / 'endpoint_1000.json'), cold_restore=True, seconds=seconds, source=spec['science_sources']))
    return terminal(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--execute-authorized', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.execute_authorized:
        parser.error('Preparation only by default; --execute-authorized is mandatory')
    raise SystemExit(run(args.spec) if args.worker else envelope(args.spec))
