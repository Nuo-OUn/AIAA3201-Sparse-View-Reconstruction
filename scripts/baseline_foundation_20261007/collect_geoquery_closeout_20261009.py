"""Collect small final evidence; leave all native images/checkpoints on HPC."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
CLOSURE = BASE / 'closure_20261009'
OUT = CLOSURE / 'geoquery_complete_v1'
ARCHIVE = ROOT / 'data/staging/geoquery_complete_evidence_20261009.tar.gz'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def collect():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from submit_job import query
    receipt = read(CLOSURE / 'geoquery_full_acceptance_v1/receipt.json')
    if receipt['status'] != 'NATIVE_60K_OUTPUT_PAIRING_REFERENCE_LOSS_CHECKPOINT_PASS':
        raise ValueError('Independent CPU acceptance required')
    OUT.mkdir(exist_ok=False)
    child = subprocess.run([str(ROOT / 'envs/part1/bin/python'), '-B', 'scripts/submit_job.py', '--reconcile'],
                           cwd=ROOT, capture_output=True, text=True, check=True)
    ledger = read(ROOT / 'logs/budget_ledger.json')
    rows = {str(r['job_id']): r for r in ledger['jobs'] if r.get('job_id') is not None}
    if len(rows) != sum(r.get('job_id') is not None for r in ledger['jobs']):
        raise ValueError('Duplicate ledger identity')
    native, cpu = (rows[job] for job in ('12954709', '12959083'))
    if native['status'] != 'COMPLETED' or cpu['status'] != 'COMPLETED':
        raise ValueError('Execution and audit must both be settled')
    earlier = read(CLOSURE / 'geoquery_queue_recovery_v1/preflight.json')['budget']
    accounted_ids = [str(r['job_id']) for r in earlier['included_jobs']] + ['12954709']
    if len(set(accounted_ids)) != len(accounted_ids):
        raise ValueError('GPU accounting duplication')
    actual_seconds = 83 + sum(rows[job]['elapsed_seconds'] for job in accounted_ids)
    if actual_seconds != earlier['actual_gpu_seconds'] + native['elapsed_seconds'] or actual_seconds > 10800:
        raise ValueError('GPU budget reconciliation mismatch')
    committed = sum(Decimal(r['cost_actual_cny'] if r.get('cost_actual_cny') is not None
                            else r['cost_reserved_cny']) for r in ledger['jobs'])
    if committed > Decimal('10'):
        raise ValueError('Paid cap exceeded')
    accounting = query(['sacct', '-X', '-n', '-P', '-j', '12954709,12959083',
                        '--format=JobID,State,Start,End,ElapsedRaw,ExitCode,AllocTRES'])
    save(OUT / 'accounting.json', {
        'recorded_utc': datetime.now(timezone.utc).isoformat(), 'scheduler': accounting,
        'jobs_snapshot': query(['squeue', '-u', 'hyan904', '-o', '%i %j %T %R']),
        'native_job': native, 'cpu_audit_job': cpu,
        'validation_GPU_seconds': actual_seconds, 'validation_GPU_limit_seconds': 10800,
        'included_GPU_job_ids': accounted_ids, 'preserved_preledger_GPU_seconds': 83,
        'paid_committed_cny': str(committed), 'paid_limit_cny': '10',
        'reconciliation_command': 'envs/part1/bin/python -B scripts/submit_job.py --reconcile',
        'reconciliation_stdout': child.stdout})
    run = BASE / 'closure_20261008/geoquery_native/native_full_v1/execution'
    d = run / 'native_training'
    files = [run / 'result.json', run / 'native.log', d / 'cfg.yml', d / 'benchmark_results.txt',
             CLOSURE / 'geoquery_full_acceptance_tests_hpc.json', OUT / 'accounting.json']
    files += list((d / 'stats').glob('*.json')) + [p for p in (d / 'tb').iterdir() if p.is_file()]
    for sub in ('geoquery_full_acceptance_v1', 'geoquery_full_audit_job_v1'):
        files += [p for p in (CLOSURE / sub).rglob('*') if p.is_file()]
    for job, name in (('12954709', 'p4_bf_geo_native_full60k_queue2'),
                      ('12959083', 'p4_bf_geo_full_accept_cpu')):
        files += [ROOT / f'logs/{name}-{job}.{ext}' for ext in ('out', 'err')]
    # Deterministic visual examples; original full images stay untouched.
    for index in (0, 19, 38):
        files += [d / f'renders/val/59999/{kind}/{index:04d}.png' for kind in ('GT', 'Pred')]
    files = sorted(set(files))
    records = [{'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in files]
    if sum(r['bytes'] for r in records) > 100_000_000:
        raise ValueError('Evidence transfer exceeds the small-file scope')
    with tarfile.open(ARCHIVE, 'x:gz') as archive:
        for row in records:
            archive.add(ROOT / row['path'], arcname=row['path'], recursive=False)
    manifest = {'files': records, 'archive_sha256': sha(ARCHIVE), 'archive_bytes': ARCHIVE.stat().st_size}
    save(OUT / 'collection_manifest.json', manifest)
    print(json.dumps({'status': 'COLLECTED', 'files': len(records), 'archive_bytes': manifest['archive_bytes'],
                      'validation_GPU_seconds': actual_seconds, 'paid_committed_cny': str(committed)}))


def extract():
    plan = read(OUT / 'collection_manifest.json')
    if sha(ARCHIVE) != plan['archive_sha256']:
        raise ValueError('Archive digest mismatch')
    rows = {r['path']: r for r in plan['files']}
    payload = {}
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(rows) or {m.name for m in members} != set(rows):
            raise ValueError('Archive membership mismatch')
        for member in members:
            parts = PurePosixPath(member.name)
            if not member.isfile() or parts.is_absolute() or '..' in parts.parts:
                raise ValueError('Unsafe evidence path')
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != rows[member.name]['sha256'] or len(data) != rows[member.name]['bytes']:
                raise ValueError('Payload digest mismatch')
            dest = ROOT / member.name
            if dest.exists() and sha(dest) != rows[member.name]['sha256']:
                raise ValueError('Different local evidence must be preserved: ' + member.name)
            payload[member.name] = data
    for rel, data in payload.items():
        dest = ROOT / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as stream:
            stream.write(data)
    if not all(sha(ROOT / row['path']) == row['sha256'] for row in rows.values()):
        raise ValueError('Extracted evidence mismatch')
    save(OUT / 'local_collection_verification.json', {'status': 'PASS', 'files': len(rows),
                                                    'manifest_sha256': sha(OUT / 'collection_manifest.json')})
    print(json.dumps({'status': 'PASS', 'files': len(rows)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['collect', 'extract'])
    {'collect': collect, 'extract': extract}[parser.parse_args().mode]()
