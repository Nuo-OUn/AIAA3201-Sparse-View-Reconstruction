"""Bounded approved source download on local CPU, with HPC lock and exact transfer.

Uses unchanged frozen selections and the independently tested parallel transport.
The original serial fallback is retained unchanged; this is a new CPU executor. Source-payload reservations, including the
failed HPC attempt, share one 4GB ledger. No model or GPU code is invoked.
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import co3d_full_assets as source
import co3d_parallel_rgb_v3 as parallel

HOST = 'hyan904@hpc2login.hpc.hkust-gz.edu.cn'
REMOTE = '/hpc2hdd/home/hyan904/project/Project_4'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    parser.add_argument('--minutes', type=int, default=25)
    args = parser.parse_args()
    if not args.label.replace('_','').isalnum() or not 1 <= args.minutes <= 25:
        raise ValueError('Unique simple label and1..25 minute bound required')
    amendment = source.ROOT/'runs/baseline_foundation_20261007/closure_20261008/co3d_cap_amendment_approval.json'
    approved_cap, amendment_sha = parallel.approved_cap(amendment)
    output = source.BASE/'local_transfer'/args.label
    output.mkdir(parents=True, exist_ok=False)
    lock = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', HOST,
        'cd '+REMOTE+' && envs/part1/bin/python -B scripts/baseline_foundation_20261007/co3d_transfer_lock.py'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(output/'lock.err').open('wb'), text=True)
    state = json.loads(lock.stdout.readline())
    if state['status'] != 'HPC_DOWNLOAD_LOCK_HELD':
        raise ValueError('HPC lock not acquired')
    source.save(output/'remote_lock_receipt.json', state)
    ledger = source.BASE/'network_reservations.jsonl'
    if ledger.exists() and ledger.read_text() != state['ledger']:
        raise ValueError('Local/HPC ledgers differ; no new download allowed')
    if not ledger.exists():
        ledger.write_bytes(state['ledger'].encode('utf8'))
    started = datetime.now(timezone.utc)
    beijing = started.astimezone(timezone(timedelta(hours=8)))
    forecast = {'actual_start_utc': started.isoformat(), 'actual_start_beijing': beijing.isoformat(),
        'source_download_minutes': [15,25], 'source_download_hard_cap_minutes': args.minutes,
        'transfer_minutes': [8,15], 'cpu_input_audit_minutes': [5,20], 'cpu_export_minutes': [1,3],
        'gpu_native_validation_minutes': [10,28], 'gpu_export_minutes': [0,1],
        'queue_wait': 'UNKNOWN for both CPU and GPU allocations',
        'conditional_no_queue_completion_beijing': [(beijing+timedelta(minutes=n)).isoformat() for n in (39,92)],
        'planning_only': True, 'assumption': 'Remaining inputs finish within this single bounded source window; any truncation or deadline stops and preserves progress.',
        'network_hard_cap_bytes': approved_cap, 'budget_amendment_sha256': amendment_sha, 'failed_reservations_included': True,
        'gpu_validation_gate': 'Only after complete input import, independent CPU audit, and3GPUhreservationcheck'}
    source.save(output/'forecast.json',forecast)
    print(json.dumps({'status':'STARTED_BOUNDED_CPU_TRANSFER','forecast':forecast}),flush=True)
    start = time.monotonic()
    deadline = start+args.minutes*60
    error = None
    try:
        parallel.fetch_rgb_parallel(source.BASE/'approval.json', amendment=amendment, deadline_monotonic=deadline,
                                    lock_alive=lambda: lock.poll() is None, max_workers=8)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    source.save(output/'download_execution.json', {'status': 'COMPLETE' if error is None else 'PARTIAL_OR_FAILED',
        'error': error, 'elapsed_seconds': time.monotonic()-start, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_plan_sha256': source.sha((source.BASE/'download_plan.json').read_bytes()),
        'source_script_sha256': source.sha(Path(source.__file__).read_bytes()),
        'source_network_reserved_bytes': source.Transfer(source.CAP).spent, 'gpu_seconds': 0,
        'parallel_executor_sha256': source.sha(Path(parallel.__file__).read_bytes()),
        'local_cpu_fallback': True, 'max_workers':8, 'next_step': 'Import exact files and ledger on HPC before any further source download'})
    staging = source.ROOT/'data/staging/co3d_full_transfer'
    staging.mkdir(parents=True, exist_ok=True)
    bundle = staging/(args.label+'.tar')
    expected, member_manifest = {}, []
    with bundle.open('xb') as stream, tarfile.open(fileobj=stream, mode='w') as archive:
        for folder in (source.RAW, source.CACHE, source.BASE):
            for path in sorted(folder.rglob('*')):
                if path.is_file() and path.name not in ('fetch.lock', 'lock.err'):
                    name = path.relative_to(source.ROOT).as_posix()
                    expected[name] = source.sha(path.read_bytes())
                    member_manifest.append({'name': name, 'bytes': path.stat().st_size, 'sha256': expected[name]})
                    archive.add(path, arcname=name, recursive=False)
    with tarfile.open(bundle) as archive:
        actual = {m.name: source.sha(archive.extractfile(m).read()) for m in archive.getmembers()}
    if actual != expected:
        raise ValueError('Local transfer archive readback mismatch; do not unlock for resumption')
    remote_bundle = REMOTE+'/data/staging/co3d_full_transfer_'+args.label+'.tar'
    subprocess.run(['scp', str(bundle), HOST+':'+remote_bundle], check=True)
    command = 'cd '+REMOTE+' && envs/part1/bin/python -B scripts/baseline_foundation_20261007/co3d_import_transfer_v2.py '+remote_bundle+' '+REMOTE+'/runs/baseline_foundation_20261007/closure_20261008/co3d_cap_amendment_approval.json'
    imported = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', HOST, command], text=True)
    imported_json = json.loads(imported)
    if imported_json['member_manifest_sha256'] != hashlib.sha256(json.dumps(member_manifest, sort_keys=True).encode()).hexdigest():
        raise ValueError('HPC imported content hashes differ from local archive')
    source.save(output/'hpc_import.json', imported_json)
    lock.stdin.write('RELEASE_AFTER_SYNC\n')
    lock.stdin.flush()
    lock.stdin.close()
    if lock.wait(timeout=20):
        raise RuntimeError('HPC lock owner reported failed handoff')
    if error is None and imported_json['complete_inputs']:
        next_command = 'cd '+REMOTE+' && envs/part1/bin/python -B scripts/baseline_foundation_20261007/co3d_cpu_followthrough.py --mode submit-cpu'
        submitted = subprocess.check_output(['ssh','-o','BatchMode=yes',HOST,next_command],text=True)
        source.save(output/'cpu_followthrough_submission.json',json.loads(submitted))
    print(json.dumps({'status': 'COMPLETE' if error is None else 'PROGRESS_TRANSFERRED', 'download_error': error,
                      'network_reserved_bytes': source.Transfer(source.CAP).spent,
                      'local_bundle': str(bundle), 'hpc_import': json.loads(imported)}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
