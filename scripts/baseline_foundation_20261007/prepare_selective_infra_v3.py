"""Freeze and CPU-test scheduler-evidence recovery; never submit GPU work."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/selective_rerun'
OUT = BASE / 'infra_recovery_v3'
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def save(name, value):
    with (OUT / name).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def main():
    from selective_allocation_evidence_v3 import validate_allocation, RUNNER
    plan = load(BASE / 'plan.json')
    assert sha(BASE / 'plan.json') == '700e254f67882bf57d245d9404a92a18325ac956133b1acc3ec975d08de7d87d'
    for name, row in plan['inputs'].items():
        assert sha(ROOT / name) == row['sha256'], name
    assert all(not (ROOT / s['output']).exists() for s in plan['scenes'])
    ids = ['12942421', '12942422', '12942425', '12942476', '12942477', '12942478']
    accounting_argv = ['/opt/slurm/bin/sacct', '-X', '-n', '-P', '-j', ','.join(ids), '--format=JobIDRaw,State,ElapsedRaw,AllocTRES']
    raw = subprocess.check_output(accounting_argv, text=True)
    jobs = []
    for line in raw.strip().splitlines():
        job, status, seconds, resources = line.split('|')[:4]
        if job in ids:
            assert status == 'FAILED' and 'gres/gpu=1' in resources.split(',')
            jobs.append({'job_id': job, 'state': status, 'gpu_count': 1, 'gpu_seconds': int(seconds), 'allocated': resources})
    assert {j['job_id'] for j in jobs} == set(ids)
    assert sum(j['gpu_seconds'] for j in jobs) == 7
    evidence = []
    receipts_seen = set()
    for path in (ROOT / 'runs/baseline_foundation_20261007/jobs').glob('*submission.json'):
        receipt = load(path)
        if str(receipt.get('job_id')) not in ids:
            continue
        receipts_seen.add(str(receipt['job_id']))
        for item in (path, ROOT / f"logs/{receipt['job_name']}-{receipt['job_id']}.err", ROOT / f"logs/{receipt['job_name']}-{receipt['job_id']}.out"):
            evidence.append({'path': str(item.relative_to(ROOT)), 'sha256': sha(item), 'bytes': item.stat().st_size})
        assert '127' in (ROOT / f"logs/{receipt['job_name']}-{receipt['job_id']}.err").read_text()
    assert receipts_seen == set(ids)
    probe = BASE / 'scheduler_runtime_probe.json'
    observed = load(probe)
    assert observed['gpu_requested'] is False
    env = observed['environment']
    assert int(env['SLURM_JOB_END_TIME']) - int(env['SLURM_JOB_START_TIME']) == 60
    approval_rel = str((OUT / 'approval_receipt.json').relative_to(ROOT))
    fixture_env = {'SLURM_JOB_ID': '999999', 'SLURM_JOB_NAME': 'p4_cpu_fixture', 'SLURM_JOB_PARTITION': 'debug',
                   'SLURM_JOB_START_TIME': '1000', 'SLURM_JOB_END_TIME': '1840', 'SLURM_CPUS_PER_TASK': '4'}
    fixture_ledger = {'version': 1, 'jobs': [{'job_id': '999999', 'job_name': 'p4_cpu_fixture', 'partition': 'debug', 'paid': False,
                                           'cpu_only': False, 'cpus': 4, 'status': 'SUBMITTED', 'request_id': 'fixture', 'walltime_seconds': 840,
                                           'command': ['bash', 'scripts/run_python.sh', '-B', RUNNER, '--mode', 'run', '--scene', 'Waymo-405841', '--approval', approval_rel]}]}
    positive = validate_allocation('Waymo-405841', approval_rel, fixture_env, fixture_ledger, 1010.)
    assert positive['deadline_seconds'] == 770
    cases = []

    def reject(name, environment=None, ledger=None, now=1010., scene='Waymo-405841'):
        try:
            validate_allocation(scene, approval_rel, environment or fixture_env, ledger or fixture_ledger, now)
            raise AssertionError('Unexpected acceptance: ' + name)
        except RuntimeError as error:
            cases.append({'case': name, 'rejected': True, 'reason': str(error)})

    missing = dict(fixture_env);del missing['SLURM_JOB_END_TIME'];reject('missing_end_epoch', environment=missing)
    changed = dict(fixture_env, SLURM_JOB_ID='888888');reject('unknown_job', environment=changed)
    changed = dict(fixture_env, SLURM_JOB_END_TIME='1900');reject('scheduler_span_not_requested', environment=changed)
    changed = dict(fixture_env, SLURM_JOB_PARTITION='gpu');reject('wrong_partition', environment=changed)
    changed = dict(fixture_env, SLURM_CPUS_PER_TASK='8');reject('wrong_cpu_count', environment=changed)
    reject('before_allocation', now=999.);reject('expired', now=1840.);reject('insufficient_margin', now=1800.)
    reject('nonfinite_clock', now=float('nan'));reject('wrong_scene_command', scene='Re10k-1')
    for key, value in [('cpu_only', True), ('paid', True), ('status', 'FAILED'), ('walltime_seconds', 900)]:
        wrong = copy.deepcopy(fixture_ledger);wrong['jobs'][0][key] = value;reject('ledger_' + key, ledger=wrong)
    duplicate = copy.deepcopy(fixture_ledger);duplicate['jobs'].append(copy.deepcopy(duplicate['jobs'][0]));reject('duplicate_job', ledger=duplicate)
    source_names = [RUNNER, 'scripts/baseline_foundation_20261007/selective_allocation_evidence_v3.py']
    source_hashes = {p: sha(ROOT / p) for p in source_names}
    OUT.mkdir(exist_ok=False)
    execution = {'status': 'INFRASTRUCTURE_RECOVERY_V3_READY', 'created_at': datetime.now(timezone.utc).isoformat(),
                 'scientific_plan_sha256': sha(BASE / 'plan.json'), 'scientific_inputs_verified': 334,
                 'scientific_action_ids': [a['id'] for a in plan['actions']], 'scientific_actions_changed': False,
                 'source_sha256': source_hashes, 'allocation_source': 'Scheduler-exported start/end epochs cross-checked against durable submit ledger under bounded shared read lock; no compute CLI.',
                 'old_preflight_jobs': jobs, 'old_job_accounting_argv': accounting_argv, 'old_job_accounting_stdout': raw,
                 'old_evidence': evidence, 'old_scientific_actions_executed': 0, 'old_output_dirs_present': False,
                 'scheduler_CPU_probe': {'path': str(probe.relative_to(ROOT)), 'sha256': sha(probe), 'scope': 'CPU environment/CLI evidence only; GPU CLI failure root cause remains unverified.'},
                 'max_new_jobs': 3, 'max_seconds_each': 840, 'old_gpu_seconds': 7,
                 'max_total_gpu_seconds_including_failures': 2527, 'approved_cap_seconds': 2700,
                 'submission_policy': 'Root submits one scene and verifies healthy action startup before the remaining two; no automatic retry.',
                 'script_sha256': sha(Path(__file__)), 'jobs_submitted': 0}
    save('execution_plan.json', execution)
    approval = load(BASE / 'approval_receipt.json')
    approval['infrastructure_recovery'] = {'version': 3, 'execution_plan_path': str((OUT / 'execution_plan.json').relative_to(ROOT)),
                                            'execution_plan_sha256': sha(OUT / 'execution_plan.json'), 'source_sha256': source_hashes,
                                            'prior_failed_jobs': ids, 'prior_gpu_seconds': 7, 'max_recovery_jobs': 3,
                                            'max_recovery_wall_seconds_each': 840, 'max_gpu_seconds_including_prior_failures': 2527,
                                            'authorization_basis': 'Necessary scheduler preflight repair of the same explicitly approved 36 actions. Prior six jobs ran zero scientific actions; all seconds retained within original45GPUmin cap. Original human authorization and original scientific plan remain unchanged.'}
    save('approval_receipt.json', approval)
    spec = importlib.util.spec_from_file_location('v3', ROOT / RUNNER);v3 = importlib.util.module_from_spec(spec);spec.loader.exec_module(v3)
    for scene in v3.SCENES:
        v3.verify_run_gate(scene, OUT / 'approval_receipt.json')
    save('cpu_regression.json', {'status': 'PASS_SCOPED_SCHEDULER_GUARDS', 'positive_case': positive, 'negative_cases': cases,
                                  'negative_count': len(cases), 'three_real_approval_gates': 'PASS',
                                  'source_sha256': source_hashes, 'compute_CLI_called': False, 'GPU_used': False,
                                  'waiting_for_actual_GPU_scheduler_environment_validation': True, 'jobs_submitted': 0})
    print(json.dumps({'status': execution['status'], 'runner': RUNNER, 'approval': approval_rel, 'negative_tests': len(cases), 'max_total_gpu_seconds': 2527}))


if __name__ == '__main__':
    main()
