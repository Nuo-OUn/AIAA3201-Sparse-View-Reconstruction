"""Read-only compact HPC status, suitable for pulling to the local IDE mirror."""
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.submit_job import current_jobs, TERMINAL


def read(relative, default=None):
    p = ROOT / relative
    return json.loads(p.read_text()) if p.is_file() else default


def main():
    ledger = read('logs/budget_ledger.json', {'jobs': []})
    settled = sum((Decimal(str(j['cost_actual_cny'])) for j in ledger['jobs'] if j.get('cost_actual_cny') is not None), Decimal(0))
    reserved = sum((Decimal(str(j['cost_reserved_cny'])) for j in ledger['jobs'] if j['status'] not in TERMINAL), Decimal(0))
    controller = read('logs/controller_status.json', {})
    stages = {k: v if isinstance(v, str) else {x: v.get(x) for x in ['status', 'job_id', 'reason']}
              for k, v in controller.get('stages', {}).items()}
    result = {
        'updated_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'jobs': [j for j in current_jobs() if j['job_name'].startswith('p4_')],
        'budget_cny': {'cap': '10.00', 'settled_conservative': str(settled), 'reserved_unfinished': str(reserved),
                       'committed': str(settled + reserved), 'remaining_uncommitted': str(Decimal(10)-settled-reserved)},
        'environment': read('logs/environment_ready.json'), 'cpu_tests': read('logs/cpu_tests.json'),
        'data': read('logs/data_ready.json'), 'metric_assets': read('logs/metric_assets_ready.json'),
        'vggt_weights_verified': (ROOT / 'weights/vggt/verified.json').exists(),
        'omega_weights_verified': (ROOT / 'weights/vggt_omega/verified.json').exists(),
        're10k_reference_verified': read('data/prepared/Re10k-1/reference_verification.json', {}).get('verified'),
        'controller_status': controller.get('status'), 'stages': stages,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
