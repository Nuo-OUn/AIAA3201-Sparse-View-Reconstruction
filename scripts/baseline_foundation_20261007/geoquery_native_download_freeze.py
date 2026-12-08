"""Freeze only the slow native-asset job before a bounded CPU transport recovery."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from submit_job import query
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
JOB='12943493'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    target=OUT/'transport_recovery_v1';target.mkdir(exist_ok=False)
    ledger=json.loads((ROOT/'logs/budget_ledger.json').read_text())
    matches=[r for r in ledger['jobs'] if str(r.get('job_id'))==JOB]
    if len(matches)!=1 or matches[0]['stage']!='bf_geo_native_assets_cpu' or not matches[0]['cpu_only']:
        raise ValueError('Not the owned CPU download job')
    current=query(['squeue','-h','-j',JOB,'-o','%i|%u|%j|%T']).strip()
    cancelled=False
    if current:
        ident,user,name,state=current.split('|')
        if (ident,user,name)!=(JOB,'hyan904',matches[0]['job_name']):raise ValueError('Scheduler identity changed')
        if state not in ('PENDING','RUNNING','CONFIGURING','COMPLETING'):raise ValueError('Unexpected job state')
        query(['scancel',JOB]);cancelled=True
        for _ in range(10):
            if not query(['squeue','-h','-j',JOB,'-o','%i']).strip():break
            time.sleep(2)
        else:raise RuntimeError('Job termination unconfirmed; do not start another transport')
    plan=json.loads((OUT/'native_assets_download_plan.json').read_text())
    requests=[json.loads(p.read_text()) for p in sorted((OUT/'native_assets_requests').glob('*_reserved.json'))]
    spent=plan['prior_metadata_reserved_bytes']+sum(r['request']['max_bytes_reserved'] for r in requests)
    if requests and spent!=requests[-1]['cumulative_reserved']:raise ValueError('Network ledger mismatch')
    retained=[];pending=[]
    for package in plan['packages']:
        path=ROOT/plan['new_package_cache']/package['filename']
        if path.exists():
            if path.stat().st_size!=package['bytes'] or sha(path)!=package['sha256']:raise ValueError('Retained cache is not complete')
            retained.append({'filename':package['filename'],'bytes':package['bytes'],'sha256':package['sha256']})
        else:pending.append(package)
    source_existing=[]
    for source in plan['source_repositories']:
        path=ROOT/plan['new_source_cache']/(source['repository'].replace('/','_')+'_'+source['commit']+'.zip')
        if path.exists():source_existing.append(str(path))
    if source_existing or (ROOT/plan['new_scene']).exists():
        raise ValueError('Later phase exists; recovery needs explicit retained-source review')
    future=sum(p['bytes'] for p in pending)+sum(r['max_bytes'] for r in plan['source_repositories'])+plan['room_range']['bytes']
    if spent+future>plan['max_network_bytes']:raise ValueError('Recovery exceeds approved cumulative cap')
    result={'status':'FROZEN_READY_LOCAL_CPU_RECOVERY','recorded_utc':datetime.now(timezone.utc).isoformat(),
      'job_id':JOB,'previous_scheduler_line':current,'cancelled_this_owned_job':cancelled,
      'reason':'HPC egress only18MB completed in15.5min; cannot finish within25min bound. Preserve successful files and fully charge the in-flight request.',
      'original_plan_sha256':sha(OUT/'native_assets_download_plan.json'),
      'approval_sha256':sha(OUT/'native_assets_download_approval.json'),
      'prior_requests_reserved_bytes':spent,'max_network_bytes':plan['max_network_bytes'],
      'retained_packages':retained,'pending_packages':pending,'future_request_reservation':future,
      'maximum_cumulative_reservation':spent+future,'gpu_seconds':0,'paid_cny':0}
    with (target/'frozen_hpc_receipt.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('retained_packages','pending_packages')}))


if __name__=='__main__':main()
