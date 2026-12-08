"""One-shot free-debug diagnostic submission; no training or automatic retries."""
from datetime import datetime, timedelta, timezone
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gs_room_outlier_geometry_20261010 as diagnosis
from gs_room_outlier_geometry_20261010 import ROOT, OUT, save, sha, read


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['cpu','gpu']);args=parser.parse_args()
    cpu=args.mode=='cpu'; wall=10 if cpu else 8
    folder=OUT/'submissions'/args.mode
    save(folder/'claim.json',{'mode':args.mode,'automatic_retries':0,'compute_CNY':0,'scientific_protocol_change':False})
    sys.path.insert(0,str(ROOT/'scripts'))
    import submit_job as shared
    # Reuse the previously tested capacity-only debug queue guard. This permits
    # queuing on occupied A40 nodes, never asserts a free GPU and never changes
    # Slurm limits, current-user job accounting, storage checks or cost ledger.
    adapter=ROOT/'scripts/baseline_foundation_20261007/submit_gs_room_debug_20261010.py'
    if sha(adapter)!='b50b7b0753d06fc2cc1e5b4adb38fd61a28a5868e2894498cc4a0386b826fa07':
        raise RuntimeError('Verified queue adapter changed')
    import submit_gs_room_debug_20261010 as queue_guard
    shared.preflight_debug=queue_guard.adapt_preflight(shared)
    runner=ROOT/'scripts/baseline_foundation_20261007'/('gs_room_outlier_geometry_20261010.py' if cpu else 'gs_room_outlier_render_20261010.py')
    shell=ROOT/'scripts/baseline_foundation_20261007/gs_room_outlier_20261010.sh'
    if not cpu:
        result=read(OUT/'cpu/completed.json')
        if result['status']!='PASS_EXACT_CHECKPOINT_PLY_EXPORT_WITH_DESCRIPTIVE_GEOMETRY':
            raise RuntimeError('Review serialization before GPU work')
    scheduling=ROOT.parent/'EXPERIMENT_SCHEDULING.md'
    save(folder/'preflight.json',{'current_jobs':shared.current_jobs(),
         'debug_QOS':shared.query(['sacctmgr','-n','-P','show','qos','debug','format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU']),
         'storage':shared.storage_preflight(),'scheduling':scheduling.read_text(),
         'scheduling_sha256':sha(scheduling),'script_sha256':sha(runner),'shell_sha256':sha(shell),
         'submitter_sha256':sha(Path(__file__).resolve()),'shared_submitter_sha256':sha(ROOT/'scripts/submit_job.py'),
         'read_only_diagnostic':True,'daily_ceiling_CNY':15,'new_reservation_CNY':0})
    command=['--stage','bf_room_outlier_1010_'+args.mode,'--time',f'00:{wall:02d}:00','--cpus','2' if cpu else '4',
             '--mem','16G','--queue-wait-minutes','1440']
    if cpu:command+=['--cpu-only']
    command+=['--','bash',str(shell.relative_to(ROOT)),args.mode]
    save(folder/'command.json',command)
    capture=io.StringIO()
    try:
        with contextlib.redirect_stdout(capture):
            code=shared.main(command)
        save(folder/'process.json',{'returncode':code,'stdout':capture.getvalue()})
    except Exception as exc:
        save(folder/'failure.json',{'type':type(exc).__name__,'message':str(exc),'stdout':capture.getvalue(),
                                  'automatic_retry':False})
        raise
    print(capture.getvalue(),end='')
    if code:raise SystemExit(code)
    result=json.loads(capture.getvalue());save(folder/'submission.json',result)
    now=datetime.now(timezone(timedelta(hours=8)))
    low,high=(1,4) if cpu else (2,5)
    save(folder/'forecast.json',{'job_id':result['job_id'],'submitted_beijing':now.isoformat(),
         'queue_wait':'UNKNOWN; unrelated jobs and QoS may delay start. No unrelated jobs cancelled.',
         'dependency_wait_minutes':0,'compute_and_diagnostics_minutes':[low,high],
         'export_after_compute_minutes':[0,1],'hard_wall_minutes':wall,
         'if_immediate_start_finish_beijing':[(now+timedelta(minutes=low)).isoformat(),(now+timedelta(minutes=high+1)).isoformat()],
         'estimation_basis':'Planning estimate; saved-model reads and bounded inference, no training or download.',
         'remaining_stage':'CPU geometry then separately reviewed <=8-minute GPU causal diagnostic; larger studies not submitted.'})


if __name__=='__main__':main()
