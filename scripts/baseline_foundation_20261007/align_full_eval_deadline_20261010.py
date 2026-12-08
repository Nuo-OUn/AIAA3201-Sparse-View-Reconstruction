"""Align this pending evaluation's bounded queue window with its parent job."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import re
import sys
from geoquery_native_output_audit import read, save

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from submit_job import query
BASE = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009'


def fields(raw):
    return dict(re.findall(r'(\w+)=(\S+)', raw))


def main():
    parent = str(read(BASE / 'submission_extra_full_train/forecast.json')['job_id'])
    child = str(read(BASE / 'submission_extra_full_eval/forecast.json')['job_id'])
    before_parent = query(['scontrol','show','job',parent])
    before_child = query(['scontrol','show','job',child])
    p, c = fields(before_parent), fields(before_child)
    if p['JobName'] != 'p4_bf_extra_full_train_1009' or c['JobName'] != 'p4_bf_extra_full_eval_1009':
        raise ValueError('Unexpected jobs; no mutation')
    if c['JobState'] != 'PENDING' or not c['Dependency'].startswith('afterany:' + parent):
        raise ValueError('Evaluation is no longer pending on expected parent; no mutation')
    # Parent Deadline is its latest finish, not a predicted completion time.
    deadline = datetime.fromisoformat(p['Deadline']) + timedelta(hours=6,minutes=8)
    expected = deadline.isoformat(timespec='seconds')
    command = ['scontrol','update','JobId='+child,'Deadline='+expected]
    output = query(command)
    after = query(['scontrol','show','job',child])
    if fields(after)['Deadline'] != expected:
        raise RuntimeError('Update not confirmed; inspect preserved scheduler state')
    receipt = {'recorded_beijing':datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'status':'DEPENDENT_QUEUE_WINDOW_ALIGNED','parent':parent,'evaluation':child,
        'command':command,'output':output,'before_parent':before_parent,'before_evaluation':before_child,
        'after_evaluation':after,'scientific_configuration_changed':False,'walltime_changed':False,
        'cost_changed':False,'maximum_additional_queue_window_hours':6,
        'reason':'Avoid child deadline expiring before a late-starting parent can finish.',
        'ETA':'Queue is unknown. Train35–50min after allocation; eval2–5min after its allocation. Deadline is not ETA.'}
    save(BASE / 'submission_extra_full_eval/dependency_window_adjustment.json',receipt)
    print(json.dumps({'status':receipt['status'],'job_id':child,'deadline_beijing':expected,'queue_wait':'UNKNOWN'}))


if __name__ == '__main__': main()
