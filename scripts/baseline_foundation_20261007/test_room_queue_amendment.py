"""Fail-closed guards; no Slurm calls, paid reservation or job mutation."""
import copy
import json
from pathlib import Path
import room_queue_amendment as amendment


def main():
    record = dict(job_id='12942499',stage='bf_official_gs_room_full',cpu_only=False,
                  paid=True,cpus=4,walltime_seconds=4500,partition='i64m1tga40u',
                  cost_actual_cny=None,cost_reserved_cny='0.73',status='SUBMITTED')
    job = dict(JobId='12942499',JobName='p4_bf_official_gs_room_full',UserId='hyan904(205165)',
               JobState='PENDING',Partition='i64m1tga40u',QOS='i64m1tga40u',NumCPUs='4',
               TimeLimit='01:15:00',ReqTRES='cpu=4,mem=32G,node=1,billing=4,gres/gpu=1,gres/gpu:a40=1',
               Comment='project4_request_1e7ac8ecddda457991559d0611626a0a')
    approval = dict(human_user_authorized=True,job_id='12942499',proposal_sha256='testhash',
                    maximum_reserved_cny='2.18',partition='emergency_gpua40',qos='emergency_gpua40',
                    human_answer='offline fixture, never usable as approval',issued_at='fixture')
    tests = []
    amendment.validate_job(job,record)
    amendment.validate_approval(approval,'testhash')
    tests.append('exact pending job and exact bound approval accepted')
    for key,value in [('JobState','RUNNING'),('UserId','other(1)'),('JobId','12942574'),
                      ('TimeLimit','02:00:00'),('ReqTRES','cpu=4,mem=32G,gres/gpu:a40=2')]:
        changed = {**job,key:value}
        try:
            amendment.validate_job(changed,record)
        except ValueError:
            tests.append('reject scheduler '+key)
        else:
            raise AssertionError(key)
    for key,value in [('cpus',8),('cost_actual_cny','.1'),('cost_reserved_cny','2.18'),('stage','unrelated')]:
        try:
            amendment.validate_job(job,{**record,key:value})
        except ValueError:
            tests.append('reject ledger '+key)
        else:
            raise AssertionError(key)
    for key,value in [('human_user_authorized',False),('human_user_authorized',1),
                      ('proposal_sha256','wrong'),('maximum_reserved_cny','.73')]:
        try:
            amendment.validate_approval({**approval,key:value},'testhash')
        except ValueError:
            tests.append('reject approval '+key+'='+str(value))
        else:
            raise AssertionError(key)
    print(json.dumps({'status':'PASS','tests':tests,'count':len(tests),'mutations':0}))


if __name__=='__main__':main()
