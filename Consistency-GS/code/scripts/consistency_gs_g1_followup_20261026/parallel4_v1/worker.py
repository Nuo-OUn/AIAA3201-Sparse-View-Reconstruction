"""Integrated equivalence and cold gate, first eight, then full training."""
import argparse,os,sys,time
from ..common import RUN,read,write,utc,updates
from ..worker import child

def training(group):
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    gate=RUN/'parallel4_v1/gates'/group/'complete.json'
    if not gate.exists():
        for phase in ('compare','cold'):
            command=[sys.executable,'-B','-m',__package__+'.gate','--group',group,'--phase',phase]
            code=child(command,start,RUN/'logs'/f'{group}_two_gpu_gate_{phase}_{job}')
            if code:raise RuntimeError(f'Two-GPU {phase} gate failed: {code}')
    proof=read(gate)
    assert proof['status']=='PASS' and proof['next_adapter_adam_bitwise_exact']
    base=[sys.executable,'-B','-m',__package__+'.trainer','--group',group]
    if not (RUN/'training'/group/'endpoint_008.json').exists():
        code=child(base+['--limit','8'],start,RUN/'logs'/f'{group}_two_gpu_first8_{job}')
        if code:return code
    return child(base+['--limit',str(updates())],start,RUN/'logs'/f'{group}_two_gpu_train_{job}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',required=True,choices=['G1_A','G1_B']);a=p.parse_args()
    try:code=training(a.group)
    except BaseException as error:
        write(RUN/'failures'/f'two_gpu_{a.group}_{os.environ.get("SLURM_JOB_ID")}.json',dict(error=repr(error),utc=utc()));raise
    raise SystemExit(code)
