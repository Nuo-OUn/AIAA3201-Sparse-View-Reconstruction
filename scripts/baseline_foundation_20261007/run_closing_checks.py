"""Two independent small controls; all assets must already be cached."""
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
out=root/'runs/baseline_foundation_20261007/jobs'
started=time.monotonic()
for name in ['fusion_adam_corrected','official_metric_sample']:
    with (out/(name+'_process.log')).open('x') as stream:
        subprocess.run([sys.executable,'-B',str(root/'scripts/baseline_foundation_20261007'/(name+'.py')),'--mode','gpu'],
                       cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=max(1,270-(time.monotonic()-started)))
    print(name,'process completed; inspect result gates',flush=True)
