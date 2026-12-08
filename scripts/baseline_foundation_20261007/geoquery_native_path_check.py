"""CPU regression of the actual missing-ninja launcher failure and fixed backend."""
import hashlib,json,os
from pathlib import Path
import shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native/native_probe_path_repair_v2'
if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):raise RuntimeError('CPU allocation required')
old='/hpc2ssd/softwares/cuda/cuda-12.4/bin:/usr/bin'
assert shutil.which('ninja',path=old) is None
try:subprocess.run(['ninja','--version'],env={**os.environ,'PATH':old},check=True,capture_output=True)
except FileNotFoundError:old_fails=True
else:raise AssertionError('Expected old launcher failure')
expected=ROOT/'envs/overlays/geoquery_native_8439c4f_v1/bin/ninja'
actual=shutil.which('ninja')
assert actual and Path(actual).resolve()==expected.resolve()
version=subprocess.check_output(['ninja','--version'],text=True).strip()
from gsplat.cuda import _backend
assert _backend._C is not None
with (OUT/'cpu_path_check.json').open('x') as f:
    json.dump({'status':'PASS','job_id':os.environ['SLURM_JOB_ID'],'reproduced_original_failure':old_fails,
       'ninja_path':actual,'ninja_version':version,'loaded_native_backend':_backend._C.__file__,
       'backend_sha256':hashlib.sha256(Path(_backend._C.__file__).read_bytes()).hexdigest(),
       'GPU_seconds':0,'new_downloads':0,'native_training_or_depth_changes':False},f,indent=2)
print('PASS: old PATH failure reproduced; fixed PATH and native compiled renderer loaded on CPU')
