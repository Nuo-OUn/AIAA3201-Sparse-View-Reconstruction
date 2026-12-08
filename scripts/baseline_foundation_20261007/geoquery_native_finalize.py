"""Recheck a completed native install after the validation-record name collision.

No pip, source edit, network request or training occurs in this recovery.
The original failed job and all its outputs stay immutable.
"""
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))
import geoquery_native_install as native

BASE=native.EVIDENCE
OUT=BASE/'installation_finalize_v2'


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    old=BASE/'installation_v1'
    receipt=native.read(old/'receipt.json')
    if receipt['status']!='FAILED_NO_AUTOMATIC_RETRY' or not all(receipt[k] for k in
            ('base_unchanged','renderer_overlay_unchanged','official_source_unchanged')):
        raise ValueError('Recovery is only for the reviewed record-name collision')
    parser=native.read(old/'room_native_parser.json')
    if parser['status']!='NATIVE_SOURCE_LOADING_AND_POSE_PASS_INTRINSICS_DIFFERENCES_RECORDED':
        raise ValueError('Unexpected original parser failure')
    command_names=('wheel_install','sdist_install','pinned_source_install','renderer_cpu_build','native_cli_help')
    for name in command_names:
        row=native.read(old/(name+'.json'))
        if row['returncode']!=0 or row['log_sha256']!=native.sha(old/(name+'.log')):
            raise ValueError('Original installation step did not pass: '+name)
    before=native.environment()
    if before!=native.read(old/'environment_before.json') or before!=native.read(old/'environment_after.json'):
        raise ValueError('Original environment changed')
    inventory=native.read(BASE/'actual_hpc_inventory.json')
    renderer=native.read(ROOT/'runs/baseline_foundation_20261007/geoquery_gsplat/install_receipt.json')['overlay_file_sha256']
    for rel,digest in inventory['source_sha256'].items():
        if native.sha(ROOT/rel)!=digest:raise ValueError('Official source changed')
    for rel,digest in renderer.items():
        if native.sha(native.RENDERER/rel)!=digest:raise ValueError('Old renderer changed')
    OUT.mkdir(exist_ok=False)
    native.OUT=OUT
    native.save(OUT/'before.json',{'environment':before,
        'retained_failed_job':receipt['job_id'],'retained_failed_receipt_sha256':native.sha(old/'receipt.json'),
        'failure':'Verification launcher and child both saved room_native_parser.json; child checks passed, exclusive launcher metadata write then failed.',
        'minimal_fix':'Keep child report filename; save launcher metadata as <name>.command.json.',
        'reinstall':False,'GPU_training':False})
    native.run('native_cli_help',[sys.executable,'-B','examples_geoquery/gsplat/train_geoquery_gsplat.py','default','--help'],cwd=native.VENDOR,timeout=120)
    native.run('room_native_parser',[sys.executable,'-B',str(ROOT/'scripts/baseline_foundation_20261007/geoquery_native_room_parser.py'),
        '--output',str((OUT/'parser').relative_to(ROOT)),'--reuse-scene'],timeout=180)
    result={'status':'OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED',
        'job_id':os.environ['SLURM_JOB_ID'],'gpu_seconds':0,'network_downloads':0,'reinstalled':False,
        'original_job_failed_and_preserved':receipt['job_id'],
        'source_commit':inventory['commit'],'environment_unchanged':native.environment()==before,
        'renderer_unchanged':all(native.sha(native.RENDERER/f)==h for f,h in renderer.items()),
        'official_source_unchanged':all(native.sha(ROOT/f)==h for f,h in inventory['source_sha256'].items()),
        'overlay_packages':[{'name':d.metadata['Name'],'version':d.version} for d in md.distributions(path=[str(native.TARGET)])],
        'overlay_files_sha256':{str(p.relative_to(native.TARGET)):native.sha(p) for p in native.TARGET.rglob('*') if p.is_file() and '__pycache__' not in p.parts},
        'checks':{'independent_native_room_parser_sha256':native.sha(OUT/'parser/room_native_parser.json'),
                  'native_cli_command_sha256':native.sha(OUT/'native_cli_help.command.json')},
        'claim_limit':'Compatible pinned overlay, CLI import, independent camera/point/split checks. Not a complete author environment or end-to-end training reproduction.'}
    if not all(result[k] for k in ('environment_unchanged','renderer_unchanged','official_source_unchanged')):
        result['status']='PRESERVATION_FAILURE'
    native.save(OUT/'receipt.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('overlay_packages','overlay_files_sha256')}))
    if result['status']!='OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED':raise RuntimeError('Preservation failed')


if __name__=='__main__':main()
