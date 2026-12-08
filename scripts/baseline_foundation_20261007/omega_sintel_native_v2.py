"""CPU preparation and time-bounded native Omega Sintel evaluation; no job submission.

Keeps the pinned author entry unchanged (max_size512, NOT balanced416).
Stages: fixture (synthetic CPU), prepare (approved downloaded data), gpu one/full.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007/official_omega_sintel_native_v2'
VENDOR=ROOT/'vendor/vggt-omega'
COMMIT='48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6'
WEIGHT=ROOT/'weights/vggt_omega/vggt_omega_1b_416_reproduce.pt'
WEIGHT_SHA='e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896'
FRAME_SHA='1eb6afd92193c469e37d119d9a93a3badfcc63fe3af0f871f894376b2ba43318'
SOURCE_MANIFEST=ROOT/'runs/baseline_foundation_20261007/neural_official_plan/cpu_preflight.json'


def load(p):return json.loads(Path(p).read_text(encoding='utf8'))


def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()


def stat(p):
    s=Path(p).stat();return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}


def source_check():
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=VENDOR,text=True).strip()
    if commit!=COMMIT:raise ValueError('Official repository commit changed')
    tracked=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=VENDOR,text=True)
    if tracked:raise ValueError('Tracked official source has modifications')
    original=load(SOURCE_MANIFEST)['source_evidence'];files={}
    for k,v in original.items():
        if not k.startswith('vggt-omega/'):continue
        rel=k[len('vggt-omega/'):];p=VENDOR/rel
        if sha(p)!=v['sha256']:raise ValueError('Pinned source hash changed: '+rel)
        files[rel]=v['sha256']
    frame=VENDOR/'eval/frames/sintel.json'
    if sha(frame)!=FRAME_SHA:raise ValueError('Official frame map changed')
    return {'commit':commit,'files_sha256':files,'frame_map_sha256':FRAME_SHA}


def native_process(command,folder,limit):
    """Preserve stdout/stderr and command even on failure; kill own process group on timeout."""
    folder.mkdir(parents=True,exist_ok=False)
    before=time.monotonic();start=datetime.now(timezone.utc).isoformat()
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
    with (folder/'stdout.log').open('wb') as out,(folder/'stderr.log').open('wb') as err:
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
        timed_out=False
        try:code=p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(p.pid,signal.SIGTERM)
            try:code=p.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
    receipt={'command':command,'cwd':str(ROOT),'started_utc':start,'elapsed_seconds':time.monotonic()-before,
             'returncode':code,'time_limit_seconds':limit,'timed_out':timed_out,'source_modified':False,
             'validation_runner_sha256':sha(__file__)}
    save(folder/'execution.json',receipt)
    if code or timed_out:raise RuntimeError('Native process failed; preserved '+str(folder))
    return receipt


def native_prepared_audit(root,scenes):
    """Use unchanged native depth loader/crop logic on CPU; never load model weights."""
    import numpy as np
    sys.path.insert(0,str(VENDOR));sys.path.insert(0,str(VENDOR/'eval'))
    from datasets import Dataset
    from model import _source_crop
    from metrics import crop_depth
    frame_map=load(VENDOR/'eval/frames/sintel.json');d=Dataset(str(root));rows=[]
    for scene in scenes:
        batch=d.load(scene,frame_map[scene]);cropped=crop_depth(batch.depth,_source_crop(batch.image_paths))
        expected_names=[f'{i:05d}.png' for i in frame_map[scene]]
        if batch.frame_names!=expected_names or len(batch.image_paths)!=10:raise ValueError('Prepared frame ordering differs')
        if not np.isfinite(batch.extrinsics).all():raise ValueError('Nonfinite reference poses')
        for i,name in enumerate(batch.frame_names):
            arr=cropped[i];valid=np.isfinite(arr)&(arr>0.1)&(arr<100.0);n=int(valid.sum())
            rows.append({'scene':scene,'frame_name':name,'source_frame_number':frame_map[scene][i]+1,
                         'target_after_native_resize_crop_hw':list(arr.shape),'valid_target_depth_pixels':n,
                         'total_target_depth_pixels':int(arr.size),'native_metric_would_skip':n<10,'native_skip_reason':'fewer than 10 target pixels in literal native (0.1,100) mask' if n<10 else None})
    for scene in scenes:
        if not any(r['scene']==scene and not r['native_metric_would_skip'] for r in rows):
            raise ValueError('Native depth evaluator would fail on an entirely invalid scene: '+scene)
    return rows


def fixture():
    import numpy as np
    from PIL import Image
    source_check();raw=BASE/'cpu_fixture/raw';out=BASE/'cpu_fixture/prepared'
    if raw.exists() or out.exists():raise FileExistsError('Keep existing synthetic fixture evidence')
    indices=load(VENDOR/'eval/frames/sintel.json')['alley_1']
    for role in ['clean','camdata_left','depth']:(raw/'training'/role/'alley_1').mkdir(parents=True)
    for i in range(1,51):
        name=f'frame_{i:04d}'
        Image.new('RGB',(32,16),(i,2*i,3*i)).save(raw/'training/clean/alley_1'/(name+'.png'))
        k=np.array([[800,0,512],[0,800,218],[0,0,1]],dtype='<f8')
        rt=np.concatenate([np.eye(3),np.array([[i/100],[0],[0]])],axis=1).astype('<f8')
        (raw/'training/camdata_left/alley_1'/(name+'.cam')).write_bytes(np.array([202021.25],dtype='<f4').tobytes()+k.tobytes()+rt.tobytes())
        if i-1 in indices:
            a=np.linspace(1,3,16*32,dtype='<f4').reshape(16,32)
            (raw/'training/depth/alley_1'/(name+'.dpt')).write_bytes(np.array([202021.25],dtype='<f4').tobytes()+np.array([32,16],dtype='<i4').tobytes()+a.tobytes())
    command=[sys.executable,'-B',str(VENDOR/'eval/prepare.py'),'sintel','--raw-root',str(raw),'--output',str(out),'--scenes','alley_1']
    execution=native_process(command,BASE/'cpu_fixture/native_prepare',120)
    rows=native_prepared_audit(out,['alley_1'])
    if len(list((raw/'training/depth/alley_1').glob('*.dpt')))!=10:raise AssertionError('Fixture must omit forty unselected depths')
    save(BASE/'cpu_fixture/summary.json',{'status':'PASS','native_command':command,'native_execution_seconds':execution['elapsed_seconds'],
         'all_rgb':50,'all_cameras':50,'depth_files':10,'unselected_depth_files_absent':40,'native_selected_frames':rows,
         'scope':'Synthetic file-coverage and native preparation interface only; no official benchmark scores','gpu_seconds':0,'checkpoint_loaded':False,'depth_valid_frame_count':sum(not r['native_metric_would_skip'] for r in rows),'depth_skipped_frame_count':sum(r['native_metric_would_skip'] for r in rows)})
    print(json.dumps({'fixture':'PASS','prepared_selected_frames':len(rows),'gpu_seconds':0}))


def prepare(fetch_receipt,reuse_native_prepare=None):
    if not fetch_receipt:raise ValueError('--fetch-receipt is required after approved download completes')
    if (BASE/'prepared_manifest.json').exists():raise FileExistsError('Prepared manifest already exists; use it unchanged')
    source=source_check();receipt=load(fetch_receipt)
    if receipt.get('status')!='VERIFIED' or receipt.get('scope')!='full_official_sintel' or receipt.get('verified_files')!=1648:
        raise ValueError('Need complete verified full Sintel download receipt')
    attempt=Path(fetch_receipt).resolve().parent;plan=load(attempt/'plan.json')
    if plan['plan_sha256']!=receipt['plan_sha256'] or plan['official_frame_map_sha256']!=FRAME_SHA:raise ValueError('Download plan/frame identity mismatch')
    raw=ROOT/'data/raw/official_validation/neural/sintel_source'
    if Path(receipt['dataset_root']).resolve()!=raw.resolve():raise ValueError('Download root mismatch')
    per_file={x['name']:x for x in map(load,(attempt/'files').glob('*.json'))}
    if len(per_file)!=1648:raise ValueError('Incomplete member receipts')
    for row in plan['files']:
        r=per_file[row['name']];p=raw/row['name']
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=row['bytes'] or sha(p)!=r['sha256']:
            raise ValueError('Raw member content changed: '+row['name'])
    # Reuse downloader's immutable native-layout check; no network calls.
    from sintel_fetch import verify_layout
    verify_layout(raw,plan,complete=True)
    if sha(WEIGHT)!=WEIGHT_SHA:raise ValueError('416 Reproduction weight SHA mismatch')
    identifier=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output=ROOT/'data/prepared/official_validation/neural'/('sintel_native_'+identifier)
    if reuse_native_prepare:
        execution=load(reuse_native_prepare)
        command=execution['command']
        output=Path(command[command.index('--output')+1]).resolve()
        # The data directory resolves to the SSD mount, while the native CLI
        # recorded the equivalent approved HDD alias. Validate resolved parent
        # below, but retain the literal argument for command identity.
        expected=[sys.executable,'-B',str(VENDOR/'eval/prepare.py'),'sintel','--raw-root',str(raw),'--output',command[command.index('--output')+1]]
        allowed_parent=(ROOT/'data/prepared/official_validation/neural').resolve()
        if command!=expected or execution['returncode']!=0 or execution['timed_out'] or output.parent!=allowed_parent or not output.is_dir():
            raise ValueError('Only a completed identical native prepare in the approved dataset directory may be reused')
        save(BASE/'native_prepare_reuse.json',{'execution_receipt':str(Path(reuse_native_prepare).resolve()),'sha256':sha(reuse_native_prepare),'prepared_root':str(output),'native_source_rechecked':True,'no_rewrite':True})
    else:
        if output.exists():raise FileExistsError(output)
        command=[sys.executable,'-B',str(VENDOR/'eval/prepare.py'),'sintel','--raw-root',str(raw),'--output',str(output)]
        execution=native_process(command,BASE/('prepare_'+identifier),600)
    scenes=list(load(VENDOR/'eval/frames/sintel.json'));rows=native_prepared_audit(output,scenes)
    if len(rows)!=160:raise ValueError('Expected all 160 selected frames to be audited')
    actual_skips={(r['scene'],r['frame_name']) for r in rows if r['native_metric_would_skip']}
    expected_skips={('mountain_1',f'{i:05d}.png') for i in (37,40,29,41,48,42)}
    if actual_skips!=expected_skips:raise ValueError('Depth mask coverage differs from independent raw-depth diagnosis')
    files={str(p.relative_to(output)):dict(stat(p),sha256=sha(p)) for p in output.rglob('*') if p.is_file()}
    if len(files)!=353:raise ValueError('Unexpected prepared artifact count')
    manifest={'status':'PREPARED_VERIFIED','source':source,'prepared_root':str(output),'prepared_files':files,
              'validation_runner_sha256':sha(__file__),
              'raw_receipt':str(Path(fetch_receipt).resolve()),'raw_receipt_sha256':sha(fetch_receipt),'raw_plan_sha256':plan['plan_sha256'],
              'raw_transport':receipt.get('transport','see_original_fetch_receipt'),
              'weight':str(WEIGHT),'weight_sha256':WEIGHT_SHA,'weight_stat':stat(WEIGHT),
              'native_execution':execution,'depth_frame_audit':rows,'scenes':16,'frames':160,'pose_pairs':720,
              'resolution_policy':'Unchanged official eval/model.py max_size512 patch16. 416 Reproduction weights. NOT a balanced416 adapter.',
              'gpu_seconds':0,'checkpoint_loaded':False,'depth_valid_frame_count':sum(not r['native_metric_would_skip'] for r in rows),'depth_skipped_frame_count':sum(r['native_metric_would_skip'] for r in rows)}
    criteria={'frozen_before_gpu':True,'source_commit':COMMIT,'frame_map_sha256':FRAME_SHA,
              'validation_runner_sha256':sha(__file__),
              'native_entry':'vendor/vggt-omega/eval/evaluate.py','one_scene':{'scenes':['alley_1'],'frames':10,'pose_pairs':45},
              'full':{'scenes':scenes,'frames':160,'pose_pairs':720},
              'acceptance':['Exact selected filenames and order in every scene; no omitted scenes/frames.','Exact total frame, scene and pair counts.','All aggregate and per-scene metrics numeric/finite; AUC and delta125 bounded by their documented units, AbsRel and mean angular errors nonnegative.','CPU check records 154 valid depth frames and six mountain_1 frames legitimately skipped by the unchanged native target-depth mask. All160 RGB/pose frames and all720 pose pairs remain evaluated; no scene has zero valid depth frames.','Native process success, source/weight identity and stable prepared inputs.'],
              'paper_reference':{'AUC@3':35.5,'AUC@30':73.4,'delta125':89.9,'AbsRel':0.094},
              'paper_reference_url':f'https://github.com/facebookresearch/vggt-omega/blob/{COMMIT}/reproduction.md',
              'paper_reproduction_verdict':'UNVERIFIED_CONFIG_BINDING: signed deltas are reported, never thresholded into PASS while 416-document vs native512 association is unresolved.',
              'raw_prediction_finiteness':'UNVERIFIED: unchanged native entry does not persist per-pixel predictions; finite aggregate is not equivalent.',
              'time_limits_seconds':{'one_default':180,'full_default':720,'allowed_stage_max':900},
              'score_selection_forbidden':True,'full_requires_one_scene_complete':True,'no_project_training_or_protocol_change':True}
    save(BASE/'criteria.json',criteria)
    save(BASE/'prepared_manifest.json',manifest)
    print(json.dumps({'status':manifest['status'],'prepared_root':str(output),'frames':160,'files':len(files),'manifest':str(BASE/'prepared_manifest.json')}))


def gpu(stage,limit):
    import numpy as np
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU validation must run in an allocated Slurm job')
    source_check();manifest=load(BASE/'prepared_manifest.json');criteria=load(BASE/'criteria.json')
    if manifest['validation_runner_sha256']!=sha(__file__) or criteria['validation_runner_sha256']!=sha(__file__):raise ValueError('Validation runner changed after CPU preparation')
    if manifest['weight_sha256']!=WEIGHT_SHA or stat(WEIGHT)!=manifest['weight_stat']:raise ValueError('Weight changed since CPU SHA verification')
    root=Path(manifest['prepared_root'])
    for name,row in manifest['prepared_files'].items():
        if stat(root/name)!={k:row[k] for k in ['bytes','mtime_ns']}:raise ValueError('Prepared file changed since CPU hashing: '+name)
    if stage=='full':
        one=load(BASE/'one/summary.json')
        if one['execution_integrity']!='PASS' or one['prepared_manifest_sha256']!=sha(BASE/'prepared_manifest.json'):raise ValueError('Need successful one-scene measurement on exact prepared input first')
    default=180 if stage=='one' else 720;limit=limit or default
    if not 1<=limit<=900:raise ValueError('Single-stage limit must be within 1..900 seconds; root controls shared GPU budget')
    folder=BASE/stage
    if folder.exists():raise FileExistsError('Never overwrite prior native GPU run')
    command=[sys.executable,'-B',str(VENDOR/'eval/evaluate.py'),'--dataset','sintel','--data-root',str(root),'--checkpoint',str(WEIGHT),'--output',str(folder/'native_output.json')]
    if stage=='one':command+=['--max-scenes','1']
    execution=native_process(command,folder,limit)
    x=load(folder/'native_output.json');fm=load(VENDOR/'eval/frames/sintel.json');scenes=list(fm)[:1] if stage=='one' else list(fm)
    errors=[]
    if x.get('frame_map_sha256')!=FRAME_SHA:errors.append('frame map hash')
    if x.get('dataset')!='sintel' or x.get('checkpoint')!=WEIGHT.name:errors.append('dataset/weight name')
    if (x.get('scenes'),x.get('frames'),x.get('pose_pairs'))!=(len(scenes),10*len(scenes),45*len(scenes)):errors.append('count mismatch')
    if set(x.get('per_scene',{}))!=set(scenes) or set(x.get('frame_names',{}))!=set(scenes):errors.append('scene coverage')
    for scene in scenes:
        if x.get('frame_names',{}).get(scene)!=[f'{i:05d}.png' for i in fm[scene]]:errors.append('ordered frame mismatch: '+scene)
        r=x.get('per_scene',{}).get(scene,{})
        for k in ['delta125','AbsRel','rotation_mean','translation_mean']:
            v=r.get(k)
            if not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:errors.append('invalid scene metric '+scene+'/'+k)
        if isinstance(r.get('delta125'),(int,float)) and r['delta125']>1:errors.append('scene delta125 range')
        if isinstance(r.get('rotation_mean'),(int,float)) and r['rotation_mean']>180:errors.append('rotation range')
        if isinstance(r.get('translation_mean'),(int,float)) and r['translation_mean']>90:errors.append('translation-direction range')
    for k in ['AUC@3','AUC@30','delta125','AbsRel']:
        v=x.get('metrics',{}).get(k)
        if not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or (k!='AbsRel' and v>100):errors.append('invalid aggregate '+k)
    if not errors and x['metrics']['AUC@3']>x['metrics']['AUC@30']:errors.append('AUC threshold monotonicity')
    # Native depth aggregates are a mean over equally weighted scenes; independently verify aggregation.
    if not errors:
        for k,factor in [('delta125',100.0),('AbsRel',1.0)]:
            if not np.isclose(x['metrics'][k],np.mean([x['per_scene'][s][k] for s in scenes])*factor,rtol=0,atol=1e-12):errors.append('depth aggregate mismatch '+k)
    result={'execution_integrity':'FAIL' if errors else 'PASS','errors':errors,'stage':stage,
            'prepared_manifest_sha256':sha(BASE/'prepared_manifest.json'),'criteria_sha256':sha(BASE/'criteria.json'),
            'source_commit':COMMIT,'execution':execution,'native_output_sha256':sha(folder/'native_output.json'),
            'metrics':x.get('metrics'), 'source_protocol':'official native max_size512, unchanged',
            'official_reproduction':'UNVERIFIED_CONFIG_BINDING','raw_prediction_finiteness':'UNVERIFIED_NATIVE_ENTRY_DOES_NOT_SAVE_PREDICTIONS',
            'paper_signed_deltas':{k:x['metrics'][k]-v for k,v in criteria['paper_reference'].items()} if stage=='full' and not errors else None,
            'throughput_note':'One-scene walltime includes process/import/model load and CPU depth/pose evaluation. Multiplying by 16 is a conservative cold-start upper planning proxy, not measured full throughput.',
            'full_planning_cold_start_proxy_seconds':execution['elapsed_seconds']*16 if stage=='one' else None,
            'full_stage_hard_limit_seconds':720,'scope':'No GS training; not a project-protocol comparison; one scene is only a subset check.'}
    save(folder/'summary.json',result);print(json.dumps(result))
    if errors:raise RuntimeError('Native output failed integrity validation; all output retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['fixture','prepare','gpu'],required=True)
    p.add_argument('--fetch-receipt',type=Path);p.add_argument('--reuse-native-prepare',type=Path);p.add_argument('--stage',choices=['one','full']);p.add_argument('--time-limit-seconds',type=int)
    a=p.parse_args();BASE.mkdir(parents=True,exist_ok=True)
    if a.mode=='fixture':fixture()
    elif a.mode=='prepare':prepare(a.fetch_receipt,a.reuse_native_prepare)
    else:
        if not a.stage:p.error('--stage is required in gpu mode')
        gpu(a.stage,a.time_limit_seconds)
