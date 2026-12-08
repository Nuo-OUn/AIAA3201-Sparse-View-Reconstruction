"""One full-context VGGT replay to explain historical zero-point frames.

Only original 209 TRAIN views, original order/config/seed/weights. The unchanged
initializer runs once. Save per-frame raw fingerprints/statistics and the small
250k-point export, not the large raw prediction tensors. Prior outputs are read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/baseline_foundation_20261007/neural_full_replay'
OLD=ROOT/'runs/part1/Re10k-1/vggt'
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def tensor_sha(value):
    value=np.ascontiguousarray(value)
    return dict(shape=list(value.shape),dtype=str(value.dtype),sha256=hashlib.sha256(value.tobytes()).hexdigest())
def write(path,value):
    path=Path(path)
    if not path.resolve().is_relative_to(OUT.resolve()):raise ValueError('Dedicated replay namespace required')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def criteria():
    return dict(schema_version=1,expected_frames=209,seed=2026,percentile=50.,max_points=250000,
                max_inferences=1,threshold_abs=1e-10,
                gates=['Original train image order, hashes, config, source and checkpoint identity',
                       'Independent global median over finite confidence and finite positive observed depth matches project threshold',
                       'Per-frame allocated<=eligible; export total min(250000,total eligible); all209 cameras retained',
                       'Each historical zero frame receives an explicit measured candidate/filter/cap classification'],
                historical_comparison='Report all count/point-coordinate/color hash differences and numeric differences. No GPU bitwise equality gate.',
                scope='Single full209-view context replay; not official benchmark, no new training, threshold/seed unchanged, no heldout RGB/reference poses',
                evidence='Per-frame raw shape/dtype/SHA256 and depth/confidence distributions, masks and allocation; retain 250k COLMAP export; do not save huge raw tensors')


def identity():
    manifest=read(OLD/'manifest.json');details=read(OLD/'initialization_details.json');complete=read(OLD/'init_complete.json')
    cfg=read(ROOT/'configs/part1.json');weight=ROOT/cfg['vggt']['checkpoint'];stat={'bytes':weight.stat().st_size,'mtime_ns':weight.stat().st_mtime_ns}
    if sha(ROOT/'configs/part1.json')!=manifest['config_sha256'] or cfg['seed']!=2026 or cfg['point_filter']!={'confidence_percentile':50,'max_points':250000}:
        raise ValueError('Original neural config/seed/filter changed')
    if manifest['split']!='train' or manifest['diagnostic'] or manifest.get('reference_pose_or_K_used') or manifest.get('test_rgb_used_for_initialization'):
        raise ValueError('Expected original formal train-only input')
    if len(manifest['frames'])!=209 or manifest['input_names']!=[r['name'] for r in manifest['frames']]:raise ValueError('Original order/count mismatch')
    if stat!=details['checkpoint_stat'] or details['checkpoint_sha256']!=read(weight.parent/'verified.json')['sha256']:raise ValueError('Checkpoint identity changed')
    vendor=ROOT/'vendor/vggt';head=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if head!=details['vendor']['commit'] or subprocess.check_output(['git','-C',str(vendor),'diff','--name-only','HEAD','--','*.py'],text=True).strip():raise ValueError('Official VGGT source changed')
    for item in complete['model_files']:
        if sha(OLD/item['path'])!=item['sha256']:raise ValueError('Original exported evidence changed')
    paths=[OLD/'dataset/images'/r['name'] for r in manifest['frames']]
    if any(sha(p)!=r['sha256'] for p,r in zip(paths,manifest['frames'])):raise ValueError('Original RGB hash changed')
    return dict(script_sha256=sha(__file__),implementation_sha256={p:sha(ROOT/p) for p in ['p4/initialize.py','p4/data.py','p4/geometry.py']},
                config_sha256=sha(ROOT/'configs/part1.json'),vendor_commit=head,weight=str(weight),weight_sha256=details['checkpoint_sha256'],weight_stat=stat,
                reused_weight_hash_with_stat_binding=True,source_manifest_sha256=sha(OLD/'manifest.json'),original_details_sha256=sha(OLD/'initialization_details.json'),
                original_completion_sha256=sha(OLD/'init_complete.json'),original_model_files=complete['model_files'],frames=manifest['frames'],
                original_global_threshold=details['point_filter']['confidence_threshold'],original_eligible_total=details['point_filter']['eligible_points'],
                original_allocated=details['point_filter']['points_per_frame'],original_zero_names=[r['name'] for r,n in zip(manifest['frames'],details['point_filter']['points_per_frame']) if n==0])


def prepare():
    if OUT.exists():raise FileExistsError('Preserve prior replay')
    write(OUT/'criteria.json',criteria());record=identity()
    if len(record['original_zero_names'])!=13:raise ValueError('Historical zero-frame inventory changed')
    # Known finite/invalid fixture verifies the independent observation path on CPU.
    d=np.ones((2,2,3,1),np.float32);c=np.arange(12,dtype=np.float32).reshape(2,2,3)
    d[0,0,1,0]=-1;d[1,1,2,0]=np.nan;c[0,0,2]=np.nan
    probe=observe_raw(['a','b'],[{'valid_model_rect_xywh':[0,0,3,2]}]*2,np.tile(np.eye(4),(2,1,1)),
                      np.tile(np.eye(3),(2,1,1)),d,c,np.zeros((2,2,3,3),np.float32))
    if (probe['total_legal'],probe['global_threshold'],probe['total_eligible'])!=(9,6.,5):raise ValueError('Independent observation fixture failed')
    write(OUT/'cpu_observation_probe.json',probe)
    write(OUT/'preflight.json',record)
    print('CPU PASS:',len(record['frames']),'original TRAIN views;',len(record['original_zero_names']),'historical zero frames')


def observe_raw(names,traces,w2c,k,depth,confidence,rgb):
    depth=np.asarray(depth).reshape(np.asarray(confidence).shape);valid=[];rows=[]
    for i,(name,trace,d,c) in enumerate(zip(names,traces,depth,confidence)):
        x,y,w,h=trace['valid_model_rect_xywh'];rect=np.zeros(d.shape,dtype=bool);rect[y:y+h,x:x+w]=True
        legal=rect&(d>0)&np.isfinite(d)&np.isfinite(c);valid.append(legal)
        values=c[legal];depths=d[legal]
        rows.append(dict(name=name,model_pixels=d.size,observed_pixels=int(rect.sum()),legal_candidates=int(legal.sum()),
                         padding_pixels=int((~rect).sum()),observed_invalid_depth=int((rect&(~np.isfinite(d)|(d<=0))).sum()),
                         observed_nonfinite_confidence=int((rect&~np.isfinite(c)).sum()),
                         confidence_quantiles=np.quantile(values,[0,.25,.5,.75,1]).tolist() if len(values) else None,
                         positive_depth_quantiles=np.quantile(depths,[0,.25,.5,.75,1]).tolist() if len(depths) else None,
                         fingerprints={'depth':tensor_sha(d),'confidence':tensor_sha(c),'RGB':tensor_sha(rgb[i]),'w2c':tensor_sha(w2c[i]),'K':tensor_sha(k[i]),'legal_mask':tensor_sha(legal)}))
    values=np.concatenate([confidence[i][v] for i,v in enumerate(valid)]);n=len(values)
    if n==0:raise ValueError('No legal predicted depth/confidence')
    # Independent exact median order statistics, not the project's np.percentile.
    lo=(n-1)//2;hi=n//2;part=np.partition(values,[lo,hi]);threshold=(float(part[lo])+float(part[hi]))/2
    del values,part
    eligible_total=0
    for i,(row,v,c) in enumerate(zip(rows,valid,confidence)):
        eligible=v&(c>=threshold);count=int(eligible.sum());eligible_total+=count
        row.update(eligible_after_global50=count,rejected_by_global50=row['legal_candidates']-count,
                   confidence_max_minus_global_threshold=None if row['confidence_quantiles'] is None else row['confidence_quantiles'][-1]-threshold,
                   eligible_mask_fingerprint=tensor_sha(eligible))
    del valid
    return dict(global_threshold=threshold,total_legal=n,total_eligible=eligible_total,rows=rows)


def original_points():
    xyz=[];rgb=[]
    with (OLD/'dataset/sparse/0/points3D.txt').open() as f:
        for line in f:
            if not line.strip() or line.startswith('#'):continue
            p=line.split();xyz.append([float(v) for v in p[1:4]]);rgb.append([int(v) for v in p[4:7]])
    return np.asarray(xyz,dtype=np.float64),np.asarray(rgb,dtype=np.uint8)


def gpu():
    pre=read(OUT/'preflight.json')
    if read(OUT/'criteria.json')!=criteria() or pre!=identity():raise ValueError('Replay identity changed after freeze')
    folder=OUT/'replay'
    if folder.exists():raise FileExistsError('Replay is single-attempt; keep prior evidence')
    folder.mkdir();started=time.perf_counter()
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name(0):raise RuntimeError('Allocated A40 required')
    from p4 import initialize as project
    original=project.dense_predictions_to_model;original_hash=project.sha256;seen={};calls=0
    def observed(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls!=1:raise ValueError('More than one initializer/export invocation')
        raw_started=time.perf_counter();seen.update(observe_raw(*args));seen['observation_seconds']=time.perf_counter()-raw_started
        write(folder/'raw_frame_statistics.json',seen)
        return original(*args,**kwargs)
    weight=Path(pre['weight'])
    def checked_sha(path):
        if Path(path).resolve()==weight.resolve():
            if {'bytes':weight.stat().st_size,'mtime_ns':weight.stat().st_mtime_ns}!=pre['weight_stat']:raise ValueError('Weight stat changed')
            return pre['weight_sha256']
        return original_hash(path)
    project.dense_predictions_to_model=observed;project.sha256=checked_sha;timing={}
    paths=[OLD/'dataset/images'/r['name'] for r in pre['frames']]
    try:model,details=project.initialize_neural('vggt',paths,read(ROOT/'configs/part1.json'),ROOT,timing)
    finally:project.dense_predictions_to_model=original;project.sha256=original_hash
    filtering=details['point_filter'];actual=filtering['points_per_frame']
    if abs(seen['global_threshold']-filtering['confidence_threshold'])>1e-10:raise ValueError('Independent median differs')
    xyz=np.stack([p.xyz for p in model.points3D.values()]);rgb=np.stack([p.rgb for p in model.points3D.values()]);old_xyz,old_rgb=original_points()
    cursor=old_cursor=0;rows=[];denominators=seen['total_eligible']-np.arange(min(250000,seen['total_eligible']),dtype=float)
    for i,(raw,count,old_count) in enumerate(zip(seen['rows'],actual,pre['original_allocated'])):
        current=xyz[cursor:cursor+count];old=old_xyz[old_cursor:old_cursor+old_count]
        colors=rgb[cursor:cursor+count];old_colors=old_rgb[old_cursor:old_cursor+old_count]
        eligible=raw['eligible_after_global50']
        reason='no_legal_depth_confidence' if not raw['legal_candidates'] else 'global50_removed_all_candidates' if not eligible else 'uniform_250k_cap_allocated_zero' if not count else 'nonzero_contribution'
        probability=1. if not eligible else 0. if eligible>seen['total_eligible']-len(denominators) else float(np.exp(np.log1p(-eligible/denominators).sum()))
        a,b=tensor_sha(current),tensor_sha(old);ca,cb=tensor_sha(colors),tensor_sha(old_colors)
        row=dict(**raw,allocated=count,historical_allocated=old_count,zero_cause=reason,zero_reproduced=old_count==0 and count==0,
                 cap_zero_probability_given_eligible=probability,coordinate_fingerprint=a,historical_coordinate_fingerprint=b,
                 RGB_fingerprint=ca,historical_RGB_fingerprint=cb,ordered_coordinate_hash_equal=a==b,ordered_RGB_hash_equal=ca==cb,
                 coordinate_max_abs_if_same_count=float(np.max(abs(current-old))) if count==old_count and count else 0. if count==old_count else None)
        if count>eligible:raise ValueError('Cap allocated more than eligible')
        rows.append(row);cursor+=count;old_cursor+=old_count
    from p4.geometry import write_colmap_text
    write_colmap_text(folder/'export',model)
    passed=(calls==1 and len(model.images)==209 and cursor==min(250000,seen['total_eligible']) and seen['total_eligible']==filtering['eligible_points'])
    result=dict(status='PASS_REPLAY_DIAGNOSTIC' if passed else 'FAIL',inference_export_calls=calls,frame_count=len(model.images),
                job_id=os.environ.get('SLURM_JOB_ID'),source_preflight_sha256=sha(OUT/'preflight.json'),criteria_sha256=sha(OUT/'criteria.json'),
                global_threshold=seen['global_threshold'],historical_global_threshold=pre['original_global_threshold'],
                threshold_identical=seen['global_threshold']==pre['original_global_threshold'],eligible_total=seen['total_eligible'],historical_eligible_total=pre['original_eligible_total'],
                point_count=cursor,all_frame_allocations_identical=actual==pre['original_allocated'],
                all_ordered_coordinate_hashes_identical=all(r['ordered_coordinate_hash_equal'] for r in rows),all_ordered_RGB_hashes_identical=all(r['ordered_RGB_hash_equal'] for r in rows),
                historical_zero_frames=[r for r in rows if r['historical_allocated']==0],zero_reproduced_count=sum(r['zero_reproduced'] for r in rows),
                timing=timing,raw_observation_seconds=seen['observation_seconds'],total_seconds=time.perf_counter()-started,
                no_raw_tensor_files_saved=True,old_outputs_modified=False,scope=criteria()['scope'])
    write(folder/'per_frame.json',rows);write(folder/'initialization_details.json',details);write(folder/'summary.json',result)
    print({k:result[k] for k in ['status','point_count','zero_reproduced_count','threshold_identical','all_frame_allocations_identical','all_ordered_coordinate_hashes_identical','total_seconds']})
    print([(r['name'],r['zero_cause'],r['legal_candidates'],r['eligible_after_global50'],r['allocated']) for r in result['historical_zero_frames']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','gpu'],required=True);a=p.parse_args()
    prepare() if a.mode=='prepare' else gpu()
