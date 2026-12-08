"""One bounded, native room startup/refinement diagnostic, separate from benchmarks.

CPU preparation freezes data and an offline cache of existing verified weights.
DA3 sees only the nine author training RGBs. Native training is a subprocess of
the pristine author entry: no project GS/GeoQuery adapter is imported there.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
OUT=BASE/'native_probe_v1'
CACHE=ROOT/'.cache/huggingface_geoquery_native_probe/hub'
sys.path.insert(0,str(ROOT/'scripts/baseline_foundation_20261007'))


def read(p):return json.loads(Path(p).read_text())
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def allocation(gpu=False):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('HPC allocation required')
    if gpu:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Allocated CUDA required')
    elif os.environ.get('SLURM_JOB_GPUS'):raise RuntimeError('Preparation uses CPU only')


def prepare():
    allocation()
    import numpy as np
    from huggingface_hub import try_to_load_from_cache
    if read(BASE/'installation_finalize_v2/receipt.json')['status']!='OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED':
        raise ValueError('Native install not verified')
    if read(BASE/'depth_contract_cpu_v2/receipt.json')['status']!='CPU_NATIVE_DEPTH_INDEX_VISIBILITY_NORMALIZATION_PASS':
        raise ValueError('Native data/depth contract not verified')
    OUT.mkdir(exist_ok=False)
    inventory=read(BASE/'actual_hpc_inventory.json')
    if subprocess.check_output(['git','-C',str(ROOT/'vendor/geoquery'),'rev-parse','HEAD'],text=True).strip()!=inventory['commit']:
        raise ValueError('Native commit changed')
    subprocess.run(['git','-C',str(ROOT/'vendor/geoquery'),'diff','--exit-code'],check=True,capture_output=True)
    for file,digest in inventory['source_sha256'].items():
        if sha(ROOT/file)!=digest:raise ValueError('Native source changed')
    assets=read(ROOT/'weights/geoquery/verified.json')
    if assets['status']!='verified':raise ValueError('Verified weights required')
    verified=[]
    for row in assets['files']:
        path=ROOT/row['path']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Existing weight changed')
        verified.append(row)
    # Author hard-coded public model ID resolves through a new offline cache.
    # Existing environments, weights and shared HF cache are not modified.
    sd=[r for r in verified if r['repo']=='stabilityai/sd-turbo']
    revisions={r['revision'] for r in sd}
    if revisions!={'b261bac6fd2cf515557d5d0707481eafa0485ec2'}:raise ValueError('Unexpected SD revision')
    revision=revisions.pop();repository=CACHE/'models--stabilityai--sd-turbo'
    repository.mkdir(parents=True,exist_ok=False)
    snapshot=repository/'snapshots'/revision;snapshot.mkdir(parents=True)
    (repository/'refs').mkdir();(repository/'refs/main').write_text(revision)
    for row in sd:
        link=snapshot/row['filename'];link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(ROOT/row['path'])
        resolved=try_to_load_from_cache('stabilityai/sd-turbo',row['filename'],cache_dir=str(CACHE),revision='main')
        if not isinstance(resolved,str) or Path(resolved).resolve()!=(ROOT/row['path']).resolve():raise ValueError('Offline cache routing failed')
    scene=ROOT/'data/raw/official_validation/geoquery_room'
    sys.path.insert(0,str(ROOT/'vendor/geoquery/examples_geoquery/gsplat'))
    from datasets.colmap_sparse_depth import Parser,Dataset
    parser=Parser(str(scene),factor=4,normalize=False,n_views=9,dataset_type='mipnerf360')
    train=Dataset(parser,split='train');rows=[]
    allowed=read(BASE/'installation_finalize_v2/parser/room_native_parser.json')['checks'][2]['train_names']
    for item,index in enumerate(train.indices):
        name=parser.image_names[index];assert name==allowed[item]
        data=train[item];path=Path(parser.image_paths[index]);h,w=data['image'].shape[:2]
        rows.append({'name':name,'item':item,'global_index':int(index),'path':str(path.relative_to(ROOT)),
            'sha256':sha(path),'width':int(w),'height':int(h),'K':parser.Ks_dict[parser.camera_ids[index]].tolist(),
            'w2c':np.linalg.inv(parser.camtoworlds[index]).tolist()})
    centers=np.linalg.inv(np.asarray([r['w2c'] for r in rows]))[:,:3,3]
    singular=np.linalg.svd(centers-centers.mean(0),compute_uv=False)
    if singular[1]/singular[0]<1e-6:raise ValueError('Degenerate depth scale alignment')
    model=ROOT/'weights/i3dgs/da3-base/model.safetensors'
    if sha(model)!='e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5':raise ValueError('DA3 weights changed')
    ckpt=next(r for r in verified if r['filename']=='geoquery_window_size3_down1.pkl')
    command=[str(ROOT/'envs/geoquery/bin/python'),'-B','examples_geoquery/gsplat/train_geoquery_gsplat.py','default',
        '--data-dir',str(scene),'--data-factor','4','--result-dir',str(OUT/'native_training'),
        '--geoquery-ckpt',str(ROOT/ckpt['path']),'--n-views','9','--dataset-type','mipnerf360',
        '--no-normalize-world-space','--low-res-only','--window-size','3',
        '--depth-dir',str(OUT/'depth_prediction/reference_depths'),
        '--max-steps','3100','--save-steps','3100','--eval-steps','3100']
    criterion={'status':'CPU_NATIVE_INPUTS_FROZEN','created_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':inventory['source_sha256'],'official_commit':inventory['commit'],
        'weights':verified,'DA3_sha256':sha(model),'training_frames':rows,'train_center_singular_values':singular.tolist(),
        'native_initial_points':len(parser.points),'reference_units':'Unnormalized author SfM camera units, not assumed metres; README uses --no-normalize-world-space.',
        'native_command':command,'native_cwd':str(ROOT/'vendor/geoquery'),'native_offline_hub_cache':str(CACHE),
        'diagnostic_changes':['max_steps/eval_steps/save_steps=3100 instead of full60000; native exponential LR horizon consequently shorter.',
            'Use supported native from-scratch SfM path; author README references an unspecified parent GS checkpoint, which is unavailable.',
            'Use released DA3-BASE pose-conditioned TRAIN9 depth, not paper MVSFormer++ depth.'],
        'same_as_readme':['train9 author split','data_factor4','no world normalization','window_size3','low_res_only','existing pinned GeoQuery checkpoint'],
        'native_schedule':'Keep all native fix_steps: first3000 then6000 etc; short3100 executes exactly one39-view refinement and100subsequent loop iterations.',
        'torch26_compatibility':'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for hash-verified official checkpoint only; no monkey patch or project model loader.',
        'predeclared_acceptance':{'depth':'All9 exact train names, finite nonnegative camera-z; raw-to-aligned scaling independently checked; no testRGB inference.',
            'native':'Native process exit0; 3100-step benchmark/checkpoint; exactly39calls,39Fixed images, no missing-reference-depth warning; finite saved splats. No PSNR target.',
            'scope':'Startup, depth contract, first refinement and subsequent native optimization only. Not full benchmark or paper equality.'},
        'budget_proposal':{'GPU_seconds_reserved':600,'process_stop_seconds':540,'expected_minutes':[2,8],
            'full_native60000':'No authorization inferred; cost after measured throughput, retain30min/item and3GPUhour approval rules.'}}
    save(OUT/'criteria.json',criterion)
    print(json.dumps({'status':criterion['status'],'train_frames':len(rows),'initial_points':len(parser.points),'GPU_seconds':0,'new_downloads':0}))


def prepare_depth():
    allocation()
    import numpy as np
    import depth_anything_3.api as api
    from depth_anything_3.utils.io.input_processor import InputProcessor
    import depth_anything_3.utils.pose_align as align
    criteria=read(OUT/'criteria.json');processor=InputProcessor();rows=[]
    for row in criteria['training_frames']:
        k=np.asarray(row['K'],np.float32)
        _,size,processed,_=processor._process_one(str(ROOT/row['path']),None,k.copy(),process_res=504,process_res_method='upper_bound_resize')
        h,w=size;expected=np.diag([w/row['width'],h/row['height'],1])@k
        bound=8*np.finfo(np.float32).eps*max(1,abs(expected).max())
        assert abs(processed-expected).max()<=bound
        rows.append({'name':row['name'],'processed_hw':[h,w],'processed_K':processed.tolist()})
    save(OUT/'depth_criteria.json',{'status':'CPU_DEPTH_INPUTS_FROZEN','frames':rows,
        'api_sha256':sha(api.__file__),'alignment_sha256':sha(align.__file__),
        'criterion_sha256':sha(OUT/'criteria.json'),'scale_relative_tolerance':1e-5,
        'native_depth_scaling_relative_tolerance':2e-6,'extrinsic_max_abs_tolerance':1e-6,
        'intrinsic_max_abs_tolerance':1e-5,'ray_pixel_max_abs_tolerance':1e-3,
        'tolerance_basis':'Inherited previously passed fixed-float32 DA3 coordinate/scale checks; not a score-based threshold or depth accuracy bound.'})
    print('CPU_DEPTH_INPUTS_FROZEN:9trainRGB,noGPU')


def depth():
    allocation(gpu=True)
    import numpy as np
    import torch
    import depth_anything_3.api as api
    import depth_anything_3.utils.pose_align as alignment
    from geoquery_depth_control_v2 import independent_sim3,remap_depth,metric_metadata
    criteria=read(OUT/'criteria.json');dc=read(OUT/'depth_criteria.json')
    if dc['criterion_sha256']!=sha(OUT/'criteria.json') or dc['api_sha256']!=sha(api.__file__) or dc['alignment_sha256']!=sha(alignment.__file__):raise ValueError('Frozen depth interface changed')
    rows=criteria['training_frames']
    for row in rows:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Training image changed')
    destination=OUT/'depth_prediction';destination.mkdir(exist_ok=False)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    start=time.monotonic();model=api.DepthAnything3.from_pretrained(str(ROOT/'weights/i3dgs/da3-base'),local_files_only=True).cuda().eval()
    ex=np.asarray([r['w2c'] for r in rows],np.float32);k=np.asarray([r['K'] for r in rows],np.float32)
    captured={};fits=[];original_fit=alignment._umeyama_sim3_from_paths;original_convert=model._convert_to_prediction;original_align=api.align_poses_umeyama
    def observe_fit(reference,estimated):
        result=original_fit(reference,estimated)
        _,_,s=independent_sim3(estimated[:,:3,3],reference[:,:3,3])
        fits.append(float(abs(s-result[2])/max(abs(s),1e-30)));return result
    def observe_convert(raw):
        pred=original_convert(raw);captured.update(depth=pred.depth.copy(),extrinsics=pred.extrinsics.copy(),intrinsics=pred.intrinsics.copy(),metric=metric_metadata(pred.is_metric,'is_metric' in raw));return pred
    def observe_align(*args,**kwargs):
        result=original_align(*args,**kwargs);captured['scale']=float(result[2]);return result
    alignment._umeyama_sim3_from_paths=observe_fit;model._convert_to_prediction=observe_convert;api.align_poses_umeyama=observe_align
    try:
        prediction=model.inference([str(ROOT/r['path']) for r in rows],extrinsics=ex.copy(),intrinsics=k.copy(),
            align_to_input_ext_scale=True,process_res=504,process_res_method='upper_bound_resize',export_dir=None)
    finally:
        alignment._umeyama_sim3_from_paths=original_fit;model._convert_to_prediction=original_convert;api.align_poses_umeyama=original_align
    scale=captured['scale'];expected=captured['depth']/scale
    errors={'independent_scale_relative':max(fits) if fits else None,
        'native_depth_scaling_relative':float((abs(prediction.depth-expected)/np.maximum(abs(expected),1e-10)).max()),
        'extrinsic_max_abs':float(abs(prediction.extrinsics-ex[:,:3]).max()),
        'intrinsic_max_abs':float(abs(prediction.intrinsics-np.asarray([r['processed_K'] for r in dc['frames']])).max())}
    if not (np.isfinite(scale) and scale>0 and fits and max(fits)<=dc['scale_relative_tolerance']):raise ValueError('Invalid depth scale alignment')
    for key in ('native_depth_scaling_relative','extrinsic_max_abs','intrinsic_max_abs'):
        if errors[key]>dc[key+'_tolerance']:raise ValueError('Depth transform mismatch:'+key)
    np.savez_compressed(destination/'raw_and_aligned.npz',raw_depth=captured['depth'],raw_extrinsics=captured['extrinsics'],raw_intrinsics=captured['intrinsics'],
        aligned_depth=prediction.depth,aligned_extrinsics=prediction.extrinsics,aligned_intrinsics=prediction.intrinsics)
    saved=[]
    for index,row in enumerate(rows):
        target_k=np.asarray(row['K']);values,mask=remap_depth(prediction.depth[index],prediction.intrinsics[index],target_k,row['width'],row['height'])
        if not (np.isfinite(values).all() and (values>=0).all() and mask.any()):raise ValueError('Invalid remapped depth')
        yy,xx=np.indices(values.shape);pixels=np.stack([xx,yy,np.ones_like(xx)],-1)
        projected=((pixels@np.linalg.inv(target_k).T)@prediction.intrinsics[index].T)@np.linalg.inv(prediction.intrinsics[index]).T@target_k.T
        error=float(abs(projected[...,:2]/projected[...,2:]-pixels[...,:2]).max())
        if error>dc['ray_pixel_max_abs_tolerance']:raise ValueError('Depth ray mapping mismatch')
        file=destination/'reference_depths/mipnerf360/geoquery_room/9_views/depth'/(Path(row['name']).stem+'.npy')
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb') as f:np.save(f,values,allow_pickle=False)
        np.save(destination/(Path(row['name']).stem+'_valid.npy'),mask,allow_pickle=False)
        saved.append({'name':row['name'],'path':str(file.relative_to(ROOT)),'sha256':sha(file),'shape':list(values.shape),
            'valid_fraction':float(mask.mean()),'ray_pixel_error':error})
    save(destination/'receipt.json',{'status':'TRAIN9_DEPTH_COORDINATE_PASS_ACCURACY_UNVERIFIED','job_id':os.environ['SLURM_JOB_ID'],
        'wall_seconds':time.monotonic()-start,'scale':scale,'errors':errors,'frames':saved,'raw_metric_metadata':captured['metric'],
        'test_RGB_inference':False,'ground_truth_depth_used':False,'author_paper_depth_equivalence':'UNVERIFIED_DA3_ALTERNATIVE',
        'criteria_sha256':sha(OUT/'criteria.json'),'depth_criteria_sha256':sha(OUT/'depth_criteria.json')})
    print('TRAIN9_DEPTH_COORDINATE_PASS_ACCURACY_UNVERIFIED',flush=True)


def native_run(output=None):
    allocation(gpu=True)
    import torch
    criteria=read(OUT/'criteria.json');depth_result=read(OUT/'depth_prediction/receipt.json')
    if depth_result['status']!='TRAIN9_DEPTH_COORDINATE_PASS_ACCURACY_UNVERIFIED':raise ValueError('Depth not ready')
    for row in depth_result['frames']:
        if sha(ROOT/row['path'])!=row['sha256']:raise ValueError('Depth changed')
    for file,digest in criteria['source_sha256'].items():
        if sha(ROOT/file)!=digest:raise ValueError('Native source changed')
    destination=OUT
    command=list(criteria['native_command'])
    if output:
        destination=BASE/output
        if destination.parent!=BASE or not output.startswith('native_probe_'):raise ValueError('Invalid independent output directory')
        destination.mkdir(exist_ok=False)
        command[command.index('--result-dir')+1]=str(destination/'native_training')
        save(destination/'input_binding.json',{'parent_criteria_sha256':sha(OUT/'criteria.json'),
            'depth_receipt_sha256':sha(OUT/'depth_prediction/receipt.json'),
            'command':command,'changes':'Output directory and launcher PATH only; no depth, native source, training flag or model change.'})
    result={'status':'NATIVE_SHORT_FAILED','job_id':os.environ['SLURM_JOB_ID'],'criteria_sha256':sha(OUT/'criteria.json'),
        'command':command,'native_cwd':criteria['native_cwd'],'full_benchmark':False}
    started=time.monotonic()
    try:
        with (destination/'native_training.log').open('x') as f:
            child=subprocess.run(command,cwd=criteria['native_cwd'],stdout=f,stderr=subprocess.STDOUT,timeout=480)
        result['returncode']=child.returncode
        if child.returncode:raise RuntimeError('Native entry failed; preserve log and stop')
        directory=destination/'native_training';benchmark=(directory/'benchmark_results.txt').read_text()
        result['benchmark_text']=benchmark
        log=(destination/'native_training.log').read_text()
        if 'Warning: No reference depth' in log or 'Total forward calls: 39' not in benchmark or 'Max steps: 3100' not in benchmark:raise ValueError('Short native loop coverage incomplete')
        fixed=list((directory/'renders/novel/2999/Fixed').glob('*.png'))
        if len(fixed)!=39:raise ValueError('Missing native refined views')
        checkpoints=list((directory/'ckpts').glob('*.pt'))
        if len(checkpoints)!=1:raise ValueError('Unexpected native checkpoint set')
        state=torch.load(checkpoints[0],map_location='cpu',weights_only=True)
        if state['step']!=3099 or not all(torch.isfinite(v).all() for v in state['splats'].values()):raise ValueError('Native state invalid')
        result.update({'status':'NATIVE_FIRST_REFINEMENT_LOOP_PASS_FULL_BENCHMARK_UNVERIFIED',
            'checkpoint':str(checkpoints[0].relative_to(ROOT)),'checkpoint_sha256':sha(checkpoints[0]),
            'native_refined_images':39,'native_final_step_index':state['step'],
            'native_saved_gaussians':len(state['splats']['means']),
            'full_reproduction_blockers':['Only3100of60000steps; author parent GS checkpoint unavailable.','DA3 depth alternative, no true-depth accuracy target.','No author room-only numerical target.']})
    finally:
        result['native_wall_seconds']=time.monotonic()-started
        save(destination/'native_result.json',result)
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','prepare-depth','depth','native']);p.add_argument('--output');a=p.parse_args()
    if a.output and a.mode!='native':raise ValueError('Separate output only applies to native execution')
    if a.mode=='native':native_run(a.output)
    else:{'prepare':prepare,'prepare-depth':prepare_depth,'depth':depth}[a.mode]()
