"""Metadata-only preparation and isolated pinned official i3dgs room execution.

prepare uses existing ZIP indexes only; bind-input requires verified CPU download.
run executes official train.py; metrics runs official train_eval_all.py in a
separate fresh invocation after the training process releases GPU memory. Observers
record counts/exposure without modifying official tensors or optimization.
"""
import argparse
import ast
from collections import Counter
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import zlib

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
BASE=ROOT/'runs/baseline_foundation_20261007'
OUT=BASE/'i3dgs_official_room'
VENDOR=ROOT/'vendor/i3dgs'
DATA=ROOT/'data/raw/official_validation/mipnerf360/room'
INPUT=OUT/'input/MipNeRF360U/room'
MODEL=OUT/'model/MipNeRF360U/room'
COMMIT='cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def sources():
    commit=subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(VENDOR),'diff','--name-only','--ignore-submodules=untracked','HEAD'],text=True).strip()
    if commit!=COMMIT or dirty:raise ValueError('Pinned official tracked sources changed')
    paths=[Path(__file__),ROOT/'p4/part2/assets.py',ROOT/'p4/part2/compatibility.py',ROOT/'scripts/part2_native.py',
           *[VENDOR/p for p in ('train.py','args.py','utils.py','scripts/train_eval_all.py','dataloaders/image_dataset.py',
                               'scene/keyframe.py','scene/scene_model_trainer.py','scene/scene_model_evaluation.py')]]
    return {'commit':commit,'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}}


def native_argv():
    return [str(VENDOR/'train.py'),'-s',str(INPUT),'--test_hold','8','--model_path',str(MODEL),
            '--downsampling','1.0','--images_dir','images','--da3_model_dir',str(ROOT/'weights/i3dgs/da3-base')]


def metrics_argv():
    return [str(VENDOR/'scripts/train_eval_all.py'),'--base_dir',str(OUT/'input'),'--base_out_dir',str(OUT/'model'),
            '--scenes','MipNeRF360U/room','--skip_reconstruction']


def prepare():
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError('Preserve prior room evidence')
    indexes=BASE/'asset_inventory'
    original=read(indexes/'mipnerf360_zip_index.json');unordered=read(indexes/'i3dgs_unordered_index.json')
    # Execute ONLY the exact official filename-filter function with fake listdir.
    tree=ast.parse((VENDOR/'utils.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_image_names')
    names=[Path(r['name']).name for r in unordered['members'] if r['name'].startswith('MipNeRF360U/room/images/')]
    namespace={'os':SimpleNamespace(listdir=lambda ignored:names,path=os.path)}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(VENDOR/'utils.py'),'exec'),namespace)
    selected=namespace['get_image_names']('metadata_inventory');selected.sort()
    a={Path(r['name']).name:r for r in original['members'] if r['name'].startswith('room/images_2/')}
    b={Path(r['name']).name:r for r in unordered['members'] if r['name'].startswith('MipNeRF360U/room/images/')}
    rows=[]
    for i,name in enumerate(selected):
        left,right=a[name],b[name]
        if (left['bytes'],left['crc32'])!=(right['bytes'],right['crc32']):raise ValueError('Official dataset member metadata differs')
        rows.append({'name':name,'bytes':right['bytes'],'crc32':right['crc32'],'source_member':left['name'],
                     'official_u_member':right['name'],'native_index':i,'native_is_test':i%8==0})
    sparse=[]
    for name in ('cameras.bin','images.bin','points3D.bin'):
        left=next(r for r in original['members'] if r['name']=='room/sparse/0/'+name)
        right=next(r for r in unordered['members'] if r['name']=='MipNeRF360U/room/sparse/0/'+name)
        if (left['bytes'],left['crc32'])!=(right['bytes'],right['crc32']):raise ValueError('Official sparse metadata differs')
        sparse.append({'name':name,'source_member':left['name'],'official_u_member':right['name'],'bytes':right['bytes'],'crc32':right['crc32']})
    if len(rows)!=311 or sorted(a)!=selected:raise ValueError('Unexpected official room image list')
    old=sys.argv
    try:
        sys.argv=native_argv()
        options=vars(runpy.run_path(str(VENDOR/'args.py'))['get_args']())
    finally:sys.argv=old
    if options['shuffle'] or options['test_hold']!=8 or options['num_iterations']!=30 or options['downsampling']!=1.0 or options['use_colmap_poses']:
        raise ValueError('Official argument defaults differ from reviewed protocol')
    equality={'status':'MATCH_BY_FILENAME_SIZE_CRC32','rgb_files':len(rows),'sparse_files':3,
              'raw_image_folder_entries':len(names),'ignored_entries':sorted(set(names)-set(selected)),
              'test_frames':sum(r['native_is_test'] for r in rows),'train_frames':sum(not r['native_is_test'] for r in rows),
              'source_index_sha256':sha(indexes/'mipnerf360_zip_index.json'),'u_index_sha256':sha(indexes/'i3dgs_unordered_index.json'),
              'archives':[original['url'],unordered['url']], 'sha256_cross_archive_equivalence_verified':False,
              'interpretation':'Pinned official loader consumes the same ordered filename list and matching length/CRC expectations; U is the benchmark dataset group, not an instruction to add shuffle. Payload SHA equality between archives has not been proved.',
              'rgb':rows,'sparse':sparse}
    write(OUT/'metadata_equality.json',equality)
    plan={'status':'PLANNED_AWAITING_VERIFIED_CPU_DOWNLOAD','sources':sources(),'official_train_argv':native_argv(),
          'official_metrics_argv':metrics_argv(),'actual_native_options':options,'metadata_equality_sha256':sha(OUT/'metadata_equality.json'),
          'scientific_protocol':'Official native room benchmark: internal test RGB participates in pose inference/refinement; test frames excluded from shared Gaussian updates. Separate from strict project protocol.',
          'asset_only_override':'da3_model_dir points to the pinned local DA3 cache; existing dtype and variable-bootstrap compatibility are recorded separately',
          'observer_policy':'counts + final exposure sidecar only; no mutation of learned tensors, RNG, image order, split, losses or official save/evaluation',
          'pose_metadata':'Official sparse model loaded for native evaluation; use_colmap_poses=False; reference poses must not initialize or optimize reconstruction',
          'runtime_estimate':'3–8 GPU minutes after resources become available; provisional until first full-resolution room measurement',
          'planned_resources':'A40, 4 CPU, suggest >=24GB host RAM; do not allocate before bind-input passes',
          'completion_gates':['all 311 input frames consumed in official sorted order','39 official test frames accounted for','zero test-frame Gaussian optimizer updates','official train and PNG metrics entrypoints finish','finite metrics and recorded test coverage'],
          'no_download_or_submission':True}
    write(OUT/'plan.json',plan)
    return {k:v for k,v in equality.items() if k not in ('rgb','sparse')}


def bind_input():
    plan=read(OUT/'plan.json');equality=read(OUT/'metadata_equality.json')
    if plan['sources']!=sources():raise ValueError('Prepared source identity changed')
    receipt=read(BASE/'asset_inventory/room_download.json')
    if receipt['status']!='VERIFIED' or receipt['inventory_sha256']!=equality['source_index_sha256']:raise ValueError('Verified CPU download required')
    files={r['name']:r for r in receipt['files']};bound=[]
    from PIL import Image
    for row in equality['rgb']+equality['sparse']:
        record=files[row['source_member']]
        path=DATA.parent/row['source_member']
        payload=path.read_bytes()
        digest=hashlib.sha256(payload).hexdigest()
        if len(payload)!=row['bytes'] or zlib.crc32(payload)!=row['crc32'] or digest!=record['sha256']:raise ValueError('Verified input bytes changed')
        item={**row,'sha256':digest,'local_path':str(path)}
        if row in equality['rgb']:
            with Image.open(path) as im:item['size']=list(im.size)
        bound.append(item)
    INPUT.mkdir(parents=True,exist_ok=True)
    (INPUT/'images').symlink_to(DATA/'images_2',target_is_directory=True)
    (INPUT/'sparse').symlink_to(DATA/'sparse',target_is_directory=True)
    write(OUT/'input_manifest.json',{'status':'READY','files':bound,'plan_sha256':sha(OUT/'plan.json'),
         'cpu_download_receipt_sha256':sha(BASE/'asset_inventory/room_download.json'),
         'source_bytes_sha_verified':True,'cross_archive_sha_equivalence_claimed':False})
    return {'status':'READY','files':len(bound),'input':str(INPUT)}


def observers():
    from dataloaders.image_dataset import ImageDataset
    from scene.keyframe import Keyframe
    from scene.optimizers import SparseGaussianAdam
    from scene.scene_model_trainer import GaussianTrainerMixin
    events=[];local=threading.local()
    def wrap(cls,name,fn):
        original=getattr(cls,name)
        @wraps(original)
        def call(self,*a,**kw):return fn(original,self,*a,**kw)
        setattr(cls,name,call)
    def seen(fn,self):
        image,info=fn(self)
        events.append({'kind':'input_seen','name':info['name'],'is_test':bool(info['is_test']),'pose_metadata_present':'Rt' in info,'shape':list(image.shape)})
        return image,info
    wrap(ImageDataset,'getnext',seen)
    def keyframe(fn,self):
        result=fn(self);local.selected={'name':self.info['name'],'is_test':bool(self.is_test)}
        events.append({'kind':'keyframe_step',**local.selected,'optimize_pose':bool(self.optimize_pose),'parameters':list(self.optimizer.params)})
        return result
    wrap(Keyframe,'step',keyframe)
    def gaussian(fn,self,*a,**kw):
        result=fn(self,*a,**kw)
        events.append({'kind':'gaussian_step',**getattr(local,'selected',{'name':None,'is_test':None})})
        return result
    wrap(SparseGaussianAdam,'step',gaussian)
    def step(fn,self,*a,**kw):
        local.selected=None
        events.append({'kind':'optimization_step','gaussians':len(self.xyz)})
        return fn(self,*a,**kw)
    wrap(GaussianTrainerMixin,'optimization_step',step)
    return events


def run():
    plan=read(OUT/'plan.json');manifest=read(OUT/'input_manifest.json')
    if (OUT/'started.json').exists():raise FileExistsError('Keep prior partial model and diagnostics')
    if plan['sources']!=sources() or manifest['plan_sha256']!=sha(OUT/'plan.json'):raise ValueError('Frozen protocol/source changed')
    for row in manifest['files']:
        if sha(row['local_path'])!=row['sha256']:raise ValueError('Input changed after CPU bind')
    from p4.part2.assets import verify_assets,verify_environment,install_offline_routes
    from p4.part2.compatibility import install_bootstrap_shape_compatibility
    from scripts.part2_native import prepare_runtime
    assets=verify_assets();verify_environment()
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available() or 'A40' not in torch.cuda.get_device_name():raise RuntimeError('Allocated A40 required')
    if not (Path(torch.hub.get_dir())/'checkpoints/vgg16-397923af.pth').is_file():raise FileNotFoundError('VGG cache required')
    os.chdir(prepare_runtime(OUT/'runtime'))
    install_offline_routes();install_bootstrap_shape_compatibility()
    import urllib.request
    def blocked(*a,**kw):raise RuntimeError('Download prohibited in GPU job')
    urllib.request.urlopen=blocked;torch.hub.download_url_to_file=blocked
    events=observers();started=time.perf_counter();failure=None;model=None
    write(OUT/'started.json',{'job_id':os.environ['SLURM_JOB_ID'],'assets':assets,'plan_sha256':sha(OUT/'plan.json'),'input_manifest_sha256':sha(OUT/'input_manifest.json')})
    try:
        sys.argv=native_argv();scope=runpy.run_path(sys.argv[0],run_name='__main__')
        model=scope['reconstructionTask'].scene_model
        sidecar=[{'name':k.info['name'],'is_test':bool(k.is_test),'num_steps':getattr(k,'num_steps',None),
                  'colour_corr':k.colour_corr.detach().cpu().tolist(),'Rt':k.get_Rt().detach().cpu().tolist()} for k in model.keyframes]
        write(OUT/'exposure_sidecar.json',{'source':'observed final native scene after official save','keyframes':sidecar,'metadata_sha256':sha(MODEL/'metadata.json')})
    except Exception as error:
        failure={'type':type(error).__name__,'message':str(error)}
        raise
    finally:
        write(OUT/'events.json',events)
        expected=[r for r in manifest['files'] if 'native_index' in r]
        consumed=[e for e in events if e['kind']=='input_seen']
        counts=dict(Counter(e['kind'] for e in events))
        summary={'status':'FAILED' if failure else 'NATIVE_COMPLETE','failure':failure,'counts':counts,'official_png_metrics':'PENDING_SEPARATE_METRICS_PROCESS',
                 'seconds_with_observers':time.perf_counter()-started,
                 'input_order_exact':[e['name'] for e in consumed]==[r['name'] for r in expected],
                 'native_test_split_exact':[(e['name'],e['is_test']) for e in consumed]==[(r['name'],r['native_is_test']) for r in expected],
                 'test_gaussian_updates':sum(e['kind']=='gaussian_step' and bool(e['is_test']) for e in events),
                 'test_pose_gradient_steps':sum(e['kind']=='keyframe_step' and e['is_test'] for e in events),
                 'retained_test_frames':None if model is None else sum(k.is_test for k in model.keyframes),
                 'expected_test_frames':39,'events_sha256':sha(OUT/'events.json'),'plan_sha256':sha(OUT/'plan.json')}
        write(OUT/'native_summary.json',summary)
    return summary


def metrics():
    plan=read(OUT/'plan.json');native=read(OUT/'native_summary.json')
    if plan['sources']!=sources() or native['status']!='NATIVE_COMPLETE':raise ValueError('Complete frozen native run required')
    if (OUT/'metrics_started.json').exists():raise FileExistsError('Preserve prior metric attempt')
    import torch
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Allocated GPU required')
    if not (Path(torch.hub.get_dir())/'checkpoints/vgg16-397923af.pth').is_file():raise FileNotFoundError('VGG cache required')
    import urllib.request
    def blocked(*a,**kw):raise RuntimeError('Downloads prohibited during official metric computation')
    urllib.request.urlopen=blocked;torch.hub.download_url_to_file=blocked
    os.chdir(VENDOR);sys.path.insert(0,str(VENDOR))
    write(OUT/'metrics_started.json',{'native_summary_sha256':sha(OUT/'native_summary.json'),'argv':metrics_argv(),'job_id':os.environ['SLURM_JOB_ID']})
    sys.argv=metrics_argv();runpy.run_path(sys.argv[0],run_name='__main__')
    csvs=sorted((OUT/'model').glob('*.csv'))
    write(OUT/'metrics_complete.json',{'status':'COMPLETE','official_metrics_entrypoint':str(VENDOR/'scripts/train_eval_all.py'),
                                     'csv_sha256':{str(p.relative_to(OUT)):sha(p) for p in csvs},
                                     'native_test_coverage_complete':native['retained_test_frames']==native['expected_test_frames']})
    return read(OUT/'metrics_complete.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('prepare','bind-input','run','metrics'),required=True)
    mode=parser.parse_args().mode
    print(json.dumps(prepare() if mode=='prepare' else bind_input() if mode=='bind-input' else run() if mode=='run' else metrics(),indent=2))
