"""CPU-only, read-only source and bounded remote-metadata inventory. Never loads weights."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/neural_official_plan'
EVAL_SHA = '4b8be14b574b58c91ecd699122daf3d8004901d4'
ETH_SHA = '64154bdca815ef7712f5f2621e231bac7dc99d59'
SINTEL_SHA = '8304a6a05a71c5099eff2c2fb729858c6b018711'

def sha(b): return hashlib.sha256(b).hexdigest()

def write(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def fetch(url, name, limit=2*1024*1024):
    with urllib.request.urlopen(url, timeout=45) as r:
        b=r.read(limit+1)
    if len(b)>limit: raise ValueError('metadata/source exceeds bounded allowance')
    p=OUT/'sources'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    return b, {'url':url,'path':str(p.relative_to(OUT)),'bytes':len(b),'sha256':sha(b)}

def cpu():
    records={}; evidence={}
    for method in ['vggt','vggt-omega']:
        base=ROOT/'vendor'/method
        records[method]={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=base,text=True).strip(),
                         'status_porcelain':subprocess.check_output(['git','status','--porcelain'],cwd=base,text=True),
                         'eval_files':[str(f.relative_to(base)) for f in base.rglob('*') if f.is_file() and '.git' not in f.parts and ('eval' in f.name.lower() or 'eval' in f.parts)]}
        names=['README.md']
        if method=='vggt-omega':names+=['reproduction.md','eval/README.md','eval/evaluate.py','eval/model.py','eval/prepare.py','eval/datasets.py','eval/metrics.py','eval/frames/eth3d.json','eval/frames/sintel.json','vggt_omega/utils/load_fn.py']
        for name in names:
            p=base/name;b=p.read_bytes();dest=OUT/'sources'/method/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
            lines=b.decode().splitlines()
            evidence[f'{method}/{name}']={'sha256':sha(b),'lines':len(lines),'anchors':[{ 'line':i+1,'text':s} for i,s in enumerate(lines) if any(q in s for q in ['image_resolution=','mode="max_size"','--max-scenes','--source','frames" /','AUC@3','AUC@30','416`','512`'])]}
    omega=ROOT/'vendor/vggt-omega'
    module=omega/'vggt_omega/utils/load_fn.py'
    spec=importlib.util.spec_from_file_location('omega_native_loader',module);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    old=json.loads((ROOT/'runs/baseline_foundation_20261007/neural/preflight.json').read_text(encoding="utf-8"))
    shapes=[]
    for c in old['cases']:
        f=c['identity']['selected'][0]['path']
        a=m.load_and_preprocess_images([f],mode='max_size',image_resolution=512,patch_size=16)
        b=m.load_and_preprocess_images([f],image_resolution=416)
        shapes.append({'image':f,'image_sha256':sha(Path(f).read_bytes()),'official_eval_max_size512_shape':list(a.shape),'reproduction_documented_default_balanced416_shape':list(b.shape),'same_shape':list(a.shape)==list(b.shape)})
    modules=['cv2','numpy','torch','PIL','huggingface_hub','py7zr','pycolmap','pyceres','lightglue','ipdb','matplotlib']
    dependencies={n:importlib.util.find_spec(n) is not None for n in modules}
    frame_maps={}
    for ds in ['eth3d','sintel']:
        p=omega/'eval/frames'/f'{ds}.json';x=json.loads(p.read_text(encoding="utf-8"))
        frame_maps[ds]={'sha256':sha(p.read_bytes()),'scenes':len(x),'frames':sum(map(len,x.values())),'pose_pairs':sum(len(v)*(len(v)-1)//2 for v in x.values()),'selection':x}
    benchmark_shapes={'sintel_prepared_source_wh':[846,360],'after_official_aspect_crop_wh':[720,360],
                      'native_max_size512_hw':list(m._max_size_target_shape(.5,512,16)),
                      'documented_balanced416_hw':list(m._balanced_target_shape(.5,416,16)),
                      'scope':'CPU native target-shape functions from pinned loader; no benchmark RGB was downloaded.'}
    write('cpu_preflight.json',{'vendor':records,'source_evidence':evidence,'preprocess_actual_cpu':shapes,'sintel_preprocessing_shapes_cpu':benchmark_shapes,'dependencies_available':dependencies,'frame_maps':frame_maps,'gpu_seconds':0,'checkpoint_loaded':False,'project_data_is_not_official_benchmark':True,'weights_receipts':[c['identity'] | {'historical':None,'selected':None} for c in old['cases']]})
    print(json.dumps({'preprocess_shapes':shapes,'dependencies':dependencies,'gpu_seconds':0}))

def metadata():
    receipts=[]
    files=['evaluation/README.md','evaluation/test_co3d.py','evaluation/preprocess_co3d.py','evaluation/ba.py','evaluation/tensor_to_pycolmap.py','vggt/utils/load_fn.py','vggt/models/vggt.py','vggt/heads/track_head.py']
    for name in files:
        b,r=fetch(f'https://raw.githubusercontent.com/facebookresearch/vggt/{EVAL_SHA}/{name}','vggt-evaluation/'+name);receipts.append(r)
    b,r=fetch(f'https://huggingface.co/api/datasets/Livioni/eth3d_omnivggt/tree/{ETH_SHA}/courtyard?recursive=true&limit=1000','eth3d_courtyard_tree.json');receipts.append(r);tree=json.loads(b)
    patterns=['courtyard/dslr_calibration_jpg/','courtyard/dslr_calibration_undistorted/','courtyard/images/dslr_images_undistorted/','courtyard/ground_truth_depth/dslr_images/']
    native=[z for z in tree if z['type']=='file' and any(z['path'].startswith(p) for p in patterns)]
    b,r=fetch(f'https://huggingface.co/api/datasets/KevinConnorLee/Sintel/tree/{SINTEL_SHA}?recursive=false&limit=1000','sintel_tree.json');receipts.append(r);st=json.loads(b)
    b,r=fetch('https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json','co3d_links.json');receipts.append(r);co3d=json.loads(b)
    from remote_zip_index import inspect
    indexes=[]
    for n in ['MPI-Sintel-training_images.zip','MPI-Sintel-depth-training-20150305.zip']:
        url=f'https://huggingface.co/datasets/KevinConnorLee/Sintel/resolve/{SINTEL_SHA}/{n}'
        try:
            x=inspect(url);write(n+'.index.json',x);indexes.append(x)
        except Exception as e: indexes.append({'url':url,'error':repr(e)})
    frame_path=OUT/'sources/vggt-omega/eval/frames/sintel.json'
    fm=json.loads(frame_path.read_text(encoding="utf-8")) if frame_path.exists() else {}
    inventories=[]
    for label,scenes in [('smoke_alley_1',['alley_1']),('full_official_sintel',list(fm))]:
        chosen=[]
        for idx in indexes:
            for f in idx.get('members',[]):
                n=f['name'];parts=n.split('/')
                for scene in scenes:
                    # Full RGB and camera listing permits running unmodified prepare.py --raw-root.
                    # Only selected depth frames are read after the native selection check.
                    if f'training/clean/{scene}/' in n or f'training/camdata_left/{scene}/' in n:
                        chosen.append(f)
                    elif f'training/depth/{scene}/' in n:
                        selected={f'frame_{k+1:04d}.dpt' for k in fm.get(scene,[])}
                        if parts[-1] in selected:chosen.append(f)
        inventories.append({'scope':label,'members':len(chosen),'compressed_bytes':sum(z['compressed_bytes'] for z in chosen),'uncompressed_bytes':sum(z['bytes'] for z in chosen),'member_names':[z['name'] for z in chosen],'metadata_complete':all('members' in z for z in indexes)})
    co3d_head=[]
    for url in co3d['full']['parkingmeter']:
        try:
            with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=15) as response:
                co3d_head.append({'url':url,'bytes':int(response.headers['Content-Length']),'etag':response.headers.get('ETag'),'status':response.status})
        except Exception as e:co3d_head.append({'url':url,'error':repr(e)})
    out={'source_receipts':receipts,'vggt_evaluation_commit':EVAL_SHA,'eth3d_native_prepare_one_scene_courtyard_bytes':sum(z['size'] for z in native),'eth3d_native_prepare_one_scene_courtyard_files':len(native),'sintel_native_archive_bytes':sum(z['size'] for z in st if z['path'] in ['MPI-Sintel-training_images.zip','MPI-Sintel-depth-training-20150305.zip']),'sintel_selective_rawroot_inventory':inventories,'sintel_zip_metadata_bytes':sum(z.get('metadata_bytes',0) for z in indexes),'co3d_parkingmeter_archives':co3d_head,'co3d_download_size':'Full parkingmeter archive sizes checked by HEAD; exact selected-frame bytes need annotations and ZIP metadata. Full 41-category quick set bytes UNVERIFIED.','data_payload_downloaded_bytes':0,'gpu_seconds':0}
    write('remote_metadata.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['source_receipts','sintel_selective_rawroot_inventory']}))
    print(json.dumps([{k:v for k,v in x.items() if k!='member_names'} for x in inventories]))

def plan():
    cpu=json.loads((OUT/'cpu_preflight.json').read_text(encoding="utf-8"));meta=json.loads((OUT/'remote_metadata.json').read_text(encoding="utf-8"))
    outbase=ROOT/'runs/baseline_foundation_20261007'
    omega_sha=cpu['vendor']['vggt-omega']['commit']
    omega_root='/hpc2hdd/home/hyan904/project/Project_4'
    cmd_prefix=f'cd {omega_root} && bash scripts/run_python.sh -B'
    checkpoint=f'{omega_root}/weights/vggt_omega/vggt_omega_1b_416_reproduce.pt'
    datadir=f'{omega_root}/data/raw/official_validation/neural/sintel_prepared'
    evidence_prefix='neural_official_plan/'
    report={
      'status':'PLAN_READY_EXECUTION_UNVERIFIED','gpu_seconds_used':0,'large_data_downloaded_bytes':0,
      'scope':'Official neural geometry evaluation only; none of these plan entries upgrades project four-view interface checks to a benchmark.',
      'source_evidence':evidence_prefix+'cpu_preflight.json','remote_size_evidence':evidence_prefix+'remote_metadata.json',
      'protocol_conflict':{
       'classification':'UNRESOLVED_DOCUMENTATION_VS_ENTRYPOINT_CONFIGURATION; NOT_CONFIRMED_UPSTREAM_BUG',
       'commit':omega_sha,'native_entry':'eval/evaluate.py -> eval/model.py:Predictor.predict',
       'native_preprocessing':{'mode':'max_size','image_resolution':512,'patch_size':16},
       'reproduction_documentation':{'mode':'balanced (loader default)','image_resolution':416,'patch_size':16},
       'overrides':'evaluate.py has no resolution/mode CLI; no alternate eval entry in pinned repository was found.',
       'cpu_examples':cpu['preprocess_actual_cpu'],'sintel_cpu_shapes':cpu['sintel_preprocessing_shapes_cpu'],
       'resolution':'Run original native entry unchanged and label it by commit+actual preprocessing. Obtain author clarification or author-recorded per-scene outputs tying reproduction table to this entry before claiming exact reproduction. A 416 comparison requires separate labelled configuration and approval; never silently edit upstream.',
       'author_tolerance_note':'eval README describes cross-machine AUC differences up to two points; this is contextual evidence, not our automatic acceptance threshold.'},
      'units':[
       {'id':'omega_native_one_scene','method':'VGGT-Omega','kind':'official interface + official-data subset; no aggregate-reference PASS',
        'dataset':'Sintel alley_1','scene_count':1,'frames':10,'pairs':45,'frame_indices':cpu['frame_maps']['sintel']['selection']['alley_1'],
        'data_cost':meta['sintel_selective_rawroot_inventory'][0],
        'data_cost_note':'48,165,844 compressed member bytes plus ZIP local headers; includes all 50 clean RGB + 50 cameras and only ten selected depths, preserving unmodified prepare.py --raw-root enumeration. No payload downloaded. Original ZIP route downloads 3,381,776,666 bytes.',
        'prepare_command':f'{cmd_prefix} vendor/vggt-omega/eval/prepare.py sintel --raw-root {omega_root}/data/raw/official_validation/neural/sintel_source --output {datadir} --scenes alley_1',
        'gpu_command':f'{cmd_prefix} vendor/vggt-omega/eval/evaluate.py --dataset sintel --data-root {datadir} --checkpoint {checkpoint} --output {omega_root}/runs/baseline_foundation_20261007/official_omega_sintel/alley_1.json --max-scenes 1',
        'author_per_scene_score':None,'planning_gpu_minutes':[1,3],'job_limit_minutes':5,'duration_evidence':'Estimate only; ten-frame native evaluator unmeasured. Existing project replay is not throughput evidence for this evaluator.'},
       {'id':'omega_native_full_sintel','method':'VGGT-Omega','kind':'smallest exposed full benchmark by bounded-download plan',
        'dataset':'Sintel','scenes':16,'frames':160,'pairs':720,'frame_map_sha256':cpu['frame_maps']['sintel']['sha256'],
        'data_cost':meta['sintel_selective_rawroot_inventory'][1],
        'data_cost_note':'684,193,600 compressed member bytes plus local headers; 735,236,308 extracted bytes. Uses original files and native --raw-root converter; selected range download must verify archive CRC/LFS identity and native prepared frame names. Download needs confirmation.',
        'gpu_command':f'{cmd_prefix} vendor/vggt-omega/eval/evaluate.py --dataset sintel --data-root {datadir} --checkpoint {checkpoint} --output {omega_root}/runs/baseline_foundation_20261007/official_omega_sintel/full.json',
        'author_reference':{'source':f'https://github.com/facebookresearch/vggt-omega/blob/{omega_sha}/reproduction.md','checkpoint':'416 Reproduction','AUC@3':35.5,'AUC@30':73.4,'delta125_percent':89.9,'AbsRel':0.094,'binding_to_eval_entry':'UNVERIFIED because configuration conflict above'},
        'planning_gpu_minutes':[5,15],'first_allocate_minutes':None,'allocation_rule':'Measure native one-scene first; update estimate and preregister comparisons before full results. Do not allocate >30 minutes or exceed shared remaining 2 GPU-hour budget without confirmation.'},
       {'id':'omega_eth3d_alternative','method':'VGGT-Omega','kind':'alternative published benchmark; not first choice for transfer cost',
        'scenes':13,'frames':130,'pairs':585,'first_scene':'courtyard','frame_map_sha256':cpu['frame_maps']['eth3d']['sha256'],
        'first_scene_native_hf_pattern_bytes':meta['eth3d_native_prepare_one_scene_courtyard_bytes'],
        'first_scene_selected_download_bytes':'UNVERIFIED; official preparation selects ten images after downloading whole scene patterns; avoid unapproved 4.23 GB fetch.',
        'author_reference':{'AUC@3':51.5,'AUC@30':88.9,'delta125_percent':99.8,'AbsRel':0.012,'source':f'https://github.com/facebookresearch/vggt-omega/blob/{omega_sha}/reproduction.md'},
        'blocking':'Official .7z path also requires missing py7zr; selected pinned HF files can use native --raw-root without .7z dependency.'},
       {'id':'vggt_native_co3d_debug','method':'VGGT','kind':'official category subset; no matching published numeric target',
        'project_model_commit':cpu['vendor']['vggt']['commit'],'official_eval_commit':EVAL_SHA,
        'isolated_checkout_required':True,'entry':'evaluation/test_co3d.py --debug --fast_eval --seed 0 (no --use_ba)',
        'dataset':'CO3Dv2 parkingmeter','max_sequences':10,'frames_per_sequence':10,'max_inference_frames':100,
        'eligibility':'fewview_dev test set, viewpoint_quality_score > 0.5; each sequence >=50 annotated frames; seed-0 Python sequence sample sorted afterward and NumPy 10-frame sample.',
        'data_cost':meta['co3d_parkingmeter_archives'],'optimized_selected_payload_bytes':'UNVERIFIED pending category annotation + ZIP index. Native script does not need all source RGB; only sampled RGB, but exact selection must preserve full metadata and RNG consumption.',
        'prepare_command':'cd <isolated-vggt-evaluation>/evaluation && <isolated-python> preprocess_co3d.py --category parkingmeter --co3d_v2_dir <official-co3dv2> --output_dir <new-annotations>',
        'gpu_command':'cd <isolated-vggt-evaluation>/evaluation && <isolated-python> test_co3d.py --model_path /hpc2hdd/home/hyan904/project/Project_4/weights/vggt/model.pt --co3d_dir <official-co3dv2> --co3d_anno_dir <new-annotations> --seed 0 --debug --fast_eval',
        'planning_gpu_minutes':[1,3],'job_limit_minutes':5,
        'blockers':['Official evaluation branch not yet installed as a complete isolated checkout; selected source files archived only.','Unconditional ba import needs LightGlue even with --use_ba absent; current environment lacks lightglue and pyceres; preprocessing also lacks ipdb. Do not upgrade existing env.','Evaluate original model checkpoint with documented TrackHead pos_embed=False option if needed; FF does not call tracking, but strict checkpoint load has not been tested on this branch. Do not fetch 5 GB tracker-fixed weights merely for FF.']},
       {'id':'vggt_native_co3d_quick','method':'VGGT','kind':'smallest official subset with aggregate published reference',
        'eval_commit':EVAL_SHA,'category_count':41,'max_sequences_per_category':10,'frames_per_sequence':10,'max_sequences':410,'max_inference_frames':4100,'max_pose_pairs':18450,
        'entry':'Same native test_co3d.py --fast_eval --seed 0, without --debug or --use_ba',
        'metric_aggregation':'Histogram AUC of max(relative rotation, sign-ambiguous relative translation angle), pair aggregation within category then arithmetic category mean. Do not use global pair pooling as Omega does.',
        'author_reference':{'source':f'https://github.com/facebookresearch/vggt/blob/{EVAL_SHA}/evaluation/README.md','AUC@30':89.98,'AUC@15':83.89,'AUC@5':67.45,'AUC@3':56.65},
        'official_full_reference':{'AUC@30':89.5,'paper_AUC@30':88.2,'note':'Official README attributes version difference to implementation differences. Full and quick references must remain separate.'},
        'planning_gpu_minutes':[10,30],'data_bytes':'UNVERIFIED; native category archives may be very large. First bind all selected sequence/frame names on CPU from exact annotations and inspect archive metadata.',
        'submit_rule':'Only after debug throughput, complete 41-category metadata, exact payload cost approval, strict loader test and immutable independent environment. If predicted >30 min, seek confirmation; no silent omission of missing categories.'}
      ],
      'protocol':{'training':False,'held_out_rgb':'These official geometry protocols infer poses/depths for the given benchmark images themselves; no novel-view held-out split. They must not be mixed with the project RGB-held-out GS table. Reference camera/depth only enter evaluation; no fit of Gaussian parameters or image generation.',
        'omega_depth':'Native target 0.1<z<100 finite mask; per-frame median scale+shift fit, then per-scene mean and equal scene average. Thus scale-aligned depth, not raw metric depth.',
        'omega_pose':'All unordered ten-frame pairs, w2c, relative rotation and translation direction with sign ambiguity; pooled pair AUC. No absolute-scale ATE.',
        'project_tests':'Previous four-view input/export agreement and 209-frame historical replay are implementation/adapter checks only.'},
      'predeclared_gates':['All official selected names, counts, no missing categories/scenes, weights and hashes must match before score inspection.','Reject NaN, nonfinite predictions, invalid depth masks, OOM/retry-induced frame omissions and silent BA fallback.','Retain per-scene/per-category and per-pair arrays and exact numeric settings. Native VGGT only prints metrics; a read-only observation sidecar needs review, not replacement evaluation functions.','Rerun a fixed small subset to measure within-environment fluctuation before assigning numeric closeness thresholds. Published rounded aggregates alone cannot justify arbitrary dB/AUC tolerances.','Omega configuration ambiguity remains UNVERIFIED even if aggregate score happens to be close.','Passing one scene does not certify full benchmark, project generalization, or the GS backend.'],
      'authors_missing_or_unbound':['VGGT pinned main repo has no benchmark eval; official Co3D evaluation is a different branch/version.','VGGT quick README does not publish selected per-category/per-frame reference predictions or numeric per-sequence targets.','Omega pinned eval exposes ETH3D/Sintel only; other reproduction tables lack corresponding native entry in this checkout.','Omega published 416 results not unequivocally bound to the hardcoded max_size512 evaluator; no per-scene reference JSON shipped.','Neither neural benchmark supplies official VGGT+standard3DGS scores for our three course scenes.'],
      'budget_policy':{'cost_incurred_gpu_hours':0,'first_measured_units_gpu_minutes_max':6,'full_runs_estimates_not_reserved':True,'queue_wait':'Unknown; report Beijing completion window only at actual submission and separate queue, compute, evaluation/export.','data_downloads':'All image/depth downloads remain pending confirmation; only small source files and ZIP directory metadata were fetched.'}
    }
    for row in report['units']:
        if 'data_cost' in row and isinstance(row['data_cost'],dict):row['data_cost'].pop('member_names',None)
    dest=outbase/'neural_official_plan.json';dest.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'plan':str(dest),'units':len(report['units']),'status':report['status']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cpu','metadata','plan'],required=True);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    {'cpu':cpu,'metadata':metadata,'plan':plan}[a.mode]()
