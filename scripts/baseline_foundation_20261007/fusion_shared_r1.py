"""Build isolated paired C1/C2 R1 observations from one existing C1 RGB set.

No inference, training, model checkpoint writes or old artifact mutations.
Confidence is recomputed from exact reused RGB and its bound original geometry.
The result is a review candidate, not a silently replaced formal result.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import fusion_checks as base
OUT=ROOT/'runs/baseline_foundation_20261007/fusion/shared_r1_v1'


def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    base.save(OUT/'criteria.json',{'scope':'Candidate observations only; same R0 and exact existing C1 R1 RGB bytes for C1 and C2; no training/inference',
        'RGB_gate':'all 24 pairs exact file SHA256 and array equality','geometry_gate':'copied generation cameras match original C1 rendering cameras and R0 digest; no target/reference replacement',
        'C1':'all images accepted, unit weights','C2':'recompute existing supported_confidence and unchanged acceptance thresholds against exact shared RGB; rejected images zero weights',
        'provenance':'new receipts identify reused old C1 producer, parent R0, old rendering and source RGB hashes; no claim of newly generated pixels',
        'reader_gate':'current unmodified read_pseudo accepts both new manifests with original config/seed/parent/data fingerprint',
        'script_sha256':base.sha(Path(__file__)),'config_sha256':base.sha(ROOT/'configs/part3.json'),
        'confidence_source_sha256':base.sha(ROOT/'p4/part3/__init__.py')})
    print(str(OUT))


def build():
    import numpy as np
    from PIL import Image
    from p4.part3 import check_files,config,digest,supported_confidence
    from p4.part3.trainer import read_pseudo
    criterion=base.read(OUT/'criteria.json')
    for path,field in [(Path(__file__),'script_sha256'),(ROOT/'configs/part3.json','config_sha256'),(ROOT/'p4/part3/__init__.py','confidence_source_sha256')]:
        if base.sha(path)!=criterion[field]:raise ValueError('Frozen candidate preparation source changed')
    cfg=config();settings=cfg['confidence'];started=time.perf_counter();rows=[]
    for scene in base.SCENES:
        old=ROOT/'runs/part3'/scene/'seed2026';generation=old/'C1/R1/generation';rendering=old/'C1/R1/rendering'
        g=base.read(generation/'generated.json');r=base.read(rendering/'rendered.json');parent=old/'R0/checkpoints/latest.pth'
        parent_sha=base.sha(parent);old_parent_status=base.read(old/'R0/training_status.json')
        if old_parent_status['status']!='complete' or old_parent_status['checkpoint_sha256']!=parent_sha:raise ValueError('Invalid parent')
        if g['inputs']['parent_checkpoint_sha256']!=parent_sha or r['inputs']['parent_checkpoint_sha256']!=parent_sha:raise ValueError('Source R1 does not derive from this R0')
        if g['inputs']['config_hash']!=digest(cfg) or g['inputs']['rendered_manifest_sha256']!=base.sha(rendering/'rendered.json'):raise ValueError('Source protocol changed')
        check_files(generation,g['files']);check_files(rendering,r['files'])
        source_view={v['id']:v for v in r['views']};scene_out=OUT/scene;scene_out.mkdir()
        entries={'C1':[],'C2':[]};files={'C1':{},'C2':{}};pair_rows=[]
        permitted=set(base.read(ROOT/'runs/part2'/scene/'sparse/dataset/manifest.json')['input_names'])
        for generated in g['views']:
            view=source_view[generated['id']]
            if generated['K']!=view['K'] or generated['w2c']!=view['w2c']:raise ValueError('Source cameras disagree')
            if not set(generated['reference_names']).issubset(permitted):raise ValueError('Reference outside sparse training input')
            source_rgb=generation/generated['rgb'];rgb=np.asarray(Image.open(source_rgb).convert('RGB'),dtype=np.float32)/255
            references=[]
            for ref in view['reference_views']:
                references.append({**ref,'rgb':np.asarray(Image.open(rendering/(ref['prefix']+'.png')),dtype=float)/255,
                    'depth':np.load(rendering/(ref['prefix']+'_depth.npy'),allow_pickle=False),
                    'alpha':np.load(rendering/(ref['prefix']+'_alpha.npy'),allow_pickle=False)})
            confidence=supported_confidence(rgb,np.load(rendering/view['depth'],allow_pickle=False),np.load(rendering/view['alpha'],allow_pickle=False),
                view['K'],view['w2c'],references,settings['depth_tolerance'],settings['color_sigma'],settings['minimum_alpha'])
            accepted=float(confidence.mean())>=settings['minimum_mean'] and float(np.mean(confidence>0))>=settings['minimum_supported_fraction']
            prefix=view['id'];hashes={}
            for branch in ('C1','C2'):
                folder=scene_out/branch/'generation';(folder/prefix).mkdir(parents=True)
                rgb_name=prefix+'/pseudo.png';shutil.copy2(source_rgb,folder/rgb_name)
                weight=np.ones_like(confidence) if branch=='C1' else (confidence if accepted else np.zeros_like(confidence))
                np.save(folder/prefix/'confidence.npy',confidence,allow_pickle=False);np.save(folder/prefix/'weights.npy',weight,allow_pickle=False)
                for name in ('pseudo.png','confidence.npy','weights.npy'):files[branch][prefix+'/'+name]=base.sha(folder/prefix/name)
                entries[branch].append({**generated,'rgb':rgb_name,'weights':prefix+'/weights.npy','accepted':True if branch=='C1' else accepted,
                    'confidence_mean':float(confidence.mean()),'supported_fraction':float(np.mean(confidence>0)),
                    'diffusion_seconds':0.,'reused_producer_diffusion_seconds':generated.get('diffusion_seconds'),
                    'producer_rgb_sha256':base.sha(source_rgb),'producer_manifest_sha256':base.sha(generation/'generated.json'),
                    'candidate_preparation':'shared_R1_RGB_reweight_v1'})
                hashes[branch]=base.sha(folder/rgb_name)
            pair_rows.append({'id':prefix,'source_rgb_sha256':base.sha(source_rgb),'C1_sha256':hashes['C1'],'C2_sha256':hashes['C2'],
                              'RGB_exact':hashes['C1']==hashes['C2']==base.sha(source_rgb),'C2_accepted':accepted,
                              'confidence_mean':float(confidence.mean()),'supported_fraction':float(np.mean(confidence>0))})
        reader_checks={}
        for branch in ('C1','C2'):
            folder=scene_out/branch/'generation'
            inputs={**g['inputs'],'branch':branch,'candidate_preparation':'shared_R1_RGB_reweight_v1',
                    'candidate_script_sha256':base.sha(Path(__file__)),'source_generation_branch':'C1',
                    'source_generation_manifest':str((generation/'generated.json').relative_to(ROOT)),
                    'source_generation_manifest_sha256':base.sha(generation/'generated.json'),'new_diffusion_execution':False}
            manifest={'status':'complete','inputs':inputs,'views':entries[branch],'files':files[branch],
                      'generated_count':len(entries[branch]),'accepted_count':sum(v['accepted'] for v in entries[branch]),
                      'all_rejected':not any(v['accepted'] for v in entries[branch]),'diffusion_seconds':0.,
                      'candidate_only':True,'training_executed':False,'candidate_preparation':'shared_R1_RGB_reweight_v1'}
            base.save(folder/'generated.json',manifest)
            observations,receipt=read_pseudo(SimpleNamespace(round=1,branch=branch,generated=str(folder),seed=2026,origin=None),cfg,parent_sha,g['inputs']['dataset_fingerprint'])
            reader_checks[branch]={'accepted_reader_count':len(observations),'manifest_sha256':receipt,'reader_contract_passed':True}
        rows.append({'scene':scene,'parent_R0_sha256':parent_sha,'source_generation_manifest_sha256':base.sha(generation/'generated.json'),
                     'source_rendered_manifest_sha256':base.sha(rendering/'rendered.json'),'pairs':pair_rows,'reader_checks':reader_checks})
    passed=all(v['RGB_exact'] for s in rows for v in s['pairs'])
    base.save(OUT/'summary.json',{'status':'PASS' if passed else 'FAIL','scope':'CPU candidate observations prepared and validated; no training/inference, not merged',
                                'rows':rows,'seconds':time.perf_counter()-started,'criteria_sha256':base.sha(OUT/'criteria.json'),'old_artifacts_modified':False})
    print(json.dumps({'status':'PASS' if passed else 'FAIL','seconds':time.perf_counter()-started,'pairs':sum(len(s['pairs']) for s in rows)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('prepare','build'),required=True);a=p.parse_args()
    prepare() if a.mode=='prepare' else build()
