"""Regression using real audited identities; no rendering, downloads or GPU."""
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from p4.evaluation_protocol import POLICY,VALIDATION_POLICY,select_saved_rows


def main():
    validation=json.loads(VALIDATION_POLICY.read_text(encoding='utf8'))
    test=json.loads(POLICY.read_text(encoding='utf8'))
    tests=[]
    assert hashlib.sha256(POLICY.read_bytes()).hexdigest()=='9a8559ed7cf5d205037c0b8e5b0528df22b5e86dc573cdb8299073de5d49c455'
    tests.append('approved test policy bytes unchanged')
    cases={}
    for scene,scope in validation['scenes'].items():
        audit=json.loads((ROOT/scope['audit_path']).read_text())
        frames=audit['frames']
        rows=[{'image_name':f['name'],'target_sha256':f['processed_sha256'],'psnr_db':i}
              for i,f in enumerate(frames) if f['split']=='validation']
        chosen=select_saved_rows(scene,rows,validation,'validation')
        assert len(chosen)=={'Re10k-1':11,'DL3DV-2':38,'Waymo-405841':25}[scene]
        assert [x['image_name'] for x in chosen]==scope['validation_names']
        forbidden={f['decoded_rgb_sha256'] for f in frames if f['split']=='train' or f['name'] in test['scenes'][scene]['test_names']}
        hashes={f['name']:f['decoded_rgb_sha256'] for f in frames}
        assert not {hashes[x['image_name']] for x in chosen}&forbidden
        assert len({hashes[x['image_name']] for x in chosen})==len(chosen)
        if scene=='Re10k-1':
            assert sum(hashes[x['image_name']] in forbidden for x in rows)==24
            tests.append('old validation35 fails24 content checks; new11 passes')
        tests.append(scene+' exact validation count and independent content')
        cases[scene]=rows
    rows=cases['Re10k-1']
    altered=copy.deepcopy(rows)
    for r in altered:r['psnr_db']=-r['psnr_db']
    assert [r['image_name'] for r in select_saved_rows('Re10k-1',altered,validation,'validation')]==validation['scenes']['Re10k-1']['validation_names']
    tests.append('no metric-dependent validation selection')
    corrupted=copy.deepcopy(rows)
    next(r for r in corrupted if r['image_name']=='00020.png')['target_sha256']='changed'
    for label,source,scope,split in [
        ('test policy used for validation',rows,test,'validation'),
        ('validation policy used for test',rows,validation,'test'),
        ('duplicate source',rows+[rows[0]],validation,'validation'),
        ('missing required target',[r for r in rows if r['image_name']!='00020.png'],validation,'validation'),
        ('changed target bytes',corrupted,validation,'validation'),
        ('unapproved policy',rows,{**validation,'status':'DRAFT'},'validation'),
    ]:
        try:select_saved_rows('Re10k-1',source,scope,split)
        except ValueError:tests.append('reject '+label)
        else:raise AssertionError(label)
    index=json.loads((ROOT/'runs/baseline_v1_evaluation_20261008/index.json').read_text())
    for case in index['cases']:
        summary=json.loads((ROOT/case['summary_path']).read_text())
        rows=json.loads((ROOT/case['summary_path']).with_name('per_frame.json').read_text())
        chosen=select_saved_rows(case['scene'],rows,test,'test')
        assert chosen==rows
        for metric in ('psnr_db','ssim','lpips_alex'):
            assert math.fsum(r[metric] for r in chosen)/len(chosen)==case['metrics'][metric]==summary['metrics'][metric]
    tests.append('all36 published test cases retain exact rows and means')
    print(json.dumps({'status':'PASS','count':len(tests),'tests':tests,'gpu_seconds':0,
                      'validation_counts':{s:len(v['validation_names']) for s,v in validation['scenes'].items()},
                      'prior_test_results_changed':False}))


if __name__=='__main__':main()
