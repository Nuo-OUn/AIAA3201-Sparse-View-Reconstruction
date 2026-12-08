"""Regression on the real frozen RGB identities, no images/training/GPU."""
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from p4.evaluation_protocol import select_saved_test_rows,POLICY


def main():
    policy=json.loads(POLICY.read_text(encoding='utf8'))
    tests=[]
    all_rows={}
    for scene,scope in policy['scenes'].items():
        audit=json.loads((ROOT/scope['audit_path']).read_text())
        rows=[dict(image_name=r['name'],target_sha256=r['processed_sha256'],psnr_db=0)
              for r in audit['frames'] if r['split']=='test']
        selected=select_saved_test_rows(scene,rows,policy)
        assert [r['image_name'] for r in selected]==scope['test_names']
        assert len(selected)=={'Re10k-1':9,'DL3DV-2':39,'Waymo-405841':25}[scene]
        forbidden={r['decoded_rgb_sha256'] for r in audit['frames'] if r['split'] in ('train','validation')}
        identities={r['name']:r['decoded_rgb_sha256'] for r in audit['frames']}
        assert not {identities[r['image_name']] for r in selected}&forbidden
        if scene=='Re10k-1':
            assert sum(identities[r['image_name']] in forbidden for r in rows)==26
            tests.append('regression: old35 violates content isolation26 times; approved9 has zero')
        tests.append(scene+' exact scope and content isolation')
        all_rows[scene]=rows
    rows=all_rows['Re10k-1']
    changed=copy.deepcopy(rows)
    for i,r in enumerate(changed):r['psnr_db']=99999-i
    assert [r['image_name'] for r in select_saved_test_rows('Re10k-1',changed,policy)]==policy['scenes']['Re10k-1']['test_names']
    tests.append('score-independent membership')
    cases=[]
    cases.append(('duplicate source',rows+[rows[0]],policy))
    cases.append(('missing required target',[r for r in rows if r['image_name']!='00000.png'],policy))
    wrong=copy.deepcopy(rows);wrong[0]['target_sha256']='wrong'
    cases.append(('wrong target bytes',wrong,policy))
    unapproved=copy.deepcopy(policy);unapproved['status']='DRAFT'
    cases.append(('unapproved protocol',rows,unapproved))
    for label,inputs,scope in cases:
        try:select_saved_test_rows('Re10k-1',inputs,scope)
        except ValueError:tests.append('reject '+label)
        else:raise AssertionError(label)
    try:select_saved_test_rows('unknown',rows,policy)
    except ValueError:tests.append('reject unaudited scene')
    else:raise AssertionError('unaudited scene')
    print(json.dumps({'status':'PASS','count':len(tests),'tests':tests,'gpu_seconds':0}))


if __name__=='__main__':main()
