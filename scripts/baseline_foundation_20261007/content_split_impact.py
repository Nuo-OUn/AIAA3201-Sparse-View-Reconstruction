"""Content-only sensitivity report from preserved per-frame metrics, not adoption."""
import hashlib,json,math
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/baseline_foundation_20261007/closure_20261008/content_split'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,indent=2,allow_nan=False)


def main():
    audited=read(OUT/'Re10k-1.json')
    frames={r['name']:r for r in audited['frames']}
    key='decoded_rgb_sha256'
    tests=[r['name'] for r in audited['frames'] if r['split']=='test']
    clean=audited['identity_checks'][key]['test_content_unseen_in_train_or_validation']
    # Select/commit the candidate membership solely from image identity before reading scores.
    save(OUT/'clean9_candidate_protocol.json',{'status':'DRAFT_NOT_ADOPTED','scene':'Re10k-1',
        'test_names':clean,'test_selection':'Original test minus any decoded RGB identical to any training or validation RGB',
        'threshold':'Exact equality only; no score selection','source_audit_sha256':sha(OUT/'Re10k-1.json'),
        'training_and_checkpoints_changed':False,'main_tables_changed':False,'approval_required_to_adopt':True,
        'limits':['9/35 original test coverage only','Source video consecutive frames remain correlated',
                  'Prior development observations are disclosed; this is not a fresh independent benchmark']})
    sets={}
    for setting in ('full','sparse'):
        path=ROOT/f'runs/part2/Re10k-1/{setting}/input_manifest.json'
        names=[r['name'] for r in read(path)['frames']]
        sets['i3dgs_'+setting+'_input']=(names,path)
    for method in ('colmap','vggt','vggt_omega'):
        path=ROOT/f'runs/part1/Re10k-1/{method}/dataset/manifest.json'
        sets['part1_'+method+'_initialization']=([r['name'] for r in read(path)['frames']],path)
    path=ROOT/'runs/part3/Re10k-1/seed2026/R0/cameras.json'
    sets['part3_GS_optimization_reference_RGB']=([r['img_name'] for r in read(path)],path)
    # Its parent reconstruction saw the complete sparse input, not just retained keyframes.
    sets['part3_upstream_sparse_parent_input']=sets['i3dgs_sparse_input']
    scopes=[]
    for label,(names,path) in sets.items():
        assert all(n in frames and frames[n]['split']=='train' for n in names)
        contents={frames[n][key] for n in names}
        overlap=[n for n in tests if frames[n][key] in contents]
        scopes.append({'stage':label,'input_names':names,'source':str(path.relative_to(ROOT)),
                      'source_sha256':sha(path),'test_RGB_seen_names':overlap,'test_RGB_seen_count':len(overlap)})
    prior=read(ROOT/'runs/validation_stage01_20261007/stage1_saved_artifacts/per_group.json')
    cases=[]
    for item in prior:
        if '/Re10k-1/' not in item['case']:continue
        path=ROOT/item['case']/'per_frame.json'
        assert sha(path)==item['per_frame_sha256']
        cases.append(path)
    cases.extend(sorted((ROOT/'runs/part3_baseline_v1_candidate/Re10k-1').glob('seed2026/C*/R*/evaluation/test/iteration_*/per_frame.json')))
    comparisons=[]
    metric_names=('psnr_db','ssim','lpips_alex')
    for path in cases:
        all_rows=read(path)
        assert sorted(r['image_name'] for r in all_rows)==sorted(tests)
        selected=[r for r in all_rows if r['image_name'] in clean]
        assert len(selected)==9
        for r in all_rows:
            assert r['target_sha256']==frames[r['image_name']]['processed_sha256']
        means=lambda rows:{k:math.fsum(float(r[k]) for r in rows)/len(rows) for k in metric_names}
        comparisons.append({'source':str(path.relative_to(ROOT)),'source_sha256':sha(path),
                            'original_35':means(all_rows),'candidate_clean9':means(selected),'per_frame_clean9':selected})
    zero=[['00029.png','00030.png'],['00199.png','00198.png']]
    save(OUT/'impact_and_candidate_metrics.json',{
        'status':'DIAGNOSTIC_ONLY_NOT_ADOPTED','per_stage_content_overlap':scopes,'metric_groups':comparisons,
        'confirmed_zero_baseline_pairs_have_identical_RGB':[{'names':pair,'identical':frames[pair[0]][key]==frames[pair[1]][key]} for pair in zero],
        'gpu_seconds':0,'model_outputs_modified':False,'main_protocol_modified':False,
        'candidate_protocol_sha256':sha(OUT/'clean9_candidate_protocol.json'),
        'minimum_repair':'After approval, create separate clean-content evaluation tables using retained per-frame metrics; no rerender or retraining required for this restricted nine-frame claim.',
        'alternative':'A larger content-disjoint split changes training membership and needs a separately approved selective Re10k rerun plan.'})
    print(json.dumps({'status':'DIAGNOSTIC_ONLY_NOT_ADOPTED','groups':len(comparisons),
                      'overlap_by_stage':{r['stage']:r['test_RGB_seen_count'] for r in scopes},'clean_test':clean}))


if __name__=='__main__':main()
