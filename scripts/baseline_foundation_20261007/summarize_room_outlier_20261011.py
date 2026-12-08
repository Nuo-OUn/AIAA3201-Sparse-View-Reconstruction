"""Independent CPU closeout of immutable GPU diagnosis; no new formal scores."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'runs/baseline_foundation_20261007/followthrough_20261009'
FIRST=PARENT/'room_outlier_diagnosis_20261010'
SCOPE=PARENT/'room_outlier_scope_20261011'
OUT=PARENT/'room_outlier_closeout_20261011'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(test,message):
    if not test:raise ValueError(message)
def save_immutable(p,value):
    payload=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if p.exists():require(p.read_text(encoding='utf-8')==payload,'Existing review differs: '+str(p))
    else:
        with p.open('x',encoding='utf-8') as f:f.write(payload)


def main():
    manifest=read(OUT/'collection_manifest.json')
    for r in manifest['source_files']:
        p=PARENT/r['relative_path']
        require(p.is_file() and p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],'Imported evidence drift: '+str(p))
    cpu=read(FIRST/'cpu/completed.json');gpu=read(FIRST/'gpu/completed.json')
    scope=read(SCOPE/'completed.json');plan=read(SCOPE/'criteria.json');frames=read(SCOPE/'frames.json')
    require(scope['criteria_sha256']==sha(SCOPE/'criteria.json'),'Scope criteria drift')
    require(scope['frames_sha256']==sha(SCOPE/'frames.json'),'Scope frames drift')
    require(plan['prior_result_sha256']==sha(FIRST/'gpu/completed.json'),'Wrong predecessor')
    require(all(v['exact_equal'] and v['max_abs_difference']==0 for v in cpu['export_comparison'].values()),'Export mismatch')
    require(gpu['original_models_unchanged'] and scope['original_model_unchanged'],'Original model modified')
    require(gpu['models']['project_30000']['capture_vs_PLY_render']['exact_equal'],'PLY render mismatch')
    require(len(frames)==311 and len({r['name'] for r in frames})==311,'Frame coverage invalid')
    for label,key in [('train','train_names'),('test','test_names')]:
        require({r['name'] for r in frames if r['split']==label}==set(plan[key]),'Wrong '+label+'scope')
    require(all(r['layout_preserves_matrix_values'] and r['layout_center_vs_native']['equal'] and r['center_only_render']['equal'] for r in frames),
            'Camera-layout causal explanation incomplete')
    require(all(r['matrix_comparisons'][k]['equal'] for r in frames for k in ('world_view_transform','projection_matrix','full_proj_transform')),
            'Other matrix differences remain')
    # Independently bind GPU replay to the previous immutable39frame evaluation
    # receipt, not just to a self-reported successful job.
    previous=PARENT/'debug_closeout_20261010/evidence/runs/baseline_foundation_20261007/followthrough_20261009/gs_room_debug_v1/evaluation/frames.json'
    old={r['source_image']:r for r in read(previous)}
    tests=[r for r in frames if r['split']=='test']
    for r in tests:
        require(r['saved_test_PNG_exact'] and r['saved_test_PNG_sha256']==old[r['name']]['prediction_png_sha256'],
                'Saved native replay differs from original evaluation')
    gt_path=PARENT/'debug_closeout_20261010/images/gt_00013.png'
    require(sha(gt_path)==old['DSCF4771.JPG']['GT_png_sha256'],'Wrong diagnostic GT')
    gt=np.asarray(Image.open(gt_path).convert('RGB'),dtype=np.float64)/255
    values={}
    for name,filename in [('unmodified','unmodified.png'),('without_518799','diagnostic_without_518799.png'),
                          ('without_geometry_candidates','diagnostic_without_candidates.png')]:
        p=FIRST/'gpu/project_30000'/filename
        pred=np.asarray(Image.open(p).convert('RGB'),dtype=np.float64)/255
        require(pred.shape==gt.shape,'Diagnostic image dimensions differ')
        mse=float(np.mean((pred-gt)**2));psnr=float(-10*np.log10(mse))
        model=gpu['models']['project_30000']
        expected=(model['diagnostic_metric'] if name=='unmodified' else
                  next(t['diagnostic_metric'] for t in model['candidate_trials'] if t['id']==518799) if name=='without_518799' else
                  model['all_candidates_disabled']['diagnostic_metric'])
        # CPU arithmetic crosscheck only; NOT a quality-equivalence tolerance.
        bound=64*np.finfo(np.float64).eps*(abs(psnr)+abs(expected['PSNR_RGB_PNG'])+1)
        require(abs(psnr-expected['PSNR_RGB_PNG'])<=bound,'Independent PNG PSNR disagreement')
        values[name]={'MSE':mse,'PSNR':psnr,'source_sha256':sha(p),'arithmetic_rounding_bound_dB':bound}
    point=gpu['models']['project_30000']['most_influential_by_render_RMS'][0]
    require(point['id']==518799,'Dominant image-effect ID changed')
    by_split={}
    for label in ['train','test']:
        part=[r for r in frames if r['split']==label]
        by_split[label]={'frames':len(part),'zero_fixed3_effect':sum(r['fixed3_opacity_ablation']['RMS']==0 for r in part),
             'max_fixed3_RMS':max(r['fixed3_opacity_ablation']['RMS'] for r in part),
             'max_original_camera_render_abs_difference':max(r['original_render']['max_abs'] for r in part),
             'original_bitwise_render_matches':sum(r['original_render']['equal'] for r in part)}
    result={'status':'PASS_SAVED_MODEL_CAUSAL_DIAGNOSIS_WITH_EXPLICIT_REMAINING_LIMITS',
            'source_manifest_sha256':sha(OUT/'collection_manifest.json'),'source_files_verified':len(manifest['source_files']),
            'original_evaluation_frames_sha256':sha(previous),'review_script_sha256':sha(Path(__file__).resolve()),
            'CPU_allocation_seconds':24,'GPU_allocation_seconds':66,'new_CNY':0,'committed_project_CNY':manifest['committed_project_CNY'],
            'same_model_native_replay_frames':39,'camera_scope_frames':311,'layout_corrected_exact_centers':311,
            'center_only_corrected_exact_renders':311,'prior_zero_tolerance_camera_check':'FAIL retained; stride-dependent FP32 inverse rounding causally isolated',
            'strict_isotropic_rotation_update_check':'Prior FAIL retained; not resolved by this renderer-only check',
            'dominant_occluder_id':518799,'occluder_present_in_17165_checkpoint':True,
            'diagnostic_PNG_metrics_only':values,'view_scope':by_split,
            'artifact_classification':'CONFIRMED_VIEW_DEPENDENT_MODEL_ARTIFACT',
            'implementation_bug_causing_artifact':'UNVERIFIED; serialization, saved-model renderer and resume-created-only explanations excluded in checked scope',
            'why_training_formed_these_parameters':'UNVERIFIED; no new training or repeat-variance test',
            'original_models_and_formal_metrics':'RETAIN_UNCHANGED',
            'required_reevaluation_from_new_findings':[],'required_retraining_from_new_findings':[],
            'METHOD_FAILURE':'Not established as a general method-level conclusion',
            'no_test_selected_model_repair':True}
    rows=[
      {'component':'room checkpoint/PLY export and native replay','implementation':'PASS','official_reproduction':'N/A','project_adaptation':'PASS',
       'comparison_fairness':'N/A','scope':'Six exact parameter arrays; one capture/PLY float render;39existing native PNG replays',
       'blocking_issue':None,'evidence':['../room_outlier_diagnosis_20261010/cpu/completed.json','../room_outlier_scope_20261011/frames.json'],
       'minimal_next_step':'No repair required in this checked scope'},
      {'component':'same-model camera path','implementation':'PASS','official_reproduction':'N/A','project_adaptation':'PASS',
       'comparison_fairness':'PASS','scope':'311room cameras: geometry matrices exact; FP32 inverse-layout rounding explained, center-only intervention yields311exact renders',
       'blocking_issue':'Original bitwise strict check remainsFAIL; this PASS is geometric/interface correctness, not bitwise identity or arbitrary data coverage',
       'evidence':['../room_outlier_scope_20261011/completed.json'],'minimal_next_step':'Preserve documented rounding behavior; do not merge an unneeded numerical change'},
      {'component':'room30k quality difference','implementation':'UNVERIFIED','official_reproduction':'UNVERIFIED','project_adaptation':'UNVERIFIED',
       'comparison_fairness':'PASS','scope':'Only frozen room official-reproduction pair; dominant floater directly verified, already present before continuation',
       'blocking_issue':'Training formation cause and full-run variation not measured; no general METHOD_FAILURE claim',
       'evidence':['../room_outlier_diagnosis_20261010/gpu/completed.json','../room_outlier_scope_20261011/frames.json'],
       'minimal_next_step':'If statistical backend equivalence is required, prepare predeclared native/project repeat study; each >30minute experiment needs confirmation'}]
    save_immutable(OUT/'results.json',result);save_immutable(OUT/'acceptance_table.json',rows)
    print(json.dumps({'status':result['status'],'verified_files':result['source_files_verified'],
                      'camera_scope':311,'original_test_replays':39,'formal_results_changed':False}))


if __name__=='__main__':main()
