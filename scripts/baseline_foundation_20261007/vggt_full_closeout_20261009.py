"""Recompute saved official41-category AUCs without importing either evaluator."""
from bisect import bisect_left,bisect_right
from datetime import datetime,timezone
import itertools
import json
import math
from pathlib import Path

from geoquery_native_output_audit import read,save,sha

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
V=BASE/'official_vggt_co3d_full_native/v2'
OUT=BASE/'closure_20261009'


def independent_auc(rotation,translation,threshold):
    # Equivalent CDF definition with explicit final-bin closure; no NumPy
    # histogram and no call to the original/project AUC implementations.
    errors=sorted(max(r,t) for r,t in zip(rotation,translation))
    if not errors or any(not math.isfinite(e) or e<0 for e in errors):raise ValueError('Invalid error array')
    counts=[bisect_left(errors,k) for k in range(1,threshold)]
    counts.append(bisect_right(errors,threshold))
    return sum(counts)/(len(errors)*threshold)


def main():
    summary=read(V/'gpu/summary.json');criteria=read(V/'criteria.json')
    selection=read(V/'selection_verified.json');manifest=read(V/'input_manifest.json')
    invocation=read(V/'gpu/invocation.json');execution=read(V/'gpu/execution.json')
    if summary['status']!='PASS' or summary['error'] is not None or execution['returncode']!=0 or execution['timed_out']:
        raise ValueError('Native execution incomplete')
    if summary['criteria_sha256']!=sha(V/'criteria.json') or criteria['selection_sha256']!=sha(V/'selection_verified.json') or criteria['input_manifest_sha256']!=sha(V/'input_manifest.json'):
        raise ValueError('Frozen evidence changed')
    if invocation['checkpoint_sha256']!=manifest['weight']['sha256'] or invocation['slurm_job_id']!='12947045':raise ValueError('Run identity changed')
    if criteria['seed']!=0 or not criteria['fast_eval'] or criteria['use_ba'] or criteria['num_frames']!=10:
        raise ValueError('Unexpected native protocol')
    if len(criteria['categories'])!=41 or len(selection['selected'])!=399:raise ValueError('Incomplete inputs')
    if summary['attempts']!=selection['attempts']:raise ValueError('Attempt coverage changed')
    per_category={c:{'rotation':[],'translation':[],'sequences':0} for c in criteria['categories']}
    expected_files=set()
    pairs=[list(p) for p in itertools.combinations(range(10),2)]
    for expected in selection['selected']:
        p=V/'gpu/sequences'/expected['category']/(expected['sequence']+'.json');expected_files.add(p)
        row=read(p)
        for key in ('category','sequence','frame_indices','filenames','reference_w2c'):
            if row[key]!=expected[key]:raise ValueError('Sequence binding changed: '+str(p)+' '+key)
        if row['pair_indices']!=pairs or len(row['rotation_error_deg'])!=45 or len(row['translation_error_deg'])!=45:
            raise ValueError('Pair order/count mismatch')
        if not all(row['prediction_finite'].values()):raise ValueError('Nonfinite model prediction')
        if not all(math.isfinite(x) and 0<=x<=180 for x in row['rotation_error_deg']):raise ValueError('Rotation error range')
        if not all(math.isfinite(x) and 0<=x<=90 for x in row['translation_error_deg']):raise ValueError('Translation direction error range')
        dest=per_category[row['category']]
        dest['rotation'].extend(row['rotation_error_deg']);dest['translation'].extend(row['translation_error_deg']);dest['sequences']+=1
    if expected_files!=set((V/'gpu/sequences').rglob('*.json')):raise ValueError('Unexpected sequence files')
    numeric=[];max_delta=0.
    for category,data in per_category.items():
        native=summary['native_per_category_results'][category]
        if data['rotation']!=native['rError'] or data['translation']!=native['tError']:raise ValueError('Saved aggregation order differs')
        row={'category':category,'sequences':data['sequences'],'pairs':len(data['rotation'])}
        for threshold in (3,5,15,30):
            key='Auc_'+str(threshold);value=independent_auc(data['rotation'],data['translation'],threshold)
            delta=abs(value-native[key]);max_delta=max(max_delta,delta)
            if delta>criteria['numeric_consistency_tolerance']['atol']:raise ValueError('Independent AUC mismatch')
            row[key]=value
        numeric.append(row)
    means={k:math.fsum(row[k] for row in numeric)/41 for k in ('Auc_3','Auc_5','Auc_15','Auc_30')}
    for key,value in means.items():
        if abs(value-summary['native_final_mean_auc_fraction'][key])>1e-12:raise ValueError('Final macro mean mismatch')
    reference=criteria['author_reference']['percent']
    result={'status':'FULL41_NATIVE_EXECUTION_INPUT_BINDING_AND_INDEPENDENT_AUC_PASS',
        'recorded_utc':datetime.now(timezone.utc).isoformat(),'command':'python -B scripts/baseline_foundation_20261007/vggt_full_closeout_20261009.py',
        'script_sha256':sha(Path(__file__)),'GPU_seconds_for_this_check':0,'job_id':'12947045',
        'coverage':{'categories':41,'sequences':399,'frames':3990,'pose_pairs':17955},
        'metrics':[{'metric':key.replace('Auc_','AUC@'),'ours_percent':value*100,'official_FF_Quick_percent':reference[key],
                    'signed_delta_percentage_points':value*100-reference[key]} for key,value in means.items()],
        'per_category':numeric,'maximum_independent_category_AUC_error':max_delta,
        'aggregation':'macro mean over41categories; each category pools all selected sequence pairs',
        'reference_metric':'AUC of max(rotation error, sign-invariant translation direction error), in degrees',
        'official_commit':manifest['source'],'weight_sha256':invocation['checkpoint_sha256'],
        'official_protocol_execution':'PASS_FULL41_FF_QUICK_NO_BA',
        'official_numerical_equivalence':'UNVERIFIED_NO_PREDECLARED_SCORE_THRESHOLD',
        'scope':'VGGT official pose quick benchmark only; no new project3DGS training or test-set change',
        'raw_evidence_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in [V/'gpu/summary.json',V/'gpu/execution.json',V/'gpu/invocation.json',V/'criteria.json',V/'selection_verified.json',V/'input_manifest.json']}}
    save(OUT/'vggt_full_acceptance.json',result)
    print(json.dumps({k:result[k] for k in ['status','coverage','metrics','maximum_independent_category_AUC_error']}))


if __name__=='__main__':main()
