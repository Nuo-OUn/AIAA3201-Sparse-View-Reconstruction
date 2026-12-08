"""Canonical baseline/innovation test aggregation under the approved RGB scope.

Usage: python -m p4.baseline_results --source SAVED_EVALUATION --output NEW_FOLDER
The native evaluator may save the original test set. This mandatory publication
entry selects the same frozen content-disjoint targets for every method.
It never retrains, rerenders, changes old metrics or overwrites an output folder.
"""
import argparse
import json
import math
from pathlib import Path

from p4.common import ROOT, load_json, sha256
from p4.evaluation_protocol import POLICY, select_saved_rows, verify_policy_sources


def save(path, value):
    with path.open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def aggregate(source, output, *, split='test', policy_path=POLICY):
    source,output=Path(source),Path(output)
    if output.exists():
        raise FileExistsError('Preserve all old or partial publication results; select a new output')
    summary=load_json(source/'summary.json')
    if summary.get('status')!='complete' or summary.get('diagnostic') is not False or summary.get('split')!=split:
        raise ValueError('Need a complete, non-diagnostic saved evaluation of the exact requested split')
    scene=summary['scene']
    prepared=ROOT/'data/prepared'/scene
    policy=verify_policy_sources(scene,prepared,policy_path)
    source_rows=load_json(source/'per_frame.json')
    if sha256(source/'per_frame.json')!=summary.get('per_frame_sha256'):
        raise ValueError('Saved metric provenance mismatch')
    selected=select_saved_rows(scene,source_rows,policy,split)
    manifest=load_json(prepared/'manifest.json')
    expected_original={r['image_name'] for r in manifest['frames'] if r['split']==split}
    actual_names={r['image_name'] for r in source_rows}
    allowed=set(policy['scenes'][scene][split+'_names'])
    if actual_names not in (expected_original,allowed):
        raise ValueError('Source must be either the complete old test set or the exact approved subset')
    for row in selected:
        name=row['image_name']
        if sha256(prepared/split/'images'/name)!=row['target_sha256']:
            raise ValueError('Actual reference RGB changed')
        render=(source/row['render_path']).resolve()
        if not render.is_relative_to(source.resolve()) or sha256(render)!=row['render_sha256']:
            raise ValueError('Actual saved prediction changed or path escaped evaluation folder')
    metrics={}
    for key in ('psnr_db','ssim','lpips_alex'):
        values=[row[key] for row in selected]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError('This frozen baseline release expects finite recorded metrics')
        metrics[key]=math.fsum(values)/len(values)
    metrics.update(frames=len(selected),aggregation='arithmetic_mean_per_image')
    result={'status':'complete','schema_version':1,'scene':scene,'split':split,
        'evaluation_protocol':policy['name'],'evaluation_protocol_sha256':sha256(policy_path),
        'coverage':{'selected':len(selected),'original_'+split:len(expected_original)},
        'metrics':metrics,split+'_names':[r['image_name'] for r in selected],
        'source_evaluation':str(source),'source_summary_sha256':sha256(source/'summary.json'),
        'source_per_frame_sha256':sha256(source/'per_frame.json'),
        'per_frame_render_paths_relative_to':str(source),
        'source_metric_protocol':summary.get('metric_protocol'),
        'source_model_inputs':summary.get('inputs'),
        'pose_metrics_unchanged':summary.get('pose_metrics'),
        'metric_values_recomputed_from_images':False,'only_membership_and_aggregation_changed':True,
        'training_modified':False,'model_modified':False,'gpu_seconds':0,
        'prior_observation_disclosure':policy['validation_warning']}
    output.mkdir(parents=True,exist_ok=False)
    save(output/'per_frame.json',selected)
    result['per_frame_sha256']=sha256(output/'per_frame.json')
    save(output/'summary.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=aggregate(args.source,args.output)
    print(json.dumps({'status':result['status'],'scene':result['scene'],'coverage':result['coverage'],'metrics':result['metrics']}))


if __name__=='__main__':main()
