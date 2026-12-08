# 初学者注释镜像｜原始文件：p4/baseline_results.py
# 仅供阅读；实际训练/评估请运行项目根目录下的原文件，不要执行本镜像。
# 原文件字节哈希用于冻结证据和断点恢复；本文件只增加普通注释/空行，不改程序语句。
# 测试集正式汇总入口：从已完成评估重选固定图像，产生新的可追溯表，不覆盖旧报告。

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


# 只接受 complete 且非 diagnostic 的正确 split；输出必须是新目录。
# 这一步是低成本 CPU 汇总，不会重新训练模型，也不根据 PNG 重算浮点指标。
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
    # 统一方法间的评估图片范围，而非统一其训练输入/训练预算；公平性还需要说明所属比较组。
    selected=select_saved_rows(scene,source_rows,policy,split)
    manifest=load_json(prepared/'manifest.json')
    expected_original={r['image_name'] for r in manifest['frames'] if r['split']==split}
    actual_names={r['image_name'] for r in source_rows}
    allowed=set(policy['scenes'][scene][split+'_names'])
    if actual_names not in (expected_original,allowed):
        raise ValueError('Source must be either the complete old test set or the exact approved subset')
    # 生成结果前再次验证真实参考图和已保存预测图，保证数字确实对应这些文件。
    for row in selected:
        name=row['image_name']
        if sha256(prepared/split/'images'/name)!=row['target_sha256']:
            raise ValueError('Actual reference RGB changed')
        render=(source/row['render_path']).resolve()
        if not render.is_relative_to(source.resolve()) or sha256(render)!=row['render_sha256']:
            raise ValueError('Actual saved prediction changed or path escaped evaluation folder')
    metrics={}
    # PSNR、SSIM 越高越好，LPIPS-Alex 越低越好。每项都是当前获准图片上的算术平均。
    for key in ('psnr_db','ssim','lpips_alex'):
        values=[row[key] for row in selected]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in values):
            raise ValueError('This frozen baseline release expects finite recorded metrics')
        metrics[key]=math.fsum(values)/len(values)
    metrics.update(frames=len(selected),aggregation='arithmetic_mean_per_image')
    # 收据保留原评估路径/哈希、模型输入身份、协议名与覆盖率。
    # 这份汇总不能补出缺失训练集指标、多 seed 标准差或未执行实验的结果。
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
        # 测试场景此前已查看过的事实仍需披露；内容去重不会让它重新成为完全未使用过的盲测。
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
