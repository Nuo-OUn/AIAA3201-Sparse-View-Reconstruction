"""Publish36 existing baseline cases using approved test memberships on CPU."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from p4.baseline_results import aggregate,save
from p4.evaluation_protocol import POLICY


def main():
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('Use allocated CPU resources for pixel hashes')
    output=ROOT/'runs/baseline_v1_evaluation_20261008'
    if output.exists():raise FileExistsError('Preserve previous adoption output')
    prior=json.loads((ROOT/'runs/validation_stage01_20261007/stage1_saved_artifacts/per_group.json').read_text())
    paths=[]
    for row in prior:
        case=row['case']
        if case.startswith('runs/part3/') and ('/C1/' in case or '/C2/' in case):
            case=case.replace('runs/part3/','runs/part3_baseline_v1_candidate/',1)
        paths.append(case)
    assert len(paths)==36 and len(set(paths))==36
    output.mkdir(parents=True)
    plan={'source_cases':paths,'protocol_sha256':hashlib.sha256(POLICY.read_bytes()).hexdigest(),
          'all_gpu_seconds':0,'job_id':os.environ['SLURM_JOB_ID'],'old_results_preserved':True}
    save(output/'inputs.json',plan)
    rows=[]
    for case in paths:
        relative=Path(case).relative_to('runs')
        summary=aggregate(ROOT/case,output/relative)
        rows.append({'source_case':case,'summary_path':str((output/relative/'summary.json').relative_to(ROOT)),
                     'scene':summary['scene'],'coverage':summary['coverage'],'metrics':summary['metrics'],
                     'protocol_sha256':summary['evaluation_protocol_sha256']})
    save(output/'index.json',{'status':'PROJECT_EVALUATION_CORRECTED_NOT_FULL_BASELINE_FROZEN',
        'cases':rows,'count':len(rows),'gpu_seconds':0,'source_protocol_sha256':plan['protocol_sha256'],
        'scope':'Only saved RGB metric membership/aggregation; camera/trajectory and official benchmark validation are separate.'})
    lines=['# Baseline 正式项目评估表（内容隔离 v1）','',
        'Re10k 使用已批准9张不与训练/验证重复的测试图；DL3DV39张、Waymo25张。保留相同指标与预测，未重新训练。此表修复测试图片内容重叠，不代表全部官方复现已验收。','',
        '| 场景 | 来源 | 覆盖 | PSNR | SSIM | LPIPS-Alex |','|---|---|---|---:|---:|---:|']
    for row in rows:
        m=row['metrics'];c=row['coverage']
        lines.append(f"| {row['scene']} | {row['source_case']} | {c['selected']}/{c['original_test']} | {m['psnr_db']:.5f} | {m['ssim']:.5f} | {m['lpips_alex']:.5f} |")
    (output/'RESULTS.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({'status':'COMPLETE','groups':len(rows),'test_counts':{'Re10k-1':9,'DL3DV-2':39,'Waymo-405841':25},'gpu_seconds':0}))


if __name__=='__main__':main()
