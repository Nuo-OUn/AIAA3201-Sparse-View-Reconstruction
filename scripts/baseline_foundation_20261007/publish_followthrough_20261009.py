"""Publish immutable scoped followthrough evidence, without promoting diagnostics."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tarfile
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
OUT = BASE / 'followthrough_20261009'
sys.path.insert(0, str(ROOT / 'scripts'))
from submit_job import query


def main():
    dest = OUT / 'closeout_v1'
    dest.mkdir(exist_ok=False)
    gs = read(OUT / 'gs_room/short_comparison.json')
    rng = read(OUT / 'review/gs_room_initial_rng_review_20261009.json')
    i3 = read(OUT / 'i3dgs/gpu_summary.json')
    assert gs['status'] == 'PASS_PREDECLARED_SHORT_GATES'
    assert rng['status'] == 'PASS_FOUR_INITIAL_RNG_STREAMS'
    assert i3['status'] == 'PASS_SCOPED_RELOAD_AND_VALIDATION'
    ids = ['12959955','12959957','12959959','12959964','12959990']
    for folder in ['submission_extra_full_prepare', 'submission_extra_rotation', 'submission_extra_storage']:
        p = OUT / folder / 'forecast.json'
        if p.exists(): ids.append(str(read(p)['job_id']))
    raw = query(['sacct','-X','-n','-P','-j',','.join(ids),
        '--format=JobID,State,Start,End,ElapsedRaw,ExitCode,AllocTRES'])
    jobs = []
    for line in raw.splitlines():
        v = line.split('|')
        if v[0] in ids:
            assert v[1] == 'COMPLETED' and v[5] == '0:0', line
            jobs.append(dict(zip(['id','state','start_beijing','end_beijing','elapsed_seconds','exit','resources'], v[:7])))
    assert len(jobs) == len(ids)
    gpu = sum(int(j['elapsed_seconds']) for j in jobs if 'gres/gpu=' in j['resources'])
    paid = read(BASE / 'remaining_20261009/accounting.json')['project_paid_committed_CNY']
    save(dest / 'accounting.json', {'jobs':jobs,'raw_sacct':raw,'new_GPU_seconds':gpu,
        'prior_validation_GPU_seconds':9123,'cumulative_validation_GPU_seconds':9123+gpu,
        'new_paid_CNY':0,'prior_project_paid_committed_CNY':paid,
        'scope':'Completed short verification jobs only; future full training not included.'})
    old = read(BASE / 'remaining_20261009/source_preservation.json')
    checks = [{**v,'current_sha256':sha(ROOT / v['path'])} for v in old['files']]
    assert all(v['sha256'] == v['current_sha256'] for v in checks)
    index = ROOT / 'runs/baseline_v1_evaluation_20261008/index.json'
    assert sha(index) == old['formal_result_index_sha256']
    save(dest / 'source_preservation.json', {'status':'PASS','files':checks,
        'formal_result_index_sha256':sha(index),'formal_results_replaced':False})
    table = read(BASE / 'remaining_20261009/acceptance_table.json')
    table.update(recorded_utc=datetime.now(timezone.utc).isoformat(),
        release_status='SCOPED_SHORT_VALIDATION_COMPLETE_LONG_AND_FAIRNESS_LIMITS_REMAIN')
    table['budget'] = read(dest / 'accounting.json')
    for item in table['components']:
        if item['component'].startswith('i3dgs'):
            item['valid_scope'] += '；8终态独立重载及88张批准验证图通过；0/1/10/100epoch全部保留，不按分数挑选终态'
            item['blockers'] += '；默认30次更新不能代表充分优化；增加更新后部分指标/视图退化，收敛与充分优化公平性仍未验证'
            item['evidence'] += ['followthrough_20261009/i3dgs/gpu_summary.json','followthrough_20261009/i3dgs/interpretation.json']
        if item['component'].startswith('GS长训练'):
            item['valid_scope'] += '；官方room三路1000步、272相机、112627点、四RNG初态、LR/采样/调度通过。首步旋转严格容差未通过，不能概括为全部更新等价。'
            item['blockers'] = '原生自身与项目均出现首步旋转超容差及增密后分叉；长期等价未验证。严格失败证据保留，不以重复差异重新定义容差。'
            item['evidence'] += ['followthrough_20261009/gs_room/short_comparison.json','followthrough_20261009/review/gs_room_initial_rng_review_20261009.json']
            item['evidence'] += ['followthrough_20261009/review/gs_room_rotation_review_20261009.json']
            item['valid_scope'] += '；独立CPU公式复现Adam放大近零旋转梯度的首步幅度，误差不超过2.81e-10；原非零梯度具体来源和长期影响未验证'
    table['result_disposition']['unverified'] += ['i3dgs100epoch是否收敛；终态之间的验证分数不构成协议选择批准']
    table['source_preservation'] = '49 frozen source/config hashes and formal36-result index remain unchanged.'
    save(dest / 'acceptance_table.json', table)
    lines = [
        '# 后续 baseline 验证实测结果', '',
        '本轮完成官方 room 三路 1000 步与 i3dgs 八个终态的独立检查。正式训练代码、36组结果索引和旧模型保持原状。完整 baseline 验证仍有明确范围限制。', '',
        f'本批 GPU 共 {gpu} 秒（{gpu/60:.2f} 分钟），新增费用 0 元；累计验证 {(9123+gpu)/60:.2f} GPU 分钟。逐项作业、命令、北京时间预计窗口见 accounting.json 和各 submission 目录。', '',
        '## GS：哪些检查通过，哪些没有', '',
        '- 272 个训练相机、112627 初始点、RGB、首步预测/损失/梯度、1000 步采样顺序和学习率、增密触发时刻通过预先规定检查。Python/NumPy/Torch/CUDA 初始状态完全一致。',
        '- 五类参数首步更新后值在原冻结容差内；旋转参数严格比较失败，官方自身重复也失败。两次原生重复不能据此定义新的容差或证明任意长训练等价。',
        '- 独立CPU公式：112627点初态等向，约1.14e-10梯度被原生Adam eps=1e-15放大成约0.001更新，公式预测误差≤2.81e-10。原生重复/项目首步后物理协方差相对差约9.25e-5/9.26e-5。只说明更新幅度机制，非零梯度具体来源和长期影响仍未验证。',
        f"- 1000步最大 loss 差：原生重复 {gs['differences']['native_b']['max_loss_delta']:.8f}；项目对原生 {gs['differences']['project']['max_loss_delta']:.8f}。增密后点数不完全相同，原始差值保留。",
        '- room 输入适配修正了比对设置：使用官方有效缩放后内参，保留二进制点顺序，显式补齐官方测试列表打乱所消耗的随机状态。这属于独立官方复现桥接，不改变正式项目协议。',
        '- room 官方释放的全源 SfM 点云涉及全部源图的信息；该实验只验证官方复现适配，不能与严格禁止测试信息的项目表混用。', '',
        '## i3dgs：全部预定终态', '',
        '指标来自固定11张内容独立验证图；RAW曝光，不读取测试RGB，不拟合验证曝光。LPIPS为Alex、标准化到[-1,1]；下表仅诊断，未通过正式结果工具提升为新baseline。', '',
        '| 输入 | epoch | 实际GS更新 | PSNR | SSIM | LPIPS-Alex |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in i3['models']:
        m = row['metrics']
        lines.append(f"| {row['case']} | {row['epoch']} | {row['actual_Gaussian_updates']} | {m['psnr_db']:.4f} | {m['ssim']:.4f} | {m['lpips_alex']:.4f} |")
    lines += ['',
        '默认结束的30次更新来自原生EOF流程；额外优化改变了质量，但100epoch是否收敛仍未验证。所有终态分别用训练相机拟合坐标对齐，曝光侧车也逐模型核验；没有复用变化前的位姿或曝光。6/5关键帧不能当作算法只看过6/5张图片，实际输入为209/10张。', '',
        '10到100epoch均值PSNR和LPIPS改善，SSIM下降，部分帧PSNR也下降。该现象需披露，不能直接判为实现错误、过拟合或方法失败，也不能挑最好终态后替换正式协议。', '',
        '## 旧结果和最小下一步', '',
        '- 保留：原内容独立v1结果及检查点；官方结果按版本、信息范围、指标分别报告。i3dgs旧结果明确标为默认即时终态。',
        '- 本轮没有已证实的新评估错误要求重评，也没有已证实的新训练错误要求重训。',
        '- 没有新增已确证的 METHOD_FAILURE。低分和验证指标取舍不自动证明方法失败。',
        '- GS：旋转更新幅度的独立解释已完成；完整30k适配验证按 full_execution_plan.json 待单项超过30分钟批准。旧原生30k只能作同版本上下文参考，不能代替新运行的初态和全程证据。',
        '- i3dgs：若采用充分优化质量对比，必须先冻结新的训练预算、终态、曝光/恢复规则，再批准选择性运行；默认即时结果仍可用于其原问题。',
        '- GeoQuery完整闭环等价及COLMAP异常唯一成因保留上一轮限制；本轮不据测试分数调整策略。', '',
        '四维状态、有效范围、阻塞问题和具体证据见 acceptance_table.json。重放命令保存在 submission_*/command.json；已有输出会拒绝覆盖，需新版本化目录。模型和权重仍在HPC，镜像只同步小型证据。', '']
    (dest / 'REPORT.zh-CN.md').write_text('\n'.join(lines), encoding='utf8')
    paths = [p for p in OUT.rglob('*') if p.is_file() and not p.is_symlink()
        and p.suffix in {'.json','.jsonl','.md','.log','.txt'} and p.stat().st_size <= 5 << 20
        and not ({'dataset','point_cloud','checkpoints','before_documents'} & set(p.relative_to(OUT).parts))]
    save(dest / 'collection_manifest.json', {'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths],
        'models_and_weights_remain_HPC':True})
    archive = ROOT / 'archives/transfer_20261009/followthrough_short_v1.tar.gz'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'x:gz') as tar:
        for p in paths + [dest / 'collection_manifest.json']: tar.add(p, arcname=p.relative_to(ROOT).as_posix(), recursive=False)
    print(json.dumps({'status':'SCOPED_REPORT_CREATED','files':len(paths),'archive':str(archive),'sha256':sha(archive),'bytes':archive.stat().st_size}))


if __name__ == '__main__': main()
