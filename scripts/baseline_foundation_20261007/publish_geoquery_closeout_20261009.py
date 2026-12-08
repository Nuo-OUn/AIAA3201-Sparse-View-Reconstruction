"""Publish final scoped evidence, archiving the prior status documents first."""
from datetime import datetime, timezone
import json
from pathlib import Path

from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
C = BASE / 'closure_20261009'
OUT = C / 'geoquery_complete_v1'


def main():
    accepted = read(C / 'geoquery_full_acceptance_v1/receipt.json')
    accounting = read(OUT / 'accounting.json')
    assert accepted['status'] == 'NATIVE_60K_OUTPUT_PAIRING_REFERENCE_LOSS_CHECKPOINT_PASS'
    assert accounting['native_job']['elapsed_seconds'] == 3437
    assert accounting['validation_GPU_seconds'] == 8939
    documents = [BASE / 'REPORT.zh-CN.md', BASE / 'PLAN.zh-CN.md', BASE / 'acceptance_table.json',
                 ROOT / 'docs/BASELINE_FOUNDATION.zh-CN.md', C / 'REPORT.zh-CN.md', C / 'acceptance_table.json']
    for path in documents:
        backup = OUT / 'before_documents' / path.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open('xb') as stream:
            stream.write(path.read_bytes())
    table = read(C / 'acceptance_table.json')
    table['recorded_utc'] = datetime.now(timezone.utc).isoformat()
    table['release_status'] = 'APPROVED_VALIDATION_RUNS_COMPLETE_WITH_SCOPED_UNVERIFIED_CLAIMS'
    table['active_executions'] = []
    table['pending_approvals'] = []
    table['budget'] = {'actual_GPU_seconds': accounting['validation_GPU_seconds'],
                       'GPU_limit_seconds': 10800, 'active_reserved_GPU_seconds': 0,
                       'paid_committed_cny': accounting['paid_committed_cny'], 'paid_limit_cny': '10',
                       'latest_native_job_cost_cny': accounting['native_job']['cost_actual_cny'],
                       'latest_CPU_audit_cost_cny': accounting['cpu_audit_job']['cost_actual_cny']}
    geo = next(c for c in table['components'] if c['component'] == 'GeoQuery项目接口')
    geo['valid_scope'] += '；原生room9/DA3/from-scratch完整60000循环、30轮1170生成、3评估点117图配对和全部训练参考来源、每项600条loss日志及3个有限checkpoint独立CPU验收通过'
    geo['blockers'] = '本轮执行缺口已补齐；作者父GScheckpoint、论文MVSFormer++深度、作者room数值参照和精确环境仍未取得。原生协议含全源SfM/测试相机信息，项目GS深度替换也不等价于原生DA3；仅能按声明协议分别使用'
    geo['minimum_next_step'] = '无需重跑本次原生60k；以锁定项目适配和修复后C0/C1/C2开展创新。若主张论文数值等价或原生/项目因果等价，须先取得对应参照并另定受控实验'
    geo['official_protocol_execution'] = 'PASS_RELEASED_NATIVE_ROOM9_60K_WITH_DISCLOSED_DA3_AND_FROM_SCRATCH'
    geo['official_numeric_equivalence'] = 'UNVERIFIED_NO_AUTHOR_ROOM_TARGET_OR_EXACT_PARENT_AND_DEPTH'
    geo['native_full_metrics'] = accepted['evaluation']
    geo['evidence'] += ['closure_20261009/geoquery_full_acceptance_v1/receipt.json',
                        'closure_20261009/geoquery_complete_v1/accounting.json',
                        'closure_20261008/geoquery_native/native_full_v1/execution/result.json']
    table['native_full_latest'] = {'job_id': '12954709', 'audit_job_id': '12959083',
                                 'receipt': 'closure_20261009/geoquery_full_acceptance_v1/receipt.json',
                                 'status': accepted['status']}
    table['completed_this_closure'] += ['GeoQuery native60000iterations30rounds1170generated images and three evaluation/checkpoint stages complete; independent CPU output acceptance PASS.']
    table['official_benchmark_remaining'] = []
    table['unresolved_reference_or_protocol_limits'] = [
        'Exact author numerical/environment equivalence remains UNVERIFIED where no predeclared tolerance or exact reference exists.',
        'GeoQuery DA3/from-scratch native run and project GS-depth adaptation remain different protocols.',
        'i3dgs Re10k30GSupdates is an immediate EOF endpoint, not a converged quality upper bound; common-frame ATE and true geometric completeness remain limited.',
        'COLMAP Re10k self-calibration discrepancy has no uniquely established root cause; low scores alone do not establish implementation failure.']
    table['result_disposition']['retain'] += ['Full60kGeoQuery room9/DA3/from-scratch native result and independent CPU acceptance; keep separate from project strict protocol.']
    table['result_disposition']['unverified'] = table['unresolved_reference_or_protocol_limits']
    table['evidence'] += [{'path': 'closure_20261009/geoquery_full_acceptance_v1/receipt.json', 'exists': True,
                           'sha256': sha(C / 'geoquery_full_acceptance_v1/receipt.json')}]
    save(OUT / 'acceptance_table.json', table)
    for path in (BASE / 'acceptance_table.json', C / 'acceptance_table.json'):
        path.write_text(json.dumps(table, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    metrics_rows = []
    for row in accepted['evaluation']:
        m = row['native_float_metrics']
        metrics_rows.append(f"| {row['step_index'] + 1:,} | {m['psnr']:.6f} | {m['ssim']:.6f} | {m['lpips']:.6f} | {m['num_GS']:,} |")
    report = '''# GeoQuery 完整结果与本轮验证收尾（2026-10-09晚）

**这批已批准的验证运行和验收已完成，没有新增GPU任务。** GeoQuery完整60k执行与独立CPU产物验收通过；VGGT完整41类验证已在上午归档。通过范围限于锁定版本、数据和配置，不能据此将所有方法的论文数值等价或所有比较公平性一律改为PASS。

## GeoQuery实测结果

GPU任务12954709于北京时间20:17:46至21:15:03运行，分配时长3437秒（57分17秒），本项目费用账本结算0.56元。CPU验收12959083于21:42:22至21:43:26完成，64秒、GPU0秒、费用0。GPU任务的原生日志计时2773.74秒不是整个资源分配时长；完整运行器实测3429.68秒，含其余加载/检查开销。

配置：原生commit8439c4ffdf87783c9dbc29329c72df77ab13e01d；room、9张训练RGB、39张评估图、779×519；DA3训练视图参考深度，原生SfM从头初始化。浮点图指标，没有曝光拟合；LPIPS为Alex、normalize=True，不能与LPIPS-VGG/raw01或保存PNG口径混列。

| 训练循环 | PSNR ↑ | SSIM ↑ | LPIPS-Alex ↓ | Gaussian数 |
|---|---:|---:|---:|---:|
''' + '\n'.join(metrics_rows) + '''

预定终点为60k，最终结果使用18.234131 / 0.661124 / 0.331552。20k到60k的PSNR下降0.218454dB，SSIM下降0.000711，LPIPS改善0.005511；保留这一变化，不按测试成绩选择20k，不因PSNR下降直接认定实现错误。最终样例在电视/墙面等区域仍有局部重影与模糊，不能把产物验收通过解释成重建质量优秀。

原图示例为固定39张测试列表的中间索引19；其余首/尾索引0和38也已保留本地副本。图片只作可视检查，不替代下面的数值验收。

| 参考RGB | 最终预测 |
|---|---|
| ![参考](../../closure_20261008/geoquery_native/native_full_v1/execution/native_training/renders/val/59999/GT/0019.png) | ![预测](../../closure_20261008/geoquery_native/native_full_v1/execution/native_training/renders/val/59999/Pred/0019.png) |

## 独立验收证据

- 三次评估各39张，117份GT与声明文件逐像素一致，顺序和图像尺寸准确；保存PNG独立PSNR均值分别18.066044、18.453784、18.255557，与原生float数字分开保存。
- 由uint8截断独立推导的最终float PSNR允许区间为[18.138611,18.326673]，包含原生18.234131；判据来自既有量化检查，不是事后设定论文分数容差。本次没有重新计算完整SSIM/LPIPS，它们的原生JSON与TensorBoard逐项一致，已有评估器检查范围另列。
- 原生60000循环完整，30轮×39=1170张生成图全部存在且可解码；1170张参考图均匹配TRAIN9。最后一轮在最后评估之后，不再参与优化，只有前29轮影响后续训练。
- 10k/20k/60k三个checkpoint哈希与运行结束时一致，所有参数有限；四项训练标量各600条，步号为0到59900、间隔100，无缺项、重复或非有限值。checkpoint是在当步更新前保存，inline指标在更新后计算，两者不混同。
- 官方源码版本和文件哈希保持一致，训练RGB和参考深度哈希不变；16项权重包文件的大小/mtime与先前CPU摘要核验一致，没有升级依赖或修改训练入口。
- 新增4项边界测试和既有7项回归在本地与HPC均通过。完整CPU验收实际60.89秒，Slurm分配64秒。

具体证据：[独立验收](../geoquery_full_acceptance_v1/receipt.json)、[117份逐帧指标/配对](../geoquery_full_acceptance_v1/evaluation_frames.json)、[1170份生成来源](../geoquery_full_acceptance_v1/generation_frames.json)、[训练日志采样](../geoquery_full_acceptance_v1/loss_samples.json)、[时间与费用](accounting.json)、[31份归档哈希](collection_manifest.json)。

复跑验证命令为`envs/part1/bin/python -B scripts/baseline_foundation_20261007/submit_geoquery_full_output_audit_20261009.py`；现有脚本和输出目录均有防重复保护，再次验收须另建验证命名空间，不能覆盖当前证据。实际CPU执行入口为`scripts/baseline_foundation_20261007/geoquery_full_output_audit_20261009.sh`。两项本地测试分别为`test_geoquery_full_output_audit_20261009.py`、`test_geoquery_native_completion.py`。

## 可以使用的范围与剩余限制

Part1三种初始化的整体流程比较及修复后C0/C1/C2可继续用于当前锁定项目协议下的创新。正式测试必须走`p4.baseline_results`，调参验证走`p4.validation_results`；固定测试9/39/25、验证11/38/25不变。当前36组项目表、原checkpoint和全部历史结果保留。

i3dgs仍须标为即时重建终态；Re10k full/sparse各只有30次Gaussian更新，不能当充分收敛质量的公平对照。DL3DV/Re10k共同帧不足，配对ATE保持N/A；无真实几何时不能声称几何完整性已验证。

GeoQuery这次补齐的是公开原生入口的完整运行，使用已披露的DA3替代和SfM从头初始化。作者父GS模型、论文MVSFormer++深度、作者room独立数字和精确环境仍缺失，所以论文数值复现维度保持UNVERIFIED。原生流程使用全源SfM和测试相机，项目流程使用当前GS深度及两轮调度，二者必须分表；本次没有把它们宣称为等价。

各组件完整四维结论、有效范围、阻塞和下一步见[机器表](acceptance_table.json)。缺少论文数字不等于FAIL；本次没有新增已确认的实现错误或METHOD_FAILURE，也不追加追分重跑。

## 旧结果处置与预算

原有36组当前项目结果和所有模型继续保留；Re10k仅使用已批准9张独立测试的汇总，旧35帧测试/验证仍属历史；旧混杂C1/C2仅作历史观察，正式配对表使用已批准修复后的C1/C2和已校验的旧R0/C0。本轮没有新增必须重新评估或重训的结果。未验证项按上文继续披露，不能以低分自行补写方法失败结论。

验证GPU累计实耗8939/10800秒，即148.98/180分钟，剩余31.02分钟，无新GPU预留。项目付费账本累计2.38/10元，其中本次0.56元。已批准的Co3D完整验证及GeoQuery完整验证都已完成；当前没有待答批准或排队中的本轮任务。
'''
    save(OUT / 'foundation_source_snapshot.json', {
        'recorded_utc': table['recorded_utc'], 'scope': 'Project Python source and explicit JSON/YAML configuration snapshot; no source edits or vendor upgrades.',
        'files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p)} for p in sorted(
            list((ROOT / 'p4').rglob('*.py')) + [p for p in (ROOT / 'configs').rglob('*') if p.suffix in ('.json', '.yaml', '.yml')])],
        'official_versions': {'GeoQuery': accepted['official_commit'], 'VGGT_evaluation': '4b8be14b574b58c91ecd699122daf3d8004901d4'},
        'project_results_index_sha256': sha(ROOT / 'runs/baseline_v1_evaluation_20261008/index.json'),
        'limitations': table['unresolved_reference_or_protocol_limits']})
    with (OUT / 'REPORT.zh-CN.md').open('x', encoding='utf8') as stream:
        stream.write(report)
    (BASE / 'REPORT.zh-CN.md').write_text('# Baseline 最新验收\n\n这批已批准的验证运行和独立验收均已完成。最新结果、四维使用范围与剩余未验证项见[2026-10-09晚报告](closure_20261009/geoquery_complete_v1/REPORT.zh-CN.md)。不能将全部方法的论文数值等价一律标为PASS。\n', encoding='utf8')
    (BASE / 'PLAN.zh-CN.md').write_text('# Baseline 本轮执行已完成\n\nVGGT完整41类、GeoQuery原生60k及独立CPU验收均完成；当前没有新增GPU任务、待答审批或全量重跑。\n\n下一步创新使用固定项目协议及修复后的C0/C1/C2。i3dgs即时终态的公平性、GeoQuery论文条件差异及无数值参照的官方等价继续按[最新报告](closure_20261009/geoquery_complete_v1/REPORT.zh-CN.md)披露；它们不能因任务结束自动改为PASS。\n\n累计验证148.98/180 GPU分钟，付费账本2.38/10元。\n', encoding='utf8')
    old_report = (C / 'REPORT.zh-CN.md').read_text(encoding='utf8')
    (C / 'REPORT.zh-CN.md').write_text('> **晚间更新：GeoQuery完整60k与独立CPU验收已完成。最新结果见[完整验收报告](geoquery_complete_v1/REPORT.zh-CN.md)。下文保留上午排队时的历史记录。**\n\n' + old_report, encoding='utf8')
    foundation = ROOT / 'docs/BASELINE_FOUNDATION.zh-CN.md'
    text = foundation.read_text(encoding='utf8')
    first = text.index('\n## ')
    foundation.write_text('# Baseline 使用入口与验收范围\n\n**本轮已批准的验证运行和验收已完成。** 当前36组项目结果、官方3DGS room30k、VGGT完整41类、Ω完整Sintel及GeoQuery原生60k均有相应范围证据。论文数值等价和i3dgs部分公平性仍按证据标为UNVERIFIED；不能笼统宣称全部通过。最新[报告与四维范围](../runs/baseline_foundation_20261007/closure_20261009/geoquery_complete_v1/REPORT.zh-CN.md)。\n' + text[first:], encoding='utf8')
    outputs = documents + [OUT / 'REPORT.zh-CN.md', OUT / 'acceptance_table.json', OUT / 'foundation_source_snapshot.json']
    save(OUT / 'publication_receipt.json', {'status': table['release_status'],
        'files_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in outputs}})
    print('Published completed runs with scoped remaining scientific limitations; prior documents retained.')


if __name__ == '__main__':
    main()
