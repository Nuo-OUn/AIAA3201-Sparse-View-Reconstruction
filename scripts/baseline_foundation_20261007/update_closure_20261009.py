"""Publish a scoped result update while retaining the previous report version."""
from datetime import datetime,timezone
import json
from pathlib import Path
from geoquery_native_output_audit import read,save,sha

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'runs/baseline_foundation_20261007'
O=B/'closure_20261009'


def main():
    accepted=read(O/'vggt_full_acceptance.json')
    forecast=read(O/'geoquery_queue_recovery_v1/forecast.json')
    preflight=read(O/'geoquery_queue_recovery_v1/preflight.json')
    assert accepted['status']=='FULL41_NATIVE_EXECUTION_INPUT_BINDING_AND_INDEPENDENT_AUC_PASS'
    assert forecast['job_id']=='12954709' and preflight['previous_allocation']['State']=='DEADLINE'
    old_documents=[B/'REPORT.zh-CN.md',B/'PLAN.zh-CN.md',B/'acceptance_table.json',ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md']
    for p in old_documents:
        backup=O/'before_documents'/p.relative_to(ROOT);backup.parent.mkdir(parents=True,exist_ok=True)
        with backup.open('xb') as f:f.write(p.read_bytes())
    table=read(B/'closure_20261008/acceptance_table.json')
    table['recorded_utc']=datetime.now(timezone.utc).isoformat()
    table['release_status']='NOT_FROZEN_GEOQUERY_FULL_PENDING'
    table['pending_approvals']=[]
    table['active_executions']=[{'job_id':'12954709','stage':'GeoQuery_native_room9_60k_queue_recovery','status':'SUBMITTED','queue_wait':'UNKNOWN'}]
    table['budget']={**forecast['budget'],'native_current_job':'12954709','paid_settled_cny':1.82,'paid_total_reserved_cny':2.45}
    v=next(x for x in table['components'] if x['component']=='VGGT初始化')
    v['valid_scope']+='；完整官方FFQuick无BA：41类/399序列/3990帧/17955对，冻结seed0和10视图；原生返回数组与独立CDF统计核对通过'
    v['blockers']='完整官方基准执行与输入/统计一致性已通过；原生均值相对官方FFQuick差-0.238至+0.721个百分点。未预设论文数值等价阈值，不追加事后PASS阈值；仅限定当前版本和协议'
    v['minimum_next_step']='本项无需重复GPU运行；保留官方完整参照、版本与差异，作为已锁定项目初始化流程的基础证据'
    v['official_protocol_execution']='PASS_FULL41_FF_QUICK_NO_BA'
    v['official_numeric_equivalence']='UNVERIFIED_NO_PREDECLARED_SCORE_THRESHOLD'
    v['official_metrics']=accepted['metrics']
    v['evidence']+=['closure_20261009/vggt_full_acceptance.json','official_vggt_co3d_full_native/v2/gpu/summary.json']
    g=next(x for x in table['components'] if x['component']=='GeoQuery项目接口')
    g['blockers']='原完整60k请求12946476在2026-10-09 00:07:08排队到期，未启动、GPU0秒、费用0；保留该记录后提交12954709，同配置/65分钟/0.63元上限，排队等待窗口改24小时。完整结果尚不存在'
    g['minimum_next_step']='待12954709完成后核验30轮1170生成、三个checkpoint与39帧评估；继续披露DA3替代、作者父模型缺失与官方/项目协议差异'
    g['evidence']+=['closure_20261009/geoquery_queue_recovery_v1/preflight.json','closure_20261009/geoquery_queue_recovery_v1/forecast.json']
    table['completed_this_closure']+=['VGGTfull41native benchmark completed and all399sequences17955pairs independently reaggregated; maxAUCdifference3.33e-16.',
        'Co3Ddownload completed at4204158993/5000000000reserved source bytes; no selection or protocol change.']
    table['official_benchmark_remaining']=['GeoQuery native60k complete execution and post-run output acceptance.','Exact author numerical/environment equivalence remains separately scoped; no score-based reruns scheduled.']
    for x in table['resolved_approval_actions']:
        if x['scope']=='Co3D cumulative source cap4to5GB':x['status']='APPROVED_DOWNLOAD_AND_FULL41_NATIVE_VALIDATION_COMPLETED'
    table['result_disposition']['retain']+=['Full41VGGTFFQuick native outputs and independent aggregate acceptance']
    table['evidence'] += [{'path':'closure_20261009/vggt_full_acceptance.json','exists':True,'sha256':sha(O/'vggt_full_acceptance.json')},
        {'path':'closure_20261009/geoquery_queue_recovery_v1/preflight.json','exists':True,'sha256':sha(O/'geoquery_queue_recovery_v1/preflight.json')}]
    save(O/'acceptance_table.json',table)
    (B/'acceptance_table.json').write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    rows=['| 指标（越高越好） | 本次 | 官方 FF Quick | 差值（百分点） |','|---|---:|---:|---:|']
    for r in accepted['metrics']:
        rows.append(f"| {r['metric']} | {r['ours_percent']:.4f} | {r['official_FF_Quick_percent']:.2f} | {r['signed_delta_percentage_points']:+.4f} |")
    report='''# Baseline 实测结果更新（2026-10-09）

**VGGT完整原生基准与独立统计检查已通过；GeoQuery完整60k尚未运行，整体尚未封版。** 原有数据、模型、36组项目结果和历史报告均保留。

## VGGT：完整结果

任务12947045于10月8日18:58:53至19:08:06运行，GPU分配553秒。原生FFQuick无BA配置覆盖41类、399序列、3990帧与17955对相机，没有缺项或静默跳过。下载累计源请求4204158993/5000000000字节，含失败请求。

'''+'\n'.join(rows)+'''

AUC@k反映相对相机姿态误差在k度阈值内的累计表现，按官方离散CDF口径计算，再对41类取等权平均；它不是图像PSNR、SSIM或LPIPS。旋转误差与忽略平移符号的方向误差取较大值，因此这些数值不能与项目渲染分数混表。

本次独立程序逐序列核对文件名、顺序、10个相机和45个相机对，再用排序/二分累计计算AUC，没有调用原生或项目的AUC函数。与原生逐类统计最大差3.33e-16，完整均值一致。官方对照来自冻结版本evaluation/README.md的FFQuick行。

判定：原生协议执行、数据绑定和统计一致性PASS；结果接近官方参照。没有在看见分数后自定论文等价阈值，严格数值等价仍单列UNVERIFIED；这不等于实现FAIL，也不要求为追分重复运行。本项已补齐当前项目VGGT初始化的完整原生参照证据，仅适用于锁定版本和设置。

证据：[独立验收](vggt_full_acceptance.json)、[原生输出](../official_vggt_co3d_full_native/v2/gpu/summary.json)、[冻结判据](../official_vggt_co3d_full_native/v2/criteria.json)、[原生执行命令](../official_vggt_co3d_full_native/v2/gpu/invocation.json)。

## GeoQuery：排队到期，完整结果尚不存在

原任务12946476于10月9日00:07:08以DEADLINE结束；调度器证实从未分配资源、没有开始时间、实际GPU0秒、费用0，也不存在完整实验输出目录。这是调度未执行，不是模型训练失败或METHOD_FAILURE。已有3100循环/39生成图短验证及CPU检查继续保留有效范围。

按用户原有批准恢复同一未执行实验，新任务12954709于10月9日10:43:25提交。原生代码、16项权重包文件、TRAIN9图像、参考深度与65分钟/0.63元上限保持原方案；只将排队等待窗口从6小时改为24小时。旧任务账本和提交记录未删除，没有重新占用已消耗预算。

拿到资源后预计计算44–63分钟、评估导出1–2分钟；若提交后立即启动，对应北京时间11:28–11:48。队列等待未知，24小时是等待上限，不是开始时间保证。没有自动重试或不完整checkpoint续训。

恢复前的边界回归在本地和HPC各通过4项：凡已开始、已分配资源、已有输出、未结算或超预算，均拒绝恢复。证据：[调度与预算核验](geoquery_queue_recovery_v1/preflight.json)、[提交预测](geoquery_queue_recovery_v1/forecast.json)、[回归](recovery_guard_tests_hpc.json)。

## 当前使用范围与预算

- 验证累计GPU实耗5502秒（91.70分钟），新GeoQuery预留3900秒；合计9402/10800秒（156.70/180分钟）。VGGT已完成，因此不再重复保留其原30分钟额度。
- 付费已结算1.82元；本次任务最多0.63元，当前总预留不超过2.45/10元。
- 原有36组项目结果与已批准的测试9/39/25、验证11/38/25不变。旧Re10k35帧和旧混杂C1/C2仍只作历史记录。
- 其余组件的限定范围沿用[10月8日验收](../closure_20261008/REPORT.zh-CN.md)；完整四维状态见[机器表](acceptance_table.json)。GeoQuery完整结果取得并验收之前，不宣称全部baseline封版。
'''
    with (O/'REPORT.zh-CN.md').open('x',encoding='utf8') as f:f.write(report)
    (B/'REPORT.zh-CN.md').write_text('# Baseline 最新结果\n\n最新验收见 [2026-10-09报告](closure_20261009/REPORT.zh-CN.md)。VGGT完整41类原生验证已完成；GeoQuery完整60k尚未启动，新任务12954709已提交。整体尚未封版。\n',encoding='utf8')
    (B/'PLAN.zh-CN.md').write_text('# Baseline 剩余执行项\n\n1. 等待已批准的GeoQuery原生60k任务12954709执行，拿卡后预计45–65分钟，硬上限65分钟、最多0.63元。\n2. 完成后检查30轮/1170生成、三个checkpoint与39帧评估，明确官方与项目适配差异。\n3. 已完成的VGGT完整41类及其余有限范围检查不再重复跑；最终冻结代码、协议、配置与使用边界。\n\n最新[报告](closure_20261009/REPORT.zh-CN.md)和[机器表](closure_20261009/acceptance_table.json)。当前GPU实耗+预留9402/10800秒；没有待答审批或全量重跑。\n',encoding='utf8')
    p=ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md';text=p.read_text(encoding='utf8')
    first=text.index('\n## ')
    intro='''# Baseline 使用入口与验收范围

**当前尚未整体封版。** 36组项目结果、官方3DGS完整room30k、VGGT完整41类FFQuick、Ω完整Sintel以及GeoQuery短循环已取得相应范围的验证证据。GeoQuery完整60k仍待运行与验收，新任务12954709已提交。最新四维状态见 [2026-10-09报告](../runs/baseline_foundation_20261007/closure_20261009/REPORT.zh-CN.md)。
'''
    p.write_text(intro+text[first:],encoding='utf8')
    outputs=old_documents+[O/'REPORT.zh-CN.md',O/'acceptance_table.json']
    save(O/'publication_receipt.json',{'status':'VGGT_ACCEPTED_GEOQUERY_QUEUE_RECOVERED_NOT_FROZEN',
        'recorded_utc':table['recorded_utc'],'files_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in outputs}})
    print('Published scoped VGGT results and GeoQuery scheduling recovery; previous documents archived.')


if __name__=='__main__':main()
