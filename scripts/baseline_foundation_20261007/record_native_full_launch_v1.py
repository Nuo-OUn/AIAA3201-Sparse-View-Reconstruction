"""Archive previous documentation and publish measured short-run/launch evidence."""
from datetime import datetime,timezone
import json
from pathlib import Path

from geoquery_native_output_audit import read,save,sha

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
CLOSURE=BASE/'closure_20261008'
GEO=CLOSURE/'geoquery_native'
OUT=CLOSURE/'native_full_launch_v1'


def main():
    OUT.mkdir(exist_ok=False)
    audit=read(GEO/'native_short_acceptance_v1/receipt.json')
    readiness=read(GEO/'native_full_v1/cpu_readiness.json')
    full=read(GEO/'native_full_v1/gpu_forecast.json')
    download=read(CLOSURE/'co3d_cap5_hpc_resume_v1/forecast.json')
    assert audit['native_job_id']=='12945480' and readiness['status']=='READY_WITHOUT_GPU_SUBMISSION'
    assert full['job_id']=='12946476' and download['job_id']=='12946485'
    full_plan=read(GEO/'native_full_v1/execution_plan.json')
    paths=[GEO/'native_short_acceptance_v1/receipt.json',GEO/'native_probe_path_fixed_v2/native_result.json',
        GEO/'native_full_v1/execution_plan.json',GEO/'native_full_v1/cpu_readiness.json',
        GEO/'native_full_v1/approval.json',GEO/'native_full_v1/gpu_forecast.json',
        GEO/'native_full_v1/regression_hpc.json',CLOSURE/'co3d_cap_amendment_approval.json',
        CLOSURE/'co3d_cap5_hpc_resume_v1/forecast.json']
    receipt={'recorded_utc':datetime.now(timezone.utc).isoformat(),'status':'SHORT_NATIVE_ACCEPTED_FULL_AND_CO3D_SUBMITTED',
        'short_native':{'job_id':'12945480','allocated_GPU_seconds':180,'CPU_output_audit_job':'12945911',
            'test_pairs_verified':39,'generation_reference_images_train_only':39,
            'train_reference_members':9,'loop_iterations':3100,'checkpoint_finite_gaussians':265496,
            'native_float_metrics':audit['native_float_metrics'],
            'saved_PNG_PSNR':audit['independent_png_psnr_mean'],
            'native_float_PSNR_quantization_interval':audit['quantization_derived_native_float_psnr_interval'],
            'metric_scope':'9trainingviews,3100iterations,nativeTorchmetricsLPIPS-Alex normalizeTrue; not full3DGSroom272train/30kcomparison'},
        'native_full_CPU_preparation':{'job_id':'12945960','status':readiness['status'],'weight_files_verified':len(readiness['weights'])},
        'jobs':[full,download],'pending_approval':False,
        'budget':full_plan['budget_snapshot'],
        'protocol_notes':{'checkpoint_before_current_update':True,'inline_evaluation_after_current_update':True,
            'full_refinement_rounds':30,'full_generation_calls':1170,'rounds_with_subsequent_training':29,
            'debug_continuation_not_equivalent':'Official saved splats do not include optimizer/RNG/strategy/loader state.',
            'does_not_change_project_protocol':True},
        'evidence_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        'release_status':'NOT_FROZEN'}
    save(OUT/'receipt.json',receipt)
    docs=[CLOSURE/'REPORT.zh-CN.md',CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json',
          BASE/'REPORT.zh-CN.md',BASE/'PLAN.zh-CN.md',ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md']
    for p in docs:
        q=OUT/'before_docs'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True)
        with q.open('xb') as f:f.write(p.read_bytes())
    table=read(CLOSURE/'acceptance_table.json')
    table.update(recorded_utc=receipt['recorded_utc'],pending_approvals=[],native_probe_latest=receipt)
    table['active_executions']=[{'job_id':'12946476','stage':'GeoQuery_native_room9_60k','status':'SUBMITTED'},
        {'job_id':'12946485','stage':'Co3D_cap5_HPC_CPU_download','status':'SUBMITTED'}]
    table['budget']={**read(GEO/'native_full_v1/budget_gate.json'),'full_job_submitted':True,
        'max_combined_with_future_VGGT_seconds':10649,'reserved_paid_total_cny':2.45}
    table['completed_this_closure'] += ['GeoQuery unmodified native3100loop+39refinements complete; independent39PNGpair/reference/loss/state CPUaudit passed.',
        'Native60k CPUreadiness passed,16weightfiles verified; user approved65min0.63CNYsingleA40and5GBcumulativeCo3Dcap.']
    table['resolved_approval_actions'] += [
        {'scope':'Co3D cumulative source cap4to5GB','status':'APPROVED_HPC_CPU_JOB_SUBMITTED','job_id':'12946485','receipt':'closure_20261008/co3d_cap_amendment_approval.json'},
        {'scope':'GeoQuery native65minute0.63CNYrun','status':'APPROVED_GPU_JOB_SUBMITTED','job_id':'12946476','receipt':'closure_20261008/geoquery_native/native_full_v1/approval.json'}]
    row=next(r for r in table['components'] if r['component']=='GeoQuery项目接口')
    row['valid_scope']+='；新增原生room9的3100循环、39生成图与100后续循环及CPU图像/参考来源/loss/存档检查通过'
    row['blockers']='完整原生60k任务12946476已提交，尚未验收；作者父GScheckpoint、论文MVSFormer++深度及作者room数值参照仍缺失'
    row['minimum_next_step']='验收完整原生60k的30轮/1170生成与三个评估点，保持DA3替代与项目GS深度改编标签，不与官方数字复现混同'
    row['official_native_execution']='PASS_SHORT_ROOM9_ONLY'
    row['evidence'] += ['closure_20261008/geoquery_native/native_short_acceptance_v1/receipt.json','closure_20261008/native_full_launch_v1/receipt.json']
    vggt=next(r for r in table['components'] if r['component']=='VGGT初始化')
    vggt['blockers']='37/41类已完成；累计5GB上限已获批准，HPC CPU12946485续传；完整41类GPU评估尚未完成'
    vggt['minimum_next_step']='续传剩4类后，独立CPU精确抽帧核验通过再自动提交一次≤30分钟原生41类quick；失败保留账本、不自动重跑'
    vggt['evidence']+=['closure_20261008/co3d_cap_amendment_approval.json','closure_20261008/co3d_cap5_hpc_resume_v1/forecast.json']
    table['official_benchmark_remaining']=[
        'VGGT41class native quick awaits complete inputs and independentCPUreplay; approved download active.',
        'GeoQuery60k native room9 withDA3 awaits completion and independent output acceptance; GPUjob12946476 submitted.',
        'Exact paper-number equivalence remains UNVERIFIED where author inputs/environment/targets differ or are unavailable.']
    table['evidence'].append({'path':'closure_20261008/native_full_launch_v1/receipt.json','exists':True,'sha256':sha(OUT/'receipt.json')})
    for p in (CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json'):
        p.write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    report=(CLOSURE/'REPORT.zh-CN.md').read_text(encoding='utf8')
    first=report.index('\n## ')
    report='''# Baseline 收口实测报告（2026-10-08）

**尚未整体封版。** 36组正式项目结果、3DGS完整room30k及GeoQuery原生短循环已完成相关验收。用户已批准最后两项运行范围：GeoQuery原生60k任务12946476、VGGT余4类CPU续传12946485均已提交；不是尚待批准，也不能将提交当成完成。

本次GPU实耗4949秒（82.48分钟）；已提交完整GeoQuery预留3900秒，后续VGGT保留1800秒，合计最多10649/10800秒。付费已结算1.82元，新任务最多0.63元，合计预留不超过2.45/10元。排队与运行状态以HPC任务及新增凭据为准。
''' + report[first:]
    report=report.replace('实际TRAIN9参考深度已通过，路径修复后的短训练由任务12945480执行，原生60k尚未运行','实际TRAIN9参考深度及3100步/39生成图原生短训练已通过，完整60k任务12946476已提交')
    report=report.replace('已准备保留账本、缓存和抽帧的5GB续传方案，等待扩额确认。全41类GPU验证尚未提交','5GB累计上限已获批准，HPC CPU任务12946485继续补余4类。数据完整且独立CPU核验通过后才自动提交41类GPU验证')
    lines=report.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('| GeoQuery项目接口 |') or line.startswith('| VGGT初始化 |'):
            x=row if line.startswith('| GeoQuery') else vggt
            lines[i]='| '+' | '.join([x['component'],x['implementation'],x['official_reproduction'],x['project_adaptation'],x['comparison_fairness'],x['valid_scope']+'；'+x['blockers']+'。下一步：'+x['minimum_next_step']+'。[最新凭据](native_full_launch_v1/receipt.json)'])+' |'
        if line.startswith('- VGGT：下载4→5GB待确认。'):
            lines[i]='- VGGT：累计5GB下载上限已批准。CPU12946485在HPC续传，拿资源后预计5–25分钟；随后CPU核验5–20分钟、GPU验证10–28分钟。所有队列等待未知，不依赖本机持续开机。'
        if line.startswith('- GeoQuery：311张原图及独立环境已完成CPU验收；'):
            lines[i]='- GeoQuery：短训练12945480于17:19:35完成，GPU实耗180秒；CPU12945911的39张配对/训练参考来源/已记录loss/有限存档检查通过。完整运行前CPU12945960完成16项权重文件核验；12946476于18:05:04提交，拿卡后预计45–65分钟，硬上限65分钟，不自动重跑，最多0.63元。'
        if line.startswith('计算账本：实耗4769秒'):
            lines[i]='计算账本：实耗4949秒 + 已提交GeoQuery预留3900秒 + 后续VGGT预留1800秒 = 10649/10800 GPU秒。'
        if line.startswith('仍待用户回复的下载范围为Co3D'):
            lines[i]='Co3D累计5GB与GeoQuery65分钟/0.63元均已批准并提交；当前没有待答审批。原room提价方案未执行。整体仍须等待新增完整验证的实际结果，不能宣称所有论文数字复现通过。'
        if line.startswith('原生短实验进展：首试12945330'):
            lines[i]='原生短实验已验收：首次PATH启动失败59GPU秒完整保留；修复后的12945480完成3100循环及39生成图，CPU12945911验收通过。PNG PSNR16.679433与原生浮点16.694136分开记录；独立量化区间[16.616385,16.778753]包含浮点均值。这只是9视图/3100步诊断，不与272视图/30k的3DGS room指标直接比高低。'
    lines += ['','## 当前新增证据与执行边界','',
        '[短循环独立验收](geoquery_native/native_short_acceptance_v1/receipt.json)、[完整运行计划](geoquery_native/native_full_v1/execution_plan.json)、[本次提交与批准](native_full_launch_v1/receipt.json)。',
        'GeoQuery原生checkpoint保存于当步optimizer更新之前，inline评估位于更新之后；原生--ckpt未恢复优化器、调度、RNG和生成loader，因此完整实验从原生SfM初始化重新开始，不能把短checkpoint当作严格断点续训。60k原生调度生成30轮/1170张，最后一轮在最后评估之后且不再训练；只有前29轮影响后续优化。保留该行为，不修改作者入口。',
        '原生流程使用完整SfM相机/点云、测试相机引导的生成轨迹，以及仅TRAIN9 RGB推断的DA3参考深度；它与项目严格隔离协议分表。作者父GS模型、论文MVSFormer++和room数字参照缺口继续标UNVERIFIED，完整流程成功也不会自动消除这些差异。','']
    (CLOSURE/'REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf8')
    (BASE/'PLAN.zh-CN.md').write_text('''# Baseline 收口执行顺序

1. GeoQuery完整原生60k任务12946476已提交；预计拿卡后45–65分钟，65分钟硬上限，最多0.63元。完成后核验30轮/1170生成、三个checkpoint和39帧评估。未通过时保留失败，不自动重试。
2. VGGT累计下载5GB已批准；HPC CPU12946485补剩4类，完整399序列/3990图片经独立CPU抽帧检查后自动提交≤30分钟原生GPU验证。
3. 其余已完成检查不重复训练。3DGS完整room、Ω完整Sintel、i3dgs room的版本和适用范围照实保留；缺作者数字不标FAIL，也不默认PASS。
4. 新增完整实验验收后，再冻结适用范围与创新入口。当前NOT_FROZEN；新表使用已批准测试9/39/25与验证11/38/25协议。

预算：4949已耗+3900GeoQuery预留+1800VGGT预留=10649/10800GPU秒；付费总预留不超过2.45/10元。批准凭据已保存，无待答审批。

详见 [最新报告](closure_20261008/REPORT.zh-CN.md) 和 [运行方案](closure_20261008/geoquery_native/native_full_v1/execution_plan.json)。
''',encoding='utf8')
    p=ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md';s=p.read_text(encoding='utf8')
    s=s.replace('VGGT完整Co3D及GeoQuery原生训练仍有待完成项','VGGT完整Co3D及GeoQuery原生60k仍待实际完成与验收（所需扩额均已批准，HPC任务已提交）')
    p.write_text(s,encoding='utf8')
    p=BASE/'REPORT.zh-CN.md';s=p.read_text(encoding='utf8')
    s+='\n最新更新：GeoQuery3100循环/39生成图及独立CPU输出核验已通过；原生60k12946476与Co3D累计5GB续传12946485均已获批提交。仍须等完整结果验收，详见收口报告。\n'
    p.write_text(s,encoding='utf8')
    save(OUT/'updated_documents.json',{'files':{p.relative_to(ROOT).as_posix():sha(p) for p in docs},'release_status':'NOT_FROZEN'})
    print('Recorded measured results, approvals and two submitted jobs; previous documents preserved.')


if __name__=='__main__':main()
