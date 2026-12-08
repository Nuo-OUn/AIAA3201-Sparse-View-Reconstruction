"""Evidence-bound update after approved assets and completed native room run.

Preserve earlier reports; never alter experiment outputs or claim a numeric
equivalence tolerance after seeing the result. This is a local CPU JSON audit.
"""
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
CLOSURE=BASE/'closure_20261008'
GEO=CLOSURE/'geoquery_native'
OUT=CLOSURE/'native_cpu_room_closeout_v1'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)


def main():
    OUT.mkdir(exist_ok=False)
    gs=BASE/'official_gs_room'
    plan=read(gs/'plan.json');inputs=read(gs/'input_manifest.json')
    full=read(gs/'full/completed.json');render=read(gs/'render/completed.json');metrics=read(gs/'metrics/completed.json')
    assert all(r['status']=='COMPLETED' for r in (full,render,metrics))
    assert full['iteration']==30000 and sha(gs/'full/observer.jsonl')==full['observer_sha256']
    events=[json.loads(s) for s in (gs/'full/observer.jsonl').read_text().splitlines()]
    assert events[0]['argv']==plan['official_argv']['full'] and events[-1]['kind']=='native_returned'
    assert [e['iteration'] for e in full['densification_events']]==list(range(600,15000,100))
    assert [r['source_image'] for r in render['render_mapping']]==inputs['test_names'] and len(inputs['test_names'])==39
    for stage in ('full','render','metrics'):
        start=read(gs/stage/'started.json')
        assert start['input_manifest_sha256']==sha(gs/'input_manifest.json')
        assert start['sources']==plan['sources']
    assert sha(gs/'full/model/results.json')==metrics['results_sha256']
    assert sha(gs/'full/model/per_view.json')==metrics['per_view_sha256']
    result=read(gs/'full/model/results.json')['ours_30000'];per=read(gs/'full/model/per_view.json')['ours_30000']
    means={}
    for metric,values in per.items():
        assert set(values)=={f'{i:05d}.png' for i in range(39)} and all(math.isfinite(x) for x in values.values())
        mean=math.fsum(values.values())/39
        bound=8*(2**-23)*max(1,abs(mean))
        assert abs(mean-result[metric])<=bound
        means[metric]={'python_float64_mean':mean,'native_float32_mean':result[metric],
                       'absolute_difference':abs(mean-result[metric]),'rounding_bound':bound}
    author=plan['authors_reference']['room_ours_30000']
    room={'status':'COMPLETE_PINNED_NATIVE_ROOM_PROTOCOL_NUMERIC_EQUIVALENCE_UNVERIFIED',
        'official_commit':plan['sources']['commit'],'resolution':[1557,1038],'train_count':272,'test_count':39,
        'iterations':30000,'train_wall_seconds':full['wall_seconds'],'render_wall_seconds':render['wall_seconds'],
        'metric_wall_seconds':metrics['wall_seconds'],'native_metrics':result,'metric_aggregation_checks':means,
        'author_2023_reference':author,'ours_minus_author_reference':{k:result[k]-author[k] for k in result},
        'author_reference_version':plan['authors_reference']['version'],
        'predeclared_numeric_margin':plan['authors_reference']['numerical_pass_margin'],
        'numeric_equivalence':'UNVERIFIED; full native execution passes the frozen structural criteria, not an invented after-the-fact score threshold.',
        'GPU_jobs':['12942499','12942574'],'result_and_original_checkpoints_retained':True,
        'evidence_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [gs/'plan.json',gs/'input_manifest.json',
            gs/'full/completed.json',gs/'full/started.json',gs/'full/observer.jsonl',gs/'render/completed.json',
            gs/'metrics/completed.json',gs/'full/model/results.json',gs/'full/model/per_view.json']}}
    save(OUT/'official_room_acceptance.json',room)
    assets=read(GEO/'transport_recovery_v1/hpc_import.json')
    install=read(GEO/'installation_finalize_v2/receipt.json')
    parser=read(GEO/'installation_finalize_v2/parser/room_native_parser.json')
    depth=read(GEO/'depth_contract_cpu_v2/receipt.json')
    assert assets['status']=='ASSETS_DOWNLOADED_NOT_INSTALLED_OR_TRAINED' and assets['source_requests_cumulative_reserved']<=300_000_000
    assert install['status']=='OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED'
    assert depth['status']=='CPU_NATIVE_DEPTH_INDEX_VISIBILITY_NORMALIZATION_PASS'
    assert all(install[k] for k in ('environment_unchanged','renderer_unchanged','official_source_unchanged'))
    geo={'status':'APPROVED_CPU_ASSETS_INSTALL_NATIVE_DATA_VALIDATED_GPU_PROBE_SUBMITTED',
        'source_requests_reserved_bytes':assets['source_requests_cumulative_reserved'],'approved_cap_bytes':300_000_000,
        'asset_files':len(assets['files']),'room_images':len(parser['images']),'new_overlay_distributions':len(install['overlay_packages']),
        'pose_max_error':max(r['maximum_pose_error'] for r in parser['checks']),
        'author_train_splits':[r['train_views'] for r in parser['checks']],
        'source_points':depth['cases'][0]['source_point_count'],'native_train9_points':depth['cases'][0]['retained_point_count'],
        'retained_duplicate_geometry_and_color':depth['cases'][0]['retained_identical_point_color_duplicates'],
        'intrinsic_differences':parser['intrinsics'],
        'baseline_codes_or_old_environments_changed':False,
        'validation_harness_fixes':['Separate launcher.command.json from child result.json; reproduced then4testsPASS on both hosts.',
            'Compare point/color multiplicities instead of requiring unique coordinates; native source has legitimate duplicates,4testsPASS on both hosts.'],
        'actual_reference_depth_and_training':'Submitted separate bounded probe12945330; not assumed complete from CPU fixture checks.',
        'official_reproduction':'UNVERIFIED_FULL_RUN_AND_PAPER_DEPTH',
        'evidence_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [GEO/'native_assets_download_approval.json',
            GEO/'transport_recovery_v1/local_receipt.json',GEO/'transport_recovery_v1/hpc_import.json',
            GEO/'installation_v1/receipt.json',GEO/'installation_finalize_v2/receipt.json',
            GEO/'installation_finalize_v2/parser/room_native_parser.json',GEO/'depth_contract_cpu_v2/receipt.json',
            GEO/'native_probe_v1/criteria.json',GEO/'native_probe_v1/depth_criteria.json',
            GEO/'native_probe_submission_v1/gpu_forecast.json']}}
    save(OUT/'geoquery_cpu_acceptance.json',geo)
    # Preserve exact current documentation before reconciling new evidence.
    documents=[CLOSURE/'REPORT.zh-CN.md',CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json']
    for p in documents:
        dest=OUT/'before_docs'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as f:f.write(p.read_bytes())
    table=read(CLOSURE/'acceptance_table.json')
    table['recorded_utc']=datetime.now(timezone.utc).isoformat()
    table['pending_approvals']=[r for r in table['pending_approvals'] if r['scope'].startswith('Co3D')]
    table['resolved_approval_actions']=[
        {'scope':'GeoQuery300MBCPUassetdownload','status':'APPROVED_EXECUTED_WITHIN_CAP','receipt':'closure_20261008/native_cpu_room_closeout_v1/geoquery_cpu_acceptance.json'},
        {'scope':'Optional room emergency queue price change','status':'OBSOLETE_ORIGINAL_JOB_COMPLETED_NO_ACTION_TAKEN'}]
    for row in table['components']:
        if row['component']=='COLMAP初始化 + GS公共组件':
            row['valid_scope']+='；锁定官方3DGS完整room30k、272训练/39测试、原生渲染指标已完成'
            row['blockers']='原生room单场景已完成；当前版本与作者2023参考不同，数值等价未预设阈值；Re10k原生自标定差异仍无唯一归因'
            row['minimum_next_step']='保留room完整原生参照并披露版本和数值差异；不以单场景完成替代项目所有配置验证'
            row['official_protocol_execution']='PASS_ROOM_ONLY'
            row['official_numeric_equivalence']='UNVERIFIED'
            row['evidence'].append('closure_20261008/native_cpu_room_closeout_v1/official_room_acceptance.json')
        if row['component']=='GeoQuery项目接口':
            row['blockers']='独立环境及311张原图已齐，3/6/9原生划分、相机、点云和深度接口通过；实际TRAIN9深度与原生短循环任务12945330已提交；完整60k、作者父checkpoint及论文MVSFormer++深度仍未验证'
            row['minimum_next_step']='读取有界原生短实验结果和吞吐，形成完整流程成本；不把CPU或短循环检查当作官方论文数字复现'
            row['evidence'].append('closure_20261008/native_cpu_room_closeout_v1/geoquery_cpu_acceptance.json')
        if row['component']=='测试RGB内容隔离修复':
            row['blockers']='旧35帧测试/验证保留为历史；新9测试和11验证已分别批准，均非新盲测'
    gate=read(GEO/'native_probe_submission_v1/budget_gate.json')
    table['budget']={**gate,'new_gpu_probe_reserved_seconds':600,'total_actual_and_reserved_with_future_vggt_seconds':gate['total_with_future_vggt_and_geoquery']}
    table['official_benchmark_remaining']=[s for s in table['official_benchmark_remaining'] if not s.startswith('3DGS native room30k')]
    table['completed_this_closure'] += ['GeoQuery approved300MBassets downloaded,383files retained onHPC;271405050bytesreserved.',
        'Independent72distributionoverlay, nativeCLI,311RGB/3-6-9splits, camera/point/depth-contractCPUchecks passed.',
        'Complete native3DGSroom30000iterations plus39testframes; current-version metrics and older-author differences retained.']
    table['native_cpu_room_evidence']={'room':room,'geoquery':geo}
    for p in ('closure_20261008/native_cpu_room_closeout_v1/official_room_acceptance.json','closure_20261008/native_cpu_room_closeout_v1/geoquery_cpu_acceptance.json'):
        table['evidence'].append({'path':p,'exists':True,'sha256':sha(BASE/p)})
    for p in (CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json'):
        p.write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    report=(CLOSURE/'REPORT.zh-CN.md').read_text(encoding='utf8')
    report=report.replace('原始room图片还需约80.6MB；原生示例依赖及预计算参考深度尚未准备完成，原生60k尚未运行。',
        '批准的300MB下载已执行，311张原图及72项独立依赖已就绪；原生CPU入口和数据检查通过，实际参考深度与短训练另由任务12945330执行，原生60k尚未运行。')
    lines=report.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('| COLMAP初始化 + GS公共组件 |') or line.startswith('| GeoQuery项目接口 |') or line.startswith('| 测试RGB内容隔离修复 |'):
            name=line.split('|')[1].strip();row=next(r for r in table['components'] if r['component']==name)
            evidence='、'.join(f'[{Path(p).name}](../{p})' for p in row['evidence'][-2:])
            lines[i]='| '+' | '.join([row['component'],row['implementation'],row['official_reproduction'],row['project_adaptation'],row['comparison_fairness'],row['valid_scope']+'；'+row['blockers']+'。下一步：'+row['minimum_next_step']+'。'+evidence])+' |'
        elif line.startswith('- 3DGS：'):
            lines[i]='- 3DGS：官方room30k已完成，训练2008.44秒、渲染73.91秒、指标64.15秒；39帧PSNR31.640919、SSIM0.920699、LPIPS-VGG0.216855。作者2023参考为30.632988/0.913727/0.220723，当前commit不同，不能事后设阈值宣称数值等价。无需提高该作业优先级或重复训练。'
        elif line.startswith('- GeoQuery：'):
            lines[i]='- GeoQuery：311张原图及独立环境已完成CPU验收；累计源请求预留271405050/300000000字节。原生短实验12945330已提交，最多10GPU分钟、免费debug；实际拿卡后预计2–8分钟，排队未知。完整60k成本待短实验实测后给出。'
        elif line.startswith('计算账本：'):
            lines[i]=f"计算账本：实耗{gate['actual_gpu_seconds']}秒 + 新短实验预留600秒 + 后续VGGT预留1800秒 = {gate['total_with_future_vggt_and_geoquery']}/10800 GPU秒。CPU下载、安装和检查新增费用为零。"
        elif line.startswith('GeoQuery原生依赖约束已找到兼容方案：'):
            lines[i]='GeoQuery下载额度已批准并执行。独立环境保留原依赖和官方源码，原生CLI、311帧相机/点云、3/6/9切分通过；训练9视图从112627原始点中保留26340点，含181个坐标/颜色完全相同的合法重复点。两次验证脚本问题及修复前后证据全部保留。此兼容环境不等于恢复出了作者完整环境。'
        elif line.startswith('仍待用户回复的范围为'):
            lines[i]='仍待用户回复的下载范围为Co3D额外1GB源请求额度；原room高优先级方案因普通队列已经完成而失效，未执行提价。GeoQuery300MB、测试9帧与验证11帧均已批准并落实。全部baseline尚不能宣称论文级官方数字复现通过。'
    lines += ['', '## 本次新增证据', '',
        '[完整官方room验收](native_cpu_room_closeout_v1/official_room_acceptance.json)、[GeoQuery下载与CPU验收](native_cpu_room_closeout_v1/geoquery_cpu_acceptance.json)、[原生短实验冻结条件](geoquery_native/native_probe_v1/criteria.json)。',
        'GeoQuery官方加载器的K与直接除4或按图像边长比例缩放均不完全相同，最大元素差分别1.53183/1.14943像素；已保持原生路径并记录，原始重采样的精确等价性未确认。深度加载器不自动处理尺度或置信度，因此参考深度必须预先与所选坐标系及RGB网格一致。', '']
    (CLOSURE/'REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf8')
    save(OUT/'delivery.json',{'status':'EVIDENCE_UPDATED_NOT_FULL_BASELINE_FROZEN','GPU_probe':'12945330',
        'report_sha256':sha(CLOSURE/'REPORT.zh-CN.md'),'machine_table_sha256':sha(CLOSURE/'acceptance_table.json'),
        'prior_document_snapshots':str((OUT/'before_docs').relative_to(ROOT))})
    print(json.dumps({'status':'UPDATED','room_metrics':result,'room_deltas':room['ours_minus_author_reference'],
        'geoquery_source_request_reservation':assets['source_requests_cumulative_reserved'],'full_baseline_frozen':False}))


if __name__=='__main__':main()
