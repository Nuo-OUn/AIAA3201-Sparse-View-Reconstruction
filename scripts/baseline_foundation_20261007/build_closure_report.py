"""Evidence-bound closure update; preserves earlier reports under source_before."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
OUT=BASE/'closure_20261008'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    original=read(OUT/'source_before_closure_docs/runs/baseline_foundation_20261007/acceptance_table.json')
    components=original['components']
    for r in components:
        name=r['component']
        if name=='COLMAP初始化 + GS公共组件':
            r['valid_scope']+='；新增3场景原生SIFT对应检查，Re10k126共同非退化对独立测量'
            r['blockers']='官方room30k仍排队；Re10k原生自标定与参考轨迹差异无唯一归因。两个零基线对的RGB完全相同，不能据此认定轨迹错误。'
            r['evidence'] += ['closure_20261008/colmap_pairs/interpretation_v1.json','closure_20261008/content_split/impact_and_candidate_metrics.json']
        if name=='VGGT初始化':
            r['minimum_next_step']='确认源数据总下载上限4→5GB后补余4类，CPU精确抽帧核查通过才提交原生41类quick一次'
            r['blockers']='37/41类完成；3999482348/4000000000字节硬上限已停止下载；GPU全量验证未提交'
            r['evidence'] += ['official_vggt_co3d_full/local_transfer/local_cpu_segmented2/hpc_import.json','closure_20261008/co3d_cap_amendment_plan.json']
        if name=='VGGT-Ω初始化':
            r['blockers']='作者已明确max_size512为修复后评估协议，当前锁定版本已执行；论文数值等价尚未建立验收容差，不能后设阈值宣称通过'
            r['minimum_next_step']='以修复后原生512完整结果为官方参照，保留416对照及数值差；不再为已解决的resize协议问题重复跑GPU'
            r['official_protocol_execution']='PASS'
            r['official_numeric_equivalence']='UNVERIFIED'
            r['evidence'] += ['closure_20261008/omega_protocol_resolution.json']
        if name=='GeoQuery项目接口':
            r['blockers']='实际HPC锁定版本原生60k尚未运行；已恢复ReconFusion room3/6/9划分，依赖、原始images_4、预计算参考深度仍未就绪；旧缺口记录的本地版本引用已纠正'
            r['minimum_next_step']='按实际HPC原生入口准备独立环境和room资料；先短吞吐对照，再确定完整60k预算，不能把接口检查当作完整论文复现'
            r['evidence'] += ['closure_20261008/geoquery_native/actual_hpc_inventory.json',
                              'closure_20261008/geoquery_native/room_split_verification.json',
                              'closure_20261008/geoquery_native/reconfusion_room_inventory.json']
        if name in ('COLMAP初始化 + GS公共组件','VGGT初始化','VGGT-Ω初始化','GeoQuery项目接口','已批准独立RNG修复','i3dgs即时重建项目协议'):
            r['valid_scope']+='；正式项目图片指标使用已批准内容隔离v1（Re10k9、DL3DV39、Waymo25），旧Re10k35帧不得作为严格未见RGB结果'
            r['evidence'] += ['closure_20261008/content_split/adoption_approval.json','../baseline_v1_evaluation_20261008/index.json']
    components.append(dict(component='测试RGB内容隔离修复',implementation='PASS',official_reproduction='N/A',
        project_adaptation='PASS',comparison_fairness='PASS',
        valid_scope='固定三场景精确像素相异；Re10k9/35覆盖；36组当前结果完成重汇总。不是时间独立性或全新盲测证明',
        blockers='旧Re10k35测试及35验证分别有26/24张与训练完全相同；原验证集不能直接用于干净调参',
        minimum_next_step='后续表一律经过p4.baseline_results；改变数据需新内容审计',
        evidence=['closure_20261008/content_split/summary.json','closure_20261008/content_split/regression_windows.json',
                  '../baseline_v1_evaluation_20261008/index.json']))
    index=read(ROOT/'runs/baseline_v1_evaluation_20261008/index.json')
    assert index['count']==36 and index['status']=='PROJECT_EVALUATION_CORRECTED_NOT_FULL_BASELINE_FROZEN'
    budget=read(OUT/'submission_rounding/live_budget_gate.json')
    accounting=read(OUT/'accounting.json')
    receipt=read(BASE/'official_vggt_co3d_full/local_transfer/local_cpu_segmented2/hpc_import.json')
    pending=[{'scope':'Co3D source download cap4→5GB','status':'AWAITING_HUMAN_REPLY','plan':'co3d_cap_amendment_plan.json'},
             {'scope':'Optional same pending roomjob high priority maximum0.73→2.18CNY','status':'AWAITING_HUMAN_REPLY','plan':'room_queue_proposal.json'}]
    new=dict(schema_version=2,recorded_utc=datetime.now(timezone.utc).isoformat(),release_status='NOT_FROZEN',
        components=components,official_and_project_tables_separate=True,
        completed_this_closure=['AuthorOmega benchmark resize protocol resolved from primary source',
            'Three-scene independent matched-feature epipolar geometry',
            'Full source/processed/RGB cross-split identity check',
            'Approved9-frame Re10k scope adopted;36current result groups validated without retraining',
            'ReconFusion room3/6/9split metadata recovered and native split indexing verified',
            'Co3D37complete categories exact cache imported; cap correctly stopped remainder'],
        budget={**budget,'committed_with_future_vggt_seconds':sum(budget[k] for k in ('actual_gpu_seconds','pending_reserved_gpu_seconds','new_gpu_reservation_seconds')),
                'new_gpu_seconds_this_closure':0,'new_paid_cny_this_closure':0},
        pending_approvals=pending,source_preservation=accounting['source_preservation'],
        project_publication_index='runs/baseline_v1_evaluation_20261008/index.json',
        official_benchmark_remaining=['3DGS native room30k+metrics, jobs12942499/12942574',
            'VGGT41category complete native quick after input completeness',
            'GeoQuery full native recipe/environment/depth/run; native interface tests alone insufficient',
            'i3dgs author numerical match not demonstrated for released MegaLoc versus paperMixVPR'],
        result_disposition={'retain':['All originals and checkpoints','DL3DV/Waymo declared project results',
            'Re10k models and approved9frame reaggregations','nativeOmega512 full observations','nativei3dgs room observations',
            'RepairedC1/C2 and retainedR0/C0'],
            'historical_only':['OldRe10k35frame unseen-RGB claim','OldC1/C2 strict paired claim'],
            'reevaluation_completed':'36currentgroups, existing per-frame metrics and hash-checked pixels; GPU0',
            'retraining_required_by_this_closure':[],'confirmed_method_failure':[],
            'unverified':['Full official benchmark completion/numeric agreement as separately recorded',
                          'Unique cause of Re10k nativeCOLMAP self-calibration discrepancy',
                          'i3dgs true geometric completeness; insufficient shared-frame ATE remainsN/A']},
        co3d_import=receipt)
    evidence=[]
    for name in sorted({p for r in components for p in r['evidence']}):
        path=BASE/name
        evidence.append({'path':name,'exists':path.is_file(),'sha256':sha(path) if path.is_file() else None})
    new['evidence']=evidence
    save(OUT/'acceptance_table.json',new)
    lines=['# Baseline 收口实测报告（2026-10-08）','',
        '**尚未整体封版。已修复一个此前审计遗漏的数据协议问题，并完成36组正式结果重汇总。** 原始数据、模型、旧结果保留；本轮新增GPU开销为零。','',
        '## 本轮已完成','',
        '1. **Re10k图片内容重叠已证实并按用户批准修复。** 279帧只有177份不同RGB；35测试中26张、35验证中24张与训练完全相同。原始字节、处理后字节、解码RGB三层检查一致。正式测试改为固定9张，不按分数选择。DL3DV39和Waymo25保持原范围；36组当前baseline输出已核对预测/参考哈希并重新汇总。CPU12943256运行6秒，12943289运行3秒。','',
        '2. **Ω的resize协议疑点已解决。** 作者明确早期max_size416是评估错误，修复应为512；当前锁定commit48b23c8就是修复版本，已执行完整16场景原生512并精确重跑核对。AUC3/30=35.0000/71.4630，作者表35.5/73.4；AbsRel0.091463对0.094。保留差异，不追加事后通过阈值。来源：[作者说明](https://github.com/facebookresearch/vggt-omega/issues/63#issuecomment-5786529814)。','',
        '3. **COLMAP新证据已落盘。** Re10k126共同非退化训练图像对、22461个匹配，原生Sampson均值0.579px、参考轨迹0.411px；差异已存在原生重建中，不能归咎于已验收的导出转换。两个零基线对实际RGB完全相同，不能当作轨迹错误证据。没有据此更改相机模型或按测试分数选对齐方式。','',
        '4. **GeoQuery原生资料继续补齐。** 改用HPC实际commit8439c4f核查，纠正此前本地不同版本引用。通过官方ReconFusion原包的受限Range读取，已恢复room3/6/9划分及311帧元数据，并与现有room顺序和原生切分函数独立对照通过。累计小元数据请求不足1MB，未下载1.1GB整包。原始room图片还需约80.6MB；原生示例依赖及预计算参考深度尚未准备完成，原生60k尚未运行。[数据来源](https://reconfusion.github.io/)。','',
        '5. **Co3D下载推进至37/41类。** 22605个文件已精确回传HPC；源请求3999482348字节，触及批准的4GB硬上限，剩toytruck/umbrella/vase/wineglass。已准备保留账本、缓存和抽帧的5GB续传方案，等待扩额确认。全41类GPU验证尚未提交。','',
        '## 四维验收','',
        'PASS均只限表内范围。官方原生入口执行、协议一致和论文数字一致是不同证据；缺少数字参照标UNVERIFIED。','',
        '| 方法/组件 | 实现检查 | 官方复现 | 项目适配 | 比较公平性 | 有效范围 / 阻塞 / 最小下一步 |',
        '|---|---|---|---|---|---|']
    for r in components:
        ev='、'.join(f'[{Path(p).name}](../{p})' for p in r['evidence'][-3:])
        lines.append('| '+' | '.join([r['component'],r['implementation'],r['official_reproduction'],r['project_adaptation'],r['comparison_fairness'],r['valid_scope']+'；'+r['blockers']+'。下一步：'+r['minimum_next_step']+'。'+ev])+' |')
    lines += ['', '## 余项与成本', '',
        '- 3DGS：12942499仍排队，12942574等待其完成。拿到A40后训练预计30–60分钟、硬上限75分钟；评估2–5分钟、导出1–3分钟，训练及评估排队均未知。普通队列预留0.73元。可选提高同一作业优先级、最高2.18元的方案尚待确认；未取消或重复提交。',
        '- VGGT：下载4→5GB待确认。准备好的有界CPU续传最多25分钟，再做精确导入与独立完整抽帧检查；拿到GPU后预计10–28分钟，进程上限1700秒、Slurm预留30分钟，无自动重跑。',
        '- GeoQuery：目前可使用的标签是“GeoQuery项目改编版”。完整原生流程需要补独立依赖、原图与预计算深度，先作短吞吐测量再确定60k预算；未把此项写成已完成，未占GPU等待安装。',
        '- i3dgs：原生room已执行并通过逐帧指标和曝光检查；公开MegaLoc与论文MixVPR不同，没有已建立的room作者数字参照。Re10k即时模式30次GS更新是原生EOF行为，不能称充分收敛。真实几何完整性仍缺证据，少于可对齐共同帧的ATE保持N/A。','',
        f"计算账本：实耗{budget['actual_gpu_seconds']}秒 + 已提交预留{budget['pending_reserved_gpu_seconds']}秒 + 待提交VGGT预留{budget['new_gpu_reservation_seconds']}秒 = {new['budget']['committed_with_future_vggt_seconds']}/10800 GPU秒。本轮CPU检查和重汇总没有新增GPU费用。",'',
        '## 旧结果如何使用','',
        '所有旧产物保留。Part1、i3dgs、P3已有模型无需因图片重叠重训；Re10k必须使用已批准9帧新表。P3新C1/C2替代旧混杂对照，R0/C0继续复用。旧Re10k35帧与旧C1/C2只作历史观察。指标公式没有已确认错误，不需全量重算图片指标。没有充分证据新增METHOD_FAILURE结论；低PSNR、相机差异与官方数字缺口分别保留。','',
        '后续创新使用 [固定入口说明](../../../docs/BASELINE_FOUNDATION.zh-CN.md) 和 [正式36组表](../../baseline_v1_evaluation_20261008/RESULTS.zh-CN.md)。Re10k旧验证集的内容重叠尚不适合作为干净调参集，测试场景既往查看情况已经披露。','',
        '仍待用户回复的范围仅为已提出的Co3D额外1GB源请求额度和可选room高优先级费用；9帧协议已批准并落实。全部baseline尚不能宣称论文级官方数字复现通过。']
    (OUT/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (BASE/'acceptance_table.json').write_text(json.dumps(new,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (BASE/'REPORT.zh-CN.md').write_text('# Baseline 当前验收入口\n\n最新报告为 [2026-10-08收口实测报告](closure_20261008/REPORT.zh-CN.md)。\n\nRe10k跨划分图片内容重叠已经实测并按批准的9帧协议修复，36组正式结果已汇总。全部baseline仍未整体封版：官方3DGS排队、VGGT完整41类输入未齐、GeoQuery原生训练仍有缺口。\n\n[旧报告保留副本](closure_20261008/source_before_closure_docs/runs/baseline_foundation_20261007/REPORT.zh-CN.md)中的旧状态由新报告逐项更正；原始实验数据没有覆盖。\n',encoding='utf8')
    print(json.dumps({'components':len(components),'evidence_missing':[r['path'] for r in evidence if not r['exists']],'release_status':'NOT_FROZEN'}))


if __name__=='__main__':main()
