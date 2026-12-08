"""Build a scoped acceptance register from immutable measured evidence."""
import hashlib
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'


def read(name):return json.loads((BASE/name).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accounting',default='jobs/depth_completed/accounting_preservation.json')
    args=parser.parse_args()
    rows=[]
    def row(name,implementation,official,adaptation,fairness,scope,blockers,evidence,next_step):
        rows.append(dict(component=name,implementation=implementation,official_reproduction=official,project_adaptation=adaptation,
                         comparison_fairness=fairness,valid_scope=scope,blockers=blockers,evidence=evidence,minimum_next_step=next_step))
    row('指标评估器','PASS','PASS','PASS','PASS','108对项目PNG及2对作者room PNG；PSNR/SSIM/LPIPS各口径单列；官方复现PASS仅指2对保存图指标',
        '不包含训练复现；FP32控制与官方默认TF32设置必须分别标注；Alex/VGG不得混列',
        ['official_metric_sample/results.json','official_native_metrics/comparison.json','../validation_stage01_20261007/stage1_metrics/vgg_v1/summary.json'],
        '冻结指标名称、输入范围、精度和PNG/float口径；现有结果无需因本轮检查重训')
    row('COLMAP初始化 + GS公共组件','PASS','UNVERIFIED','PASS','PASS','3场景COLMAP导出/解析/投影/训练对齐；GS限DL3DV一个固定训练图的状态恢复与非退化单步对照；公平性限定Part1整体初始化流程项目表',
        'Re10k约50.06°参考差异仍无唯一归因；原始课程上游位姿/像素原点转换缺少来源；未完成官方room训练',
        ['colmap/summary.json','colmap/raw_reference/summary.json','gs_supplement_retry/comparison.json','gs_foundation/p1_comparison.json','gs_foundation/p3_comparison.json','gs_foundation/failure_cpu_diagnosis.json','../validation_stage01_20261007/stage1_camera_cpu/summary.json','../validation_stage01_20261007/stage1_camera_gpu_tracked_guard/summary.json'],
        '完成官方room原生训练；保留Re10k测量并披露参考轨迹性质，不按test分数更改对齐')
    row('VGGT初始化','PASS','UNVERIFIED','PASS','PASS','4视图原生预测/导出；Re10k209视图精确重放；另有官方evaluation分支6序列/60帧/270对Co3D检查通过；公平性限定项目crop/global50/250k协议',
        '项目初始化不是官方square+可选BA demo协议；官方单类别几何验证已通过，但缺完整41类官方数字参照',
        ['neural/vggt/summary.json','neural_full_replay/replay/summary.json','neural_official_plan.json','official_vggt_co3d/gpu_debug_v1/summary.json','official_vggt_co3d/strict_checkpoint.json'],
        '官方完整41类quick仍需大规模数据批准；当前单类别没有对应作者数字，不提升为完整复现PASS')
    row('VGGT-Ω初始化','PASS','UNVERIFIED','PASS','PASS','官方416 Reproduction权重；4训练视图适配；完整原生Sintel16场景160相机/720对与154有效深度帧、6原生合法跳过',
        '原生max_size512及文档balanced416完整执行与原始预测检查PASS；两套位姿结果均与作者表有差异，文档配置不能唯一绑定作者评估协议',
        ['neural/vggt_omega/summary.json','neural/preflight.json','neural_official_plan.json','official_omega_sintel_native_v2/full/summary.json','official_omega_sintel_native/depth_gate_diagnosis.json'],
        '保留两套预注册结果和原始预测；定位作者参照协议差异；不改项目初始化协议或按分数选择配置')
    row('i3dgs即时重建项目协议','PASS','UNVERIFIED','PASS','UNVERIFIED','4个原生重放、6历史leaf渲染；原生room311输入/39测试/8459GS更新，逐帧指标与曝光独立通过；严格协议与官方含test定位协议分表',
        'Re10k full/sparse各仅30次GS更新；不能标充分收敛；公开MegaLoc与论文MixVPR不同；无room独立作者数字；DL3DV/Re10k仅1共同帧，配对ATE不可用；缺真实几何完整性证据',
        ['i3dgs_trace_audit.json','i3dgs_paired_pose_scope.json','i3dgs_official_room/plan.json','i3dgs_official_room/independent_acceptance.json','i3dgs_official_room/per_frame_metrics.json','i3dgs_official_room/reference_assessment.json','../validation_stage01_20261007/stage1_i3dgs_gpu/summary.json'],
        '保留原生room参照与项目即时终态；披露JPEG/float及LPIPS raw01差异；若增加finetune需另立统一协议')
    row('GeoQuery项目接口','PASS','UNVERIFIED','PASS','PASS','三场景原生封装接口、双后端渲染及TRAIN-only深度坐标；修复后完整两轮生成/训练来源和配对关系通过；PASS仅指声明的项目改编流程',
        'GS深度替换显著改变生成，不能宣称与作者参考深度等价；原生60k训练/作者结果仍未复现；项目适配不等于原论文全方法',
        ['geoquery/verdict.json','geoquery/repeat_v1/summary.json','geoquery_gsplat/renderer_gpu_v1/summary.json','geoquery_depth_control_v2/depth_gpu_v1/summary.json','geoquery_depth_control_v2/inference_gpu_v1/summary.json','geoquery_depth_control_v2/schedule_remaining_contract.json'],
        '以GeoQuery项目改编版标注当前结果；保留参考深度和60k原生流程缺口，作者数字比较需独立完整证据')
    row('旧C0/C1/C2配对对照','PASS','N/A','UNVERIFIED','FAIL','全一权重loss/像素梯度、零权重处理、9个R1→R2加载；FAIL仅针对固定真实批次/同生成图的严格配对主张',
        '旧结果存在pseudo消耗真实Python RNG及R1 RGB不一致的混杂；新命名空间已修复并完成12训练阶段，旧结果不覆盖',
        ['fusion/verdict.json','fusion/repeat_v1/cpu_sampling_regression.json','fusion/shared_r1_v1/summary.json','fusion/adam_corrected_v1/summary.json'],
        '旧R1/R2仅保留为历史观察；严格配对表使用新C1/C2，复用已校验的旧C0')
    row('已批准独立RNG修复','PASS','N/A','PASS','PASS','3场景CPU完整6000次真实采样及GPU8步/4+4恢复；正式两轮36动作及12训练阶段验收通过；限定三个场景seed2026',
        '36动作/12训练/2181证据检查通过；这是三个既定场景单种子验收，不证明创新优越性或所有配置通用性',
        ['fusion/repeat_v1/summary.json','fusion/integration_mapping.json','candidate_branch_receipt.json','selective_rerun/plan.json','selective_rerun/read-only_review.json','selective_rerun/c0_reuse_receipt.json','selective_rerun/approved_integration_receipt.json','selective_rerun/approved_gate_check.json'],
        '新C1/C2取代旧混杂对照用于项目配对表；保留C0；新增策略从此固定协议派生')
    row('HI-SLAM2 / S3PO-GS','N/A','N/A','N/A','N/A','当前没有实际运行','本轮不新增方法部署',[], '无')
    for r in rows:
        if r['component'] in ('GeoQuery项目接口','已批准独立RNG修复'):
            r['evidence'].extend(['selective_rerun/postrun_v3/summary.json','selective_rerun/postrun_v3/descriptive_metrics.json'])
        if r['component'] == 'GeoQuery项目接口':
            r['evidence'].append('geoquery/official_reference_gap.json')
        if r['component'] == 'VGGT-Ω初始化':
            r['evidence'].extend(['official_omega_sintel_doc416_observer/native512_repeat/summary.json',
                'official_omega_sintel_doc416_observer/documented416/summary.json',
                'official_omega_sintel_doc416_observer/comparison.json',
                'official_omega_sintel_doc416_observer/launch_readiness.json',
                'official_omega_sintel_doc416_observer/config_assessment.json'])
        if r['component'] == 'VGGT初始化':
            r['evidence'].extend(['official_vggt_co3d_full/download_plan.json','official_vggt_co3d_full/offline_transport_regression.json'])
            r['evidence'].append('co3d_transfer_tests/continuation_v3_launch.json')
            r['evidence'].extend(['co3d_transfer_tests/pre_submission_hardening/offline_windows_v1.json',
                'co3d_transfer_tests/pre_submission_hardening/offline_hpc_v1.json',
                'co3d_transfer_tests/pre_submission_hardening/live_ledger_gate.json'])
    evidence=[]
    for name in sorted({x for r in rows for x in r['evidence']}):
        p=BASE/name
        evidence.append(dict(path=name,exists=p.is_file(),sha256=sha(p) if p.is_file() else None))
    accounting=read(args.accounting)
    budget_limit=accounting.get('budget_gpu_seconds',7200)
    replay=read('neural_full_replay/replay/summary.json')
    zeros={}
    for item in replay['historical_zero_frames']:zeros[item['zero_cause']]=zeros.get(item['zero_cause'],0)+1
    result=dict(schema_version=1,recorded_utc=datetime.now(timezone.utc).isoformat(),release_status='NOT_FROZEN',
        status_vocabulary=['PASS','FAIL','UNVERIFIED','N/A'],scope_warning='Every PASS is restricted to valid_scope; no entire method/scene/config generalization',
        components=rows,evidence=evidence,budget=dict(total_gpu_seconds=accounting['total_validation_gpu_seconds'],limit_gpu_seconds=budget_limit,remaining_gpu_seconds=budget_limit-accounting['total_validation_gpu_seconds'],new_paid_cny=accounting.get('paid_new_cny',0),paid_committed_cny=accounting.get('paid_committed_cny',0)),
        original_source_preservation=accounting['source_preservation'],
        retained_validation_failures=[dict(path='gs_foundation/p1_comparison.json',interpretation='Strict trajectory equality failed; later local controls do not convert the original test to PASS'),
            dict(path='gs_foundation/p3_comparison.json',interpretation='Strict trajectory equality failed; native numerical nondeterminism documented separately'),
            dict(path='geoquery/repeat_v1/summary.json',interpretation='Strict output repeatability unsupported; input transport exactness is a separate scoped PASS'),
            dict(path='fusion/repeat_v1/summary.json',interpretation='Original fixed-gradient comparison reused mutable optimizer state and is invalid; corrected independent-copy test is fusion/adam_corrected_v1/summary.json')],
        confirmed_causes=dict(vggt_zero_frames=zeros,gs='Native CUDA backward numerical nondeterminism amplified by Adam near degenerate isotropic rotations; no demonstrated optimizer/restore formula error',
                              geoquery='Wrapper/native inputs exact; native repeated forward output not bitwise deterministic; precise upstream kernel not isolated',
                              c0_sampling='Shared Python RNG changes real view sequence after pseudo sampling'),
        old_results_disposition=dict(retain=['All raw observations and checkpoints','Part1 results under declared project protocol','i3dgs results explicitly labelled immediate reconstruction','Part3 shared R0 and C0'],
            reevaluate_required_by_confirmed_metric_bug=[],retrain_required_by_confirmed_core_optimizer_bug=[],
            completed_selective_retrain=['12 C1/C2 R1/R2 stages and all36descendant actions completed; scoped postrun_v3 PASS'],conditional_retrain=[],
            confirmed_method_failures=[],unverified=['Full official training benchmarks','Re10k COLMAP/reference discrepancy attribution','Complete GeoQuery backend/depth/schedule equivalence']),
        approval_pending=[dict(scope='VGGT41类完整quick的CPU标注/抽中RGB下载，上限4000000000字节',
            known_annotation_bytes=1050881849,plan='official_vggt_co3d_full/download_plan.json',
            plan_sha256=sha(BASE/'official_vggt_co3d_full/download_plan.json'),status='AWAITING_EXPLICIT_DOWNLOAD_APPROVAL')],
        approvals_received=[dict(scope='Full official Sintel 684MB download and bounded validation',evidence='neural_official_plan/sintel_fetch/authorization.full.20261008.json',cpu_download_job='12942231; network failed, same-data local CPU transfer fallback'),dict(scope='room download; merge exact RNG patch; shared R1; selective36actions',evidence='selective_rerun/approved_integration_receipt.json')],
        minimum_next_budget=[dict(task='Official room dataset',resource='CPU',download_bytes=314994979,uncompressed_bytes=336018507,status='COMPLETE_314_FILES_HASH_CRC_PASS'),
           dict(task='3DGS official room 1k throughput probe',gpu_seconds=66,status='COMPLETED_12942428; native execution63.15s'),
           dict(task='3DGS official room 30k native run',gpu_minutes=[30,60],allocation_hard_cap_minutes=75,status='APPROVED; submitted12942499, paidreservation0.73CNY; totalGPUbudget3h'),
           dict(task='i3dgs official room native run+metrics',gpu_minutes=[3,8],status='COMPLETED_12942429_12942461;39framestructural/perframe/exposurePASS;paperqualityUNVERIFIED'),
           dict(task='Selective C1/C2 36-action repair',actual_gpu_seconds=1119,allocation_hard_cap_minutes=45,status='COMPLETE_POSTCHECK_PASS; includes7seconds of6preflightfailures'),
           dict(task='GeoQuery independent renderer and depth controls',gpu_minutes=1.116666667,status='COMPLETED_LOCAL_SCOPE; includes failed metadata observer attempt'),
           dict(task='GeoQuery project two-round contract',gpu_minutes=0,status='COMPLETE_POSTRUN_V3; no additional training required for declared project schedule'),
           dict(task='Omega full Sintel native benchmark',download_bytes=684360855,status='COMPLETE_NATIVE512_AND_DOCUMENTED416; 16scenes160frames720pairs each; rawpredfinitePASS; authorprotocolassociation unresolved'),
           dict(task='VGGT official Co3D quick',gpu_minutes=[10,30],status='ISOLATED_ENV_AND_6_SEQUENCE_DEBUG_PASS; full41download CPU approval pending; fullGPUestimate remains planning only')])
    if (BASE/'official_gs_room/full_approval.json').is_file():
        result['approvals_received'].append(dict(scope='Native room30k <=75GPUmin, <=0.73CNY; total validation cap3GPUh',evidence='official_gs_room/full_approval.json'))
    if (BASE/'official_vggt_co3d_full/approval.json').is_file():
        result['approval_pending']=[]
        result['approvals_received'].append(dict(scope='Co3D41类标注/选中RGB下载总源数据硬上限4GB，失败请求计入',evidence='official_vggt_co3d_full/approval.json'))
        for item in result['minimum_next_budget']:
            if item['task'] == 'VGGT official Co3D quick':
                item['status']='CPU_DOWNLOAD_APPROVED_IN_PROGRESS; HPC12942905TLSfailed0GPU, localCPUfallback shares4GBledger; fullGPUafterindependentinputaudit'
        for r in rows:
            if r['component'] == 'VGGT初始化':
                r['minimum_next_step']='完成已批准4GB上限的CPU下载与独立完整抽帧核查，然后在剩余3GPU小时额度内执行原生41类quick'
    submitted=[]
    for path in sorted((BASE/'jobs').glob('*submission.json')):
        submission=json.loads(path.read_text(encoding='utf-8-sig'))
        if submission.get('status') == 'SUBMITTED':
            submitted.append(dict(job_id=submission['job_id'],stage=submission['stage'],receipt=str(path.relative_to(BASE)),
                command=submission['command'],cost_reserved_cny=submission.get('cost_reserved_cny'),
                afterany_job_id=submission.get('afterany_job_id')))
    result['submitted_jobs']=submitted
    result['job_status_evidence']=dict(path=args.accounting,recorded_utc=accounting['recorded_utc'],
                                     warning='Submission is not completion; newer jobs may not appear in this accounting snapshot.')
    result['co3d_transport_launch']=read('co3d_transfer_tests/continuation_v3_launch.json')
    result['co3d_submission_safety']=read('co3d_transfer_tests/pre_submission_hardening/live_ledger_gate.json')
    result['cleanup_status']=dict(sintel_local_staging_bytes=1474156933,
        status='AUTOMATIC_APPROVAL_REJECTED_DELETE_STAGING; retained under data/staging',
        reason='blocked by policy; no further reason supplied',
        retained_hpc_evidence='neural_official_plan/sintel_transfer_fallback/cleanup_ready.json')
    for path in [BASE/'acceptance_table.json']:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    lines=['# Baseline 基础验证与最小修复验收报告','',
        '当前状态：**尚未冻结 baseline_v1**。用户已批准room下载、独立RNG补丁合并和36动作选择性重跑；补丁已精确集成两端，原文件与旧结果均已保留。选择性36动作已完成并通过独立后验检查；短测试与接口通过不等于完整benchmark复现。','',
        f"截至记账快照 {args.accounting}，累计验证 {accounting['total_validation_gpu_seconds']} GPU 秒（含上一轮83秒及失败验证尝试），已结算新增费用 {accounting.get('paid_new_cny',0)} 元；批准总额度 {budget_limit/3600:g} GPU小时，账面剩余 {budget_limit-accounting['total_validation_gpu_seconds']} 秒。正在运行和之后提交的作业尚须结算，不能把账面剩余额度视为全部可用。原冻结132文件中仅2个已批准产品文件修改，旧字节备份及新SHA绑定在集成收据。",'',
        '计划见 [PLAN.zh-CN.md](PLAN.zh-CN.md)，全部可复跑验证代码位于 scripts/baseline_foundation_20261007；机器表 acceptance_table.json 记录范围、证据哈希、预算和后续动作。','',
        '| 方法/组件 | 实现检查 | 官方复现 | 项目适配 | 比较公平性 | 有效范围及阻塞 | 最小下一步 |',
        '|---|---|---|---|---|---|---|']
    for r in rows:
        links='、'.join(f'[{Path(x).name}]({x})' for x in r['evidence'])
        lines.append('| '+' | '.join([r['component'],r['implementation'],r['official_reproduction'],r['project_adaptation'],r['comparison_fairness'],r['valid_scope']+'；'+r['blockers']+'。证据：'+links,r['minimum_next_step']])+' |')
    lines += ['', '已落实的修复和实测：', '',
      '- **唯一确认并合并的产品修复：独立pseudo RNG。** 旧C1/C2伪视图抽样会改变真实训练批次。两文件精确补丁已获批并应用；源文件原件、旧结果、失败记录全部保留。新结果在 runs/part3_baseline_v1_candidate。',
      '- **选择性重跑完成。** 12训练+12评估+6渲染+6生成共36动作，GPU用时18分39秒（含6次启动预检失败共7秒）。postrun_v3核查2181份证据通过，三场景每轮3000次真实监督、750次生成loss；其中30次与增密/剪枝重绑定同一步，720次具有直接Adam更新。原生官方CPU控制证实每参数Adam步数2970，不能误要求3000；这些30步梯度仍可能影响增密统计。',
      '- **配对关系成立，增益如实保留。** 同R0、共享R1生成RGB、真实批次与旧C0一致；R2允许各分支生成变化，父模型和来源完整可追溯。Waymo/DL3DV/Re10k的R2 PSNR（C0/C1/C2）分别为15.52875/15.59907/15.52992、18.58237/18.74228/18.59760、14.70855/14.95461/14.82270。单种子描述性结果不证明统计显著性；不因C2未超过C1而调整测试策略。',
      '- **i3dgs原生room。** 311输入、291最终关键帧、39测试；8459次Gaussian更新、61次测试位姿更新、0次测试Gaussian更新。保存JPEG逐帧重算与官方CSV一致：PSNR28.2939、SSIM0.8767、LPIPS-VGG raw01=0.2363；浮点指标分开。曝光独立核查通过。当前代码MegaLoc不同于论文MixVPR，且论文无room单场景数字，官方数字复现仍未验证。',
      '- **Ω完整Sintel及配置对照。** 每套16场景/160帧/720对；154帧具有有效参考深度，6帧按原生mask合法跳过。两套原始预测有限且保存。max_size512为AUC3/30=35.0000/71.4630、AbsRel0.091463、delta90.3032%；balanced416为32.4074/70.1806、0.089013、90.3449%。native512重复与前次四指标完全一致；作者表为35.5/73.4、0.094、89.9%。文档416只绑定预处理调用，无法据此证明整套论文协议等价；没有按分数挑配置。',
      '- **VGGT官方小样本及全量准备。** 固定evaluation分支、独立依赖覆盖层、现有权重1797项严格加载通过；官方parkingmeter6序列/60帧/270对原生入口通过，尚不能代替41类quick。全量下载脚本12项离线回归通过；已知标注1.05GB，总请求数据硬上限4GB，已获用户4GB下载批准；HPC首次TLS失败31秒、0GPU，当前用本地CPU下载并受同一账本和HPC互斥锁保护，下载完成后传回HPC验证。',
      '- **VGGT下载接续，尚未提交全量GPU验证。** 前次cup压缩包目录响应不完整，已拦截并保留失败；1435个文件精确回传HPC，累计请求1,520,233,419字节。分段读取在本地/HPC各27项离线测试通过；2026-10-08北京时间12:08:34启动8类并发、单段最多2MiB、25分钟有界下载。原抽样、4GB共享账本和旧缓存不变。若本轮数据齐全且无排队，计划CPU下载/回传/核验及GPU验证完成窗口12:48–13:41；CPU/GPU排队未知，失败或超时停止。完整输入导入后才允许CPU独立抽帧核验，通过且3GPU小时预算充足才提交一次GPU作业。收据见co3d_transfer_tests/continuation_v3_launch.json。',
      '- **自动提交保护。** 在后续入口实际调用前修复预算只读旧快照、提交后才写凭据的两项控制缺口，未修改活动下载器或模型协议。现在包含所有bf_验证GPU记录并拒绝任何未知GPU提交；提交前独占永久claim，含终态的同stage也拒绝再次提交。Windows/HPC各13项离线测试通过；实时账本为2556已结算+4800待运行预留+1770新预留=9126/10800GPU秒。原始控制脚本已保留；这只是提交控制验收，不是模型复现通过。',
      '- **未证实为实现错误的异常。** VGGT的13个零贡献帧已由全量重放解释为置信度和点数限制；GS严格全轨迹差分失败保留，原生重复也因近零梯度与Adam数值敏感而分岔；独立状态恢复和非退化控制通过。Re10k COLMAP与参考位姿仍有约50.06度差异，参考为估计轨迹且上游转换来源不完整，不能直接标方法失败。',
      '- **GeoQuery适配范围。** 接口、独立gsplat渲染、TRAIN-only深度坐标及两轮项目来源检查已通过。更换参考深度显著改变生成，不能声称当前GS深度与作者参考深度等价。主表须标GeoQuery项目改编版；原生60k调度和作者数字仍未复现。', '',
      '旧结果处置：全部原始产物保留。Part1没有已证实错误要求重训；可作为明确项目协议结果保留，但不能当官方论文数字复现。i3dgs保留即时重建终态标签，Re10k full/sparse各30次GS更新不能称充分收敛。P3旧R0/C0保留，新C1/C2替换旧混杂对照进入项目配对表。没有因本轮已确认指标错误而必须重评的组，没有已确认公共优化bug要求全量重训，也没有足够证据统一标METHOD_FAILURE。', '',
      '剩余冻结条件：①完整3DGS room30k作业12942499已获批并排队，后接12942574渲染评估；②完成已批准的VGGT完整41类官方抽中输入下载，独立核查抽帧再执行原生quick；③对Ω论文配置、i3dgs论文版本及GeoQuery原生参照缺口作明确处理，不能用其他方法的成功代替。具体依赖、成本和证据见PLAN与机器表。', '',
      '完整3DGS计算预计30–60分钟，训练硬上限75分钟，随后渲染/指标2–5分钟、核查导出1–3分钟；两个资源等待均不可可靠预测。付费预留0.73元，最终按实耗结算。官方复现与项目协议分别记录，健康任务由已安排依赖衔接，无需持续人工轮询。', '',
      '目录清理：已验证HPC保留Sintel数据；本地约1.47GB临时副本的删除被自动审批拒绝，返回仅blocked by policy，未绕过。临时副本集中在data/staging，清理清单和核验收据保留。', '',
      '结论：当前尚未冻结baseline_v1。项目范围内已通过的检查可以支撑对应结果和后续准备；完整论文级跨方法比较与所有官方复现仍未验收。']
    (BASE/'REPORT.zh-CN.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(rows=len(rows),missing_evidence=[e['path'] for e in evidence if not e['exists']],release_status='NOT_FROZEN'),ensure_ascii=False))


if __name__=='__main__':main()
