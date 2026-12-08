"""Record the verified depth and CPU launcher repair without assuming GPU success."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'runs/baseline_foundation_20261007'
CLOSURE=BASE/'closure_20261008'
GEO=CLOSURE/'geoquery_native'
OUT=CLOSURE/'native_progress_v2'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2)

OUT.mkdir(exist_ok=False)
depth=read(GEO/'native_probe_v1/depth_prediction/receipt.json')
fix=read(GEO/'native_probe_path_repair_v2/cpu_path_check.json')
gate=read(GEO/'native_probe_path_repair_v2/budget_gate.json')
forecast=read(GEO/'native_probe_path_repair_v2/gpu_forecast.json')
assert len(depth['frames'])==9 and depth['status']=='TRAIN9_DEPTH_COORDINATE_PASS_ACCURACY_UNVERIFIED'
assert fix['status']=='PASS' and forecast['job_id']=='12945480'
files=[GEO/'native_probe_v1/criteria.json',GEO/'native_probe_v1/depth_criteria.json',
    GEO/'native_probe_v1/depth_prediction/receipt.json',GEO/'native_probe_v1/native_result.json',
    GEO/'native_probe_v1/native_training.log',GEO/'native_probe_path_repair_v2/cpu_path_check.json',
    GEO/'native_probe_path_repair_v2/gpu_forecast.json',GEO/'native_probe_path_repair_v2/budget_gate.json',
    ROOT/'scripts/baseline_foundation_20261007/geoquery_native_probe.py',
    ROOT/'scripts/baseline_foundation_20261007/geoquery_native_path_retry.sh',
    ROOT/'scripts/baseline_foundation_20261007/submit_geoquery_native_path_retry.py']
receipt={'status':'TRAIN9_DEPTH_AND_CPU_PATH_REPAIR_PASS_NATIVE_GPU_SUBMITTED',
    'recorded_utc':datetime.now(timezone.utc).isoformat(),'native_gpu_job':'12945480',
    'last_native_gpu_state_claim':'SUBMITTED; not assumed running or successful',
    'previous_native_failure':{'job_id':'12945330','GPU_seconds':59,'root_cause':'GPU launcher omitted the new overlay bin directory from PATH; installed ninja could not be discovered.',
        'minimal_repair':'Add the exact PATH already used by successful CPU installation; keep source, weights, input, native flags and saved depth unchanged.',
        'regression':'Old PATH missing-ninja failure reproduced; repaired PATH resolves pinned ninja and imports compiled gsplat backend on CPU.',
        'affected_results':['native_probe_v1 startup only; no previous baseline results']},
    'depth':{'status':depth['status'],'train_views':9,'wall_seconds':depth['wall_seconds'],
        'scale':depth['scale'],'errors':depth['errors'],'true_depth_accuracy':'UNVERIFIED','paper_MVSFormer_equivalence':'UNVERIFIED'},
    'budget':gate,'forecast':forecast,'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},
    'cleanup':read(GEO/'transport_recovery_v1/cleanup_blocked.json')}
write(OUT/'receipt.json',receipt)
documents=[CLOSURE/'REPORT.zh-CN.md',CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json',
    BASE/'REPORT.zh-CN.md',BASE/'PLAN.zh-CN.md',ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md']
for p in documents:
    q=OUT/'before_docs'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True)
    with q.open('xb') as f:f.write(p.read_bytes())
table=read(CLOSURE/'acceptance_table.json')
table['recorded_utc']=receipt['recorded_utc'];table['budget']=gate;table['native_probe_latest']=receipt
table['completed_this_closure'].append('Native room TRAIN9 DA3 depth coordinate/scale gates passed;3.8475seconds inference; no test RGB used.')
row=next(r for r in table['components'] if r['component']=='GeoQuery项目接口')
row['blockers']='311张原图、独立环境、CPU原生数据路径和TRAIN9实际参考深度已通过；原生训练首试因启动PATH遗漏失败59GPU秒，CPU修复回归通过，任务12945480已提交；完整60k、作者父GScheckpoint及论文MVSFormer++深度仍未验证'
row['evidence'].append('closure_20261008/native_progress_v2/receipt.json')
table['evidence'].append({'path':'closure_20261008/native_progress_v2/receipt.json','exists':True,'sha256':sha(OUT/'receipt.json')})
for p in (CLOSURE/'acceptance_table.json',BASE/'acceptance_table.json'):
    p.write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
report=(CLOSURE/'REPORT.zh-CN.md').read_text(encoding='utf8')
report=report.replace('实际参考深度与短训练另由任务12945330执行','实际TRAIN9参考深度已通过，路径修复后的短训练由任务12945480执行')
report=report.replace('原生短实验12945330已提交，最多10GPU分钟','TRAIN9实际参考深度已通过，原生启动路径修复后任务12945480已提交，最多10GPU分钟')
report=report.replace('实耗4710秒 + 新短实验预留600秒 + 后续VGGT预留1800秒 = 7110/10800','实耗4769秒 + 新短实验预留600秒 + 后续VGGT预留1800秒 = 7169/10800')
lines=report.splitlines()
for i,line in enumerate(lines):
    if line.startswith('| GeoQuery项目接口 |'):
        lines[i]='| '+' | '.join([row['component'],row['implementation'],row['official_reproduction'],row['project_adaptation'],row['comparison_fairness'],row['valid_scope']+'；'+row['blockers']+'。下一步：'+row['minimum_next_step']+'。[新证据](native_progress_v2/receipt.json)'])+' |'
lines+=['','原生短实验进展：首试12945330的TRAIN9深度完成（3.8475秒），独立尺度相对差6.21e-8，原生返回内外参差为0；未验证深度真实精度。训练启动因验证脚本PATH遗漏停止，保留59GPU秒和完整日志。补齐PATH后CPU回归通过；12945480复用相同深度和原生配置，最多10GPU分钟。','',
    '清理限制：自动审批拦截删除本机 `data/staging/geoquery_native_transfer_v1` 的操作，仅返回“blocked by policy”；未删除任何文件，未换工具重试。原始数据、模型和失败证据完整保留。','']
(CLOSURE/'REPORT.zh-CN.md').write_text('\n'.join(lines),encoding='utf8')
p=BASE/'REPORT.zh-CN.md';s=p.read_text(encoding='utf8').replace('官方3DGS排队','官方3DGS单场景room30k和39帧评估已完成，但版本数值等价尚未声明');p.write_text(s,encoding='utf8')
p=ROOT/'docs/BASELINE_FOUNDATION.zh-CN.md';s=p.read_text(encoding='utf8').replace('3DGS完整room、VGGT完整Co3D及GeoQuery原生训练的官方复现仍有待完成项','官方3DGS完整room30k及39帧评估已完成；VGGT完整Co3D及GeoQuery原生训练仍有待完成项');p.write_text(s,encoding='utf8')
(BASE/'PLAN.zh-CN.md').write_text('''# Baseline 收口执行顺序

最新实测和四维判定见 [报告](closure_20261008/REPORT.zh-CN.md)。原数据、训练和checkpoint保留，当前整体仍为NOT_FROZEN。

1. **VGGT全41类**：37类完成，累计源请求3999482348/4000000000字节，已按上限停止。4→5GB的具体续传方案等待确认；获准后补余4类，CPU独立核查再提交≤30分钟GPU验证。
2. **3DGS原生room30k**：完整训练和39帧评估已完成；PSNR31.640919、SSIM0.920699、LPIPS-VGG0.216855。作者2023参考版本不同，保持差异及数值等价UNVERIFIED。无需提高优先级或重复训练。
3. **GeoQuery原生**：批准的300MB下载及独立安装已完成，预留271.4MB；311原图、原生3/6/9划分、相机/点云/深度CPU接口和实际TRAIN9参考深度通过。首试启动PATH问题已用CPU复现修复，12945480复用现有深度执行3100步有界原生短实验。仅测首次完整生成/后续训练及吞吐，完整60k须据此核算成本，不能冒充论文复现。
4. **适用范围封存**：i3dgs保留公开版本原生room和即时重建标签；论文MixVPR/公开MegaLoc的数值复现程度保持UNVERIFIED。后续调参使用已批准11帧Re10k验证协议，正式测试使用9帧；不按测试分数挑方法、相机模型或阈值。

本次提交时计算账本：4769已耗+600新短实验预留+1800后续VGGT预留=7169/10800 GPU秒；免费debug新任务不增加付费。不得覆盖旧结果或启动104阶段全量重跑。提交预测见对应任务凭据，排队不可保证。

后续新结果必须通过 [内容隔离入口](../../docs/BASELINE_FOUNDATION.zh-CN.md)。
''',encoding='utf8')
write(OUT/'updated_documents.json',{'files':{str(p.relative_to(ROOT)):sha(p) for p in documents},'release_status':'NOT_FROZEN'})
print('Updated evidence, report, machine table and baseline entry documentation; no experimental result altered.')
