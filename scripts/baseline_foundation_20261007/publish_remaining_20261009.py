"""Publish scoped evidence, preserve previous reports, collect small artifacts."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tarfile
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
OUT = BASE / 'remaining_20261009'
sys.path.insert(0, str(ROOT / 'scripts'))
from submit_job import query


def main():
    i3 = read(OUT / 'i3dgs/summary.json')
    gs = read(OUT / 'gs_repeats/comparison.json')
    schedule = read(OUT / 'gs_repeats/schedule_interpretation_v1.json')
    geo = read(OUT / 'geoquery_factorial/gpu/summary.json')
    assert i3['status'] == 'PASS' and schedule['status'] == 'PASS_SCHEDULE_TRIGGERS'
    assert geo['status'] == 'PASS_FIXED_INPUT_FACTORIAL_INTERFACE'
    ids = ['12959286', '12959289', '12959332', '12959334']
    raw = query(['sacct', '-X', '-n', '-P', '-j', ','.join(ids), '--format=JobID,State,Start,End,ElapsedRaw,ExitCode,AllocTRES'])
    jobs = []
    for line in raw.splitlines():
        v = line.split('|')
        if v[0] not in ids: continue
        assert v[1] == 'COMPLETED' and v[5] == '0:0'
        jobs.append(dict(zip(['id', 'state', 'start_beijing', 'end_beijing', 'elapsed_seconds', 'exit', 'resources'], v[:7])))
    assert len(jobs) == 4
    gpu_seconds = sum(int(j['elapsed_seconds']) for j in jobs if 'gres/gpu=' in j['resources'])
    ledger = read(ROOT / 'logs/budget_ledger.json')
    paid = sum(float(j.get('cost_actual_cny') if j.get('cost_actual_cny') is not None else j['cost_reserved_cny']) for j in ledger['jobs'])
    save(OUT / 'accounting.json', {'jobs': jobs, 'raw_sacct': raw, 'new_GPU_seconds': gpu_seconds,
        'prior_validation_GPU_seconds': 8939, 'cumulative_validation_GPU_seconds': 8939 + gpu_seconds,
        'new_paid_CNY': 0., 'project_paid_committed_CNY': round(paid, 2),
        'user_budget_update': '2026-10-09: modest extra money allowed, avoid large daily spending beyond ten-plus CNY.',
        'conservative_daily_target_CNY': 15, 'old_3GPUhour_stop_line_superseded': True,
        'legacy_guard': 'Existing10CNYtotalguard remains conservative. Future paid budget adjustments must enforce daily15CNY. This batch is free.'})
    snapshot = read(BASE / 'closure_20261009/geoquery_complete_v1/foundation_source_snapshot.json')
    checks = [{**v, 'current_sha256': sha(ROOT / v['path'])} for v in snapshot['files']]
    assert all(v['sha256'] == v['current_sha256'] for v in checks)
    table = read(BASE / 'closure_20261009/geoquery_complete_v1/acceptance_table.json')
    table.update(recorded_utc=datetime.now(timezone.utc).isoformat(),
        release_status='TARGETED_VALIDATION_COMPLETE_NOT_UNIVERSAL_BASELINE_CERTIFICATION',
        active_executions=[], budget=read(OUT / 'accounting.json'))
    table['source_preservation'] = 'All49 frozen source/config hashes unchanged; no model/protocol merge or formal rerun.'
    for c in table['components']:
        name = c['component']
        if 'COLMAP' in name:
            c['valid_scope'] += '；新增训练匹配视差/单应性描述；P1/P3各两次原生及一次项目短重复，采样/LR/调度触发一致'
            c['blockers'] += '；增密后原生自身与项目均出现数值分叉，尚未证明项目长训练质量与原生等价'
            c['evidence'] += ['remaining_20261009/colmap_geometry/summary.json', 'remaining_20261009/gs_repeats/comparison.json', 'remaining_20261009/gs_repeats/schedule_interpretation_v1.json']
        if 'i3dgs' in name:
            c['valid_scope'] += '；Re10k两路额外原生100epoch诊断，600/500新增更新、有限loss/保存检查通过；未读取测试RGB或替换旧模型'
            c['blockers'] += '；独立finetune诊断不能计入旧30次更新模型，也未证明收敛'
            c['evidence'] += ['remaining_20261009/i3dgs/summary.json']
            c['minimum_next_step'] = '保留并标明默认即时终态；若需充分优化质量对照，先冻结独立finetune协议及模型/曝光导出规则，再批准选择性重跑。'
        if name == 'GeoQuery项目接口':
            c['valid_scope'] += '；3场景固定首查询5变体组合验证通过，深度替换的变化大于仅后端替换'
            c['blockers'] += '；该15次生成仅证明因素隔离与接口有效，不证明整个闭环等价'
            c['evidence'] += ['remaining_20261009/geoquery_factorial/gpu/summary.json']
    table['components'].append({'component': 'GS长训练原生/项目等价（独立限制）',
        'implementation': 'PASS', 'official_reproduction': 'UNVERIFIED', 'project_adaptation': 'UNVERIFIED', 'comparison_fairness': 'UNVERIFIED',
        'valid_scope': 'PASS限投影、非退化单步、精确恢复、采样/LR/调度；不包含长训练等价。',
        'blockers': '原生重复也有增密数量分叉；两次重复不足以建立等价范围。原生room30k已跑，项目适配层缺同一完整场景配对验证。',
        'evidence': ['remaining_20261009/gs_repeats/comparison.json', 'remaining_20261009/gs_repeats/schedule_interpretation_v1.json', 'gs_supplement_retry/comparison.json'],
        'minimum_next_step': '先准备/核对room原生有效相机、初始化与采样状态，再完整30k。原生实测33.5分钟，单项超过30分钟仍需确认。'})
    table['result_disposition'] = {
        'retain': ['36组content-disjoint-v1项目结果及旧模型，按原协议与实际训练量使用', '官方基准与诊断保留各自版本/输入/深度/指标口径', 'i3dgs默认即时终态保留；100epoch诊断不替换它'],
        'reevaluate_only': ['没有新发现图片指标错误；GS调度比较因函数名不同的误报已CPU修正解释，原文件保留'],
        'must_retrain_confirmed_implementation_error': [],
        'conditional_new_protocol_runs': ['充分优化i3dgs质量对照需独立finetune协议；若改用新位姿/几何，须重建受影响Part3上游，不能混用旧R0'],
        'confirmed_METHOD_FAILURE': [],
        'unverified': ['GS長训练配对等价', 'COLMAP Re10k差异唯一成因与绝对参考几何正确性', 'i3dgs充分优化后的跨方法公平性', 'GeoQuery原生与改编闭环数值等价及作者精确room参照']}
    save(OUT / 'acceptance_table.json', table)
    save(OUT / 'source_preservation.json', {'status': 'PASS', 'files': checks,
        'formal_result_index_sha256': sha(ROOT / 'runs/baseline_v1_evaluation_20261008/index.json')})
    report = """# 剩余 baseline 验证实测结果（2026-10-09晚）

**四项针对性验证已完成；未合并实验代码或改变正式协议。“完成本轮检查”不代表所有 baseline 在所有范围完全等价。**

4个任务均完成：CPU共6秒，GPU共184秒（3.07分钟），新增费用0元。累计验证152.05 GPU分钟，项目累计付费约2.38元。用户已放宽预算，按保守每天15元控制；旧3GPU小时不再作为停止线。详见 accounting.json。

## 首批实测证据

| 项目 | 实测 | 结论和限制 |
| --- | --- | --- |
| i3dgs Re10k full/sparse | 官方100epoch增加600/500次更新，总630/530次；6/5关键帧，全部输入/保存/loss检查通过 | 旧30次终态来自官方默认流程，不是控制器杀掉训练。finetune接口可用，尚不能称收敛或替换旧模型 |
| GS原生重复 | P1/P3原生重复最大loss差0.01458/0.01322；项目相对原生0.02539/0.01906 | 相同初始条件也发生分叉；未放宽原容差，不能凭两次重复证明等价 |
| GS差异定位 | 四组比较均从第21步超过原首步loss容差，第40步点数分叉；采样、LR和增密/重置时刻相同 | 位于首次增密之后。原比较把training/train/train_stage函数名误作调度差异，已单列修正解释及负例测试；真实点数差异保留 |
| GeoQuery | 3场景×5变体共15次生成，固定输入、种子和TRAIN-only参考，接口检查通过 | 仅验证首查询因素对照；深度替换不等价，不能以输出变化判断质量 |
| COLMAP | 原有TRAIN匹配的独立射线夹角/单应性检查，数据库哈希不变 | Re10k视差较弱，但其他场景也如此；不足以唯一解释自标定异常 |

| 场景 | 同设置重复 MAE（0–255） | 仅后端替换 | 仅深度替换 | 后端＋深度 |
| --- | ---: | ---: | ---: | ---: |
"""
    for case in geo['cases']:
        d = case['differences_vs_base']
        report += '| ' + case['scene'] + ' | ' + ' | '.join(f"{d[k]['mean_abs_uint8']:.6f}" for k in ['base_repeat', 'backend_only', 'depth_only', 'backend_and_depth']) + ' |\n'
    report += """
上述MAE衡量生成图的变化，**不是相对于真实图像的质量指标**。坐标/尺度接口通过也不证明参考深度准确。

Re10k射线夹角中位数：原生0.821°、估计参考0.668°；2px单应性内点比例的逐对中位数0.680。Waymo原生夹角更低（0.450°），不能把低视差单独认定为Re10k异常根因。

## 如何使用旧结果

- 保留使用：内容隔离v1的36组项目结果；官方3DGS/VGGT/Ω/GeoQuery运行按各自版本与协议独立报告。
- 只需重新评估：本轮没有新的图片指标错误；仅修正诊断调度标签的比较解释。
- 已证实必须重训：本轮未新增此类实现错误。i3dgs充分优化质量比较属于新协议，须冻结并确认后另跑。
- METHOD_FAILURE：本轮无足以新增确证的项。低分、迟bootstrap、深度敏感性均不自动等于代码错误。
- 未验证：GS长期配对等价、i3dgs充分训练公平性、COLMAP唯一成因、GeoQuery原生与项目完整闭环等价。

创新可建立在已锁定项目协议的整体初始化流程和修复后的C0/C1/C2对照上，但须承认共有后端的长期验证范围，并披露真实/生成监督次数与开销。不得把i3dgs即时终态当充分优化质量上界。四维状态与每项证据路径见 acceptance_table.json。

## 最小下一步

1. GS：先CPU准备同一官方room有效相机、初始化和采样状态的适配对照，再补完整项目后端30k。现有原生实测2008秒，暂估35–50GPU分钟，评估/导出另2–5分钟；按现有A40每小时0.58元约0.34–0.49元（不含另列评估）。单项超过30分钟仍须按原要求确认；目前未提交。不得仅凭最终PSNR接近判为全部正确。
2. i3dgs：保留默认即时协议；若研究目标是充分优化质量，先定义独立finetune协议和模型/曝光保存规则。两个诊断实际101.4秒，不能将这两例外推为所有场景通过。
3. GeoQuery/COLMAP：复用既有接口、坐标与原生证据；进一步因果归因需独立验证数据或受控流程，避免依照测试分数修改策略。

## 复跑入口、版本与文件管理

新增脚本位于 scripts/baseline_foundation_20261007/remaining_*20261009.py。原提交命令保存为 submission_*/command.json，每次北京时间预计窗口保存为 forecast.json。运行入口：

    bash scripts/baseline_foundation_20261007/remaining_20261009.sh prepare
    bash scripts/baseline_foundation_20261007/remaining_20261009.sh gpu
    bash scripts/baseline_foundation_20261007/remaining_extra_20261009.sh cpu
    bash scripts/baseline_foundation_20261007/remaining_extra_20261009.sh gpu

以上命令必须经记录的Slurm入口申请资源；已有输出时脚本会拒绝覆盖。重放需新版本化验证目录和新criteria。GPU运行禁止网络下载。完整checkpoint留在HPC。49个既有源代码/配置哈希未变。

SSD预检曾拒绝提交，随后把一份2.82GB旧传输TAR逐字节核验后保留到HDD的 archives/transfer_20261009/，原路径以软链接保留。首次归档目标发现也在SSD，检查提前停止、未改源文件；第二次核验HDD目标后成功。未删除实验数据。
"""
    with (OUT / 'REPORT.zh-CN.md').open('x', encoding='utf8') as f: f.write(report)
    documents = [BASE / 'REPORT.zh-CN.md', BASE / 'PLAN.zh-CN.md', BASE / 'acceptance_table.json', ROOT / 'docs/BASELINE_FOUNDATION.zh-CN.md']
    for p in documents:
        backup = OUT / 'before_documents' / p.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)
        with backup.open('xb') as f: f.write(p.read_bytes())
    (BASE / 'acceptance_table.json').write_text(json.dumps(table, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    for p in [BASE / 'REPORT.zh-CN.md', BASE / 'PLAN.zh-CN.md', ROOT / 'docs/BASELINE_FOUNDATION.zh-CN.md']:
        relative = '../runs/baseline_foundation_20261007/remaining_20261009/REPORT.zh-CN.md' if p.parent.name == 'docs' else 'remaining_20261009/REPORT.zh-CN.md'
        old = p.read_text(encoding='utf8')
        p.write_text('> **2026-10-09新增实测：** 四项针对性检查已完成，GPU184秒、费用0元。旧3GPU小时额度已放宽。验收范围及剩余验证见[最新报告](' + relative + ')。下文保留此前记录。\n\n' + old, encoding='utf8')
    save(OUT / 'publication.json', {'status': 'PUBLISHED_SCOPED_EVIDENCE',
        'report_sha256': sha(OUT / 'REPORT.zh-CN.md'), 'acceptance_sha256': sha(OUT / 'acceptance_table.json'),
        'updated_documents': {str(p.relative_to(ROOT)): sha(p) for p in documents}, 'old_documents_retained': True})
    paths = [p for p in OUT.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in {'.json', '.jsonl', '.log', '.md', '.png'}]
    paths += [p for p in (ROOT / 'scripts/baseline_foundation_20261007').glob('*20261009.*') if 'remaining' in p.name or 'archive_transfer' in p.name]
    paths += documents
    paths = sorted(set(paths))
    save(OUT / 'collection_manifest.json', {'files': [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths], 'no_models_or_weights_copied': True})
    bundle = ROOT / 'data/staging/remaining_validation_20261009.tar.gz'
    with tarfile.open(bundle, 'x:gz') as tar:
        for p in paths + [OUT / 'collection_manifest.json']:
            tar.add(p, arcname=p.relative_to(ROOT).as_posix(), recursive=False)
    print(json.dumps({'status': 'PUBLISHED', 'GPU_seconds': gpu_seconds, 'new_paid_cny': 0, 'files': len(paths),
        'bundle_bytes': bundle.stat().st_size, 'bundle_sha256': sha(bundle)}))


if __name__ == '__main__': main()
