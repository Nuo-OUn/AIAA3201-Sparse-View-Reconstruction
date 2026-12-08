"""Recheck saved room evidence and write a scoped, non-formal validation report."""
from pathlib import Path
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/baseline_foundation_20261007/followthrough_20261009/debug_closeout_20261010'
EVIDENCE = OUT / 'evidence'
BASE = EVIDENCE / 'runs/baseline_foundation_20261007'
NEW = BASE / 'followthrough_20261009/gs_room_debug_v1'
OLD = BASE / 'official_gs_room'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, value):
    path = OUT / name
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == data, 'Preserve existing report; differing evidence requires a new version'
    else:
        path.write_bytes(data)

def main():
    manifest = read(OUT / 'import_manifest.json')
    for item in manifest['files']:
        assert sha(EVIDENCE / item['path']) == item['sha256'], item['path']
    plan, done, ev = [read(NEW / p) for p in ('criteria.json', 'completed.json', 'evaluation/completed.json')]
    assert ev['criteria_sha256'] == sha(NEW / 'criteria.json')
    assert ev['training_receipt_sha256'] == sha(NEW / 'completed.json')
    assert done['completed_iteration'] == 30000
    rows = read(NEW / 'full_trace.json')['rows']
    assert [r['iteration'] for r in rows] == list(range(1, 30001))
    assert all(math.isfinite(r['loss']) and math.isfinite(r['l1']) for r in rows)
    trace = read(NEW / 'full_trace.json')
    for method, key in [('densify_and_prune', 'densification_steps'), ('reset_opacity', 'opacity_reset_steps')]:
        assert [r['iteration'] for r in trace['events'] if r['method'] == method] == plan['full_acceptance'][key]
    first = read(NEW / 'segments/0001/boundary_audit.json')
    entry = read(NEW / 'segments/0002/entry_state.json')
    assert entry['iteration_next'] == 17166 and entry['state'] == first['checkpoint']['state']
    assert [(r['iterations_start_exclusive'], r['completed_iteration']) for r in done['segments']] == [(0, 17165), (17165, 30000)]
    names = plan['full_acceptance']['native_PNG_names']
    frames = read(NEW / 'evaluation/frames.json')
    assert len(names) == len(frames) == 39 and [r['native_png'] for r in frames] == names
    assert [r['source_image'] for r in frames] == plan['test_names']
    assert all(r['GT_pixels_exact'] and r['shape'] == [1038, 1557, 3] for r in frames)
    assert sha(NEW / 'evaluation/frames.json') == ev['frames_sha256']
    contexts = [('official', OLD / 'full/model', read(OLD / 'metrics/completed.json')),
                ('project', NEW / 'evaluation/model', ev)]
    values, means, aggregates = {}, {}, {}
    for role, folder, receipt in contexts:
        for file, key in [('results.json', 'results_sha256'), ('per_view.json', 'per_view_sha256')]:
            assert sha(folder / file) == receipt[key]
        values[role] = read(folder / 'per_view.json')['ours_30000']
        means[role] = read(folder / 'results.json')['ours_30000']
        aggregates[role] = {}
        for metric in ('PSNR', 'SSIM', 'LPIPS'):
            assert set(values[role][metric]) == set(names)
            vals = [values[role][metric][n] for n in names]
            assert all(math.isfinite(v) for v in vals)
            delta = means[role][metric] - statistics.mean(vals)
            assert abs(delta) <= plan['full_acceptance']['metric_mean_absolute_tolerance']
            aggregates[role][metric] = {'mean': statistics.mean(vals), 'saved_mean_difference': delta}
    paired = [{'native_png': name, 'source_image': frame['source_image'],
               **{m: {'official': values['official'][m][name], 'project': values['project'][m][name],
                       'project_minus_official': values['project'][m][name] - values['official'][m][name]}
                  for m in ('PSNR', 'SSIM', 'LPIPS')}} for name, frame in zip(names, frames)]
    save('paired_per_frame.json', paired)
    diff = {m: means['project'][m] - means['official'][m] for m in means['project']}
    summary = {'scope': 'Official-reproduction room/seed0 verification only; not a formal project baseline table',
        'completed_beijing': '2026-10-10T18:45:31+08:00', 'iterations': 30000, 'frames': 39,
        'official_native': means['official'], 'project_adapter_debug': means['project'],
        'project_minus_official': diff, 'independent_aggregation': aggregates,
        'metric_convention': ev['metric_convention'], 'training_continuity_and_evaluation': 'PASS',
        'implementation_overall': 'UNVERIFIED; local recovery/schedule/evaluation checks PASS',
        'official_endpoint_equivalence': 'UNVERIFIED', 'project_adaptation': 'PASS within this fixed input/execution scope',
        'comparison_fairness': 'PASS only for these two locked room runs; no strict project-protocol inference',
        'prior_strict_rotation_numeric_check': 'FAIL retained; official repeat also diverged, so this is not proof of a project-only implementation bug',
        'outlier': read(OUT / 'outlier_00013.json'),
        'worst_PSNR_delta_frame': min(paired, key=lambda r: r['PSNR']['project_minus_official']),
        'PSNR_delta_median': statistics.median(r['PSNR']['project_minus_official'] for r in paired),
        'paid_CNY_this_batch': 0, 'GPU_seconds_full_training': 1217 + 964,
        'GPU_seconds_probe_and_evaluation': 118 + 164,
        'old_results': 'Preserve all results as scoped evidence; formal project tables unchanged',
        'reevaluation': 'No metric error proven; re-aggregation alone cannot remove the visible frame artifact',
        'must_retrain': 'UNVERIFIED; do not retrain before root cause or a predeclared variance test',
        'method_failure': 'UNVERIFIED',
        'minimum_next_step': 'Locate Gaussians producing DSCF4771 lower-right occlusion and compare pinned rendering paths on saved checkpoints; preserve original metrics and no test-driven filtering.'}
    save('results.json', summary)
    report = f'''# Room 30k 接续验证结果（2026-10-10）

训练与原生39帧评估已完成，18:45:31控制器正常结束，本批费用0元。两段训练共36分21秒；加恢复探针和评估共41分03秒GPU分配，不含排队/断连间隔及CPU控制器。

| 指标 | 锁定官方代码原生复现 | 本次项目适配器 | 差值（本次−官方） |
| --- | ---: | ---: | ---: |
| PSNR ↑ | {means['official']['PSNR']:.6f} | {means['project']['PSNR']:.6f} | {diff['PSNR']:+.6f} |
| SSIM ↑ | {means['official']['SSIM']:.6f} | {means['project']['SSIM']:.6f} | {diff['SSIM']:+.6f} |
| LPIPS-VGG ↓ | {means['official']['LPIPS']:.6f} | {means['project']['LPIPS']:.6f} | {diff['LPIPS']:+.6f} |

这里是room官方复现协议的验证对照，LPIPS为锁定官方RGB[0,1]口径；不是论文原表，也不是项目三场景正式结果表。原生完整训练参照与本次均为固定seed0，同一初始化与调度。参考使用官方完整SfM来源，不能据此宣称严格项目输入隔离比较通过。

已通过：0→17165→30000连续性；恢复参数、Adam、密度统计、四种RNG与相机队列；30000行完整有限值记录；官方相机采样与LR核验；144次增密、4次opacity reset；39帧名/原图/GT像素核验；证据哈希链；独立逐帧聚合（事前容差1e-5）。

**仍有异常：00013.png / DSCF4771.JPG 的PSNR从32.3477降到26.6791，差−5.6686dB。** 该帧两套GT PNG哈希相同，独立float64 RGB PSNR复算也确认差值。本次右下方存在额外半透明遮挡；新增正平方误差的92.39%位于右下四分区。这是实际图像差异，不能用平均仅差0.1343dB掩盖。没有遮罩/删帧/替换正式分数。

| 判定维度 | 状态与有效范围 |
| --- | --- |
| 实现正确性整体 | UNVERIFIED；上述局部恢复、调度和评估检查PASS，异常根因尚未证明 |
| 官方数值复现等价 | UNVERIFIED；没有事后规定分数容差 |
| 项目适配 | PASS限本room固定输入、完整训练执行和评估路径 |
| 比较公平性 | PASS限这两个锁定room运行；不能推广为项目严格协议或全部baseline |

此前严格rotation更新数值检查FAIL继续保留；官方重复运行也存在该敏感性，故不能仅凭此判定项目实现错误。完整数值等价及遮挡的形成原因仍未验证。

旧结果和本次产物均保留。本帧没有证实指标错误，重算汇总不会解决可见遮挡；尚未证实需要重训，也不标记METHOD_FAILURE。最小下一步是利用保存的checkpoint定位异常Gaussian并核对同checkpoint渲染路径；不依据测试分数删点或调整主协议。

证据：[机器结果](results.json)、[39帧差值](paired_per_frame.json)、[单帧误差定位](outlier_00013.json)、[导入哈希清单](import_manifest.json)。图片：[官方渲染](images/official_00013.png)、[本次渲染](images/project_00013.png)、[参考图](images/gt_00013.png)。

复核命令：`python -B scripts/baseline_foundation_20261007/summarize_gs_debug_closeout_20261010.py`。该命令读取已冻结的原始JSON证据，不调用训练/渲染或修改任何旧结果。
'''
    path = OUT / 'REPORT.zh-CN.md'
    data = report.encode()
    if path.exists(): assert path.read_bytes() == data
    else: path.write_bytes(data)
    print(json.dumps({'status': 'SCOPED_EXECUTION_PASS_WITH_UNRESOLVED_IMAGE_OUTLIER', 'means': means,
                      'differences': diff, 'report': str(path)}, ensure_ascii=False))

if __name__ == '__main__':
    main()
