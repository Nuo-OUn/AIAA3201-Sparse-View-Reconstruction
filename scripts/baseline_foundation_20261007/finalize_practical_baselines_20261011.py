"""Publish a scoped, immutable baseline release from completed validation evidence.

No training, model edits, new scientific protocol, metric recalculation, or new
numeric-equivalence threshold. Official and project evidence remain separate.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
CLOSE = ROOT / 'runs/baseline_practical_closure_20261011'
OUT = CLOSE / 'release_v1'
COUNTS = {'Re10k-1': 9, 'DL3DV-2': 39, 'Waymo-405841': 25}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def need(value, message):
    if not value:
        raise ValueError(message)


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf8', newline='\n') as f:
        if isinstance(value, str):
            f.write(value)
        else:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')


def classify(case):
    """Only the already approved table members may enter this frozen release."""
    path = case['source_case']
    scene = case['scene']
    need(case['coverage']['selected'] == COUNTS[scene] == case['metrics']['frames'], 'Wrong test scope')
    need('lpips_alex' in case['metrics'] and 'lpips_vgg' not in case['metrics'], 'Wrong LPIPS convention')
    need(case['verification'] == 'PASS_EXACT_OLD_MEMBERSHIP_AND_METRICS', 'Missing aggregation check')
    if path.startswith('runs/part1/'):
        method = path.split('/')[3]
        need(method in ['colmap', 'vggt', 'vggt_omega'] and case['iteration'] == 30000, 'Unknown Part1 endpoint')
        return 'Part1_initializer_30000/' + scene, method + '+3DGS', 'Whole initialization pipeline, not pose-only ablation'
    if path.startswith('runs/part2/'):
        need(case['not_a_converged_offline_comparator'] is True, 'i3dgs convergence relabeling prohibited')
        need(case['held_out_exposure_fit'] is False, 'Held-out exposure fitting prohibited')
        need(case['protocol_role'] == 'strict_train_RGB_default_online_endpoint', 'Different i3dgs protocol')
        return 'Part2_online_density/' + scene, 'i3dgs-online-' + case['setting'], 'Default online endpoint; full/sparse input-density comparison'
    if path.startswith('runs/part3/'):
        need('/R0/' in path or '/C0/' in path, 'Legacy mixed-RNG C1/C2 are historical only')
    else:
        need(path.startswith('runs/part3_baseline_v1_candidate/'), 'Unapproved result namespace')
        need('/C1/' in path or '/C2/' in path, 'Unknown repaired branch')
    branch = next((x for x in ['C0', 'C1', 'C2'] if '/' + x + '/' in path), 'R0')
    need(case['iteration'] in [7000, 10000, 13000], 'Unknown closure endpoint')
    return 'Part3_paired_closure/' + scene, branch + '@' + str(case['iteration']), 'R0 shared; compare C0/C1/C2 at the same iteration; R0 is an earlier anchor'


def contract_tests(cases):
    checks = []
    for c in cases:
        classify(c)
    checks.append('36 approved cases classified without dropping or substituting a row')
    example = next(c for c in cases if c['scene'] == 'Re10k-1')
    bad = copy.deepcopy(example); bad['coverage']['selected'] = bad['metrics']['frames'] = 35
    variants = [('reject legacy Re10k35 scope', bad)]
    bad = copy.deepcopy(example); bad['metrics']['lpips_vgg'] = bad['metrics'].pop('lpips_alex')
    variants.append(('reject Alex/VGG relabeling', bad))
    c1 = next(c for c in cases if '/part3_baseline_v1_candidate/' in c['source_case'])
    bad = copy.deepcopy(c1); bad['source_case'] = bad['source_case'].replace('part3_baseline_v1_candidate', 'part3')
    variants.append(('reject superseded mixed-RNG C1/C2', bad))
    online = next(c for c in cases if '/part2/' in c['source_case'])
    bad = copy.deepcopy(online); bad['not_a_converged_offline_comparator'] = False
    variants.append(('reject online endpoint promoted to converged quality', bad))
    bad = copy.deepcopy(online); bad['held_out_exposure_fit'] = True
    variants.append(('reject held-out exposure fitting', bad))
    for label, case in variants:
        try:
            classify(case)
        except ValueError:
            checks.append(label)
        else:
            raise AssertionError(label)
    return checks


def publish():
    need(not OUT.exists(), 'Release is immutable; use verify for an existing release')
    evidence = {}

    def bind(p, expected=None):
        p = Path(p)
        digest = sha(p)
        if expected:
            need(digest == expected, 'Evidence drift: ' + str(p))
        evidence[rel(p)] = {'sha256': digest, 'bytes': p.stat().st_size}
        return read(p) if p.suffix == '.json' else None

    for folder in [CLOSE / 'results', CLOSE / 'integrity_retry_v2/integrity']:
        receipt = bind(folder / 'completed.json')
        need(receipt['status'] == 'PASS_CPU_CLOSURE_CHECKS', 'A closure job did not pass')
        bind(folder / 'files.json', receipt['file_manifest_sha256'])
    integrity = read(CLOSE / 'integrity_retry_v2/integrity/completed.json')
    snapshot = CLOSE / 'integrity_retry_v2/integrity/source_snapshot.tar.gz'
    bind(snapshot, integrity['detail']['source_snapshot_sha256'])
    nested = bind(CLOSE / 'integrity_retry_v2/nested_vendor_inspection.json')
    need(nested['status'] == 'PASS_RECURSIVE_GS_SUBMODULE_CONTENT', 'Unresolved nested source changes')
    suites = []
    for p in sorted((CLOSE / 'integrity_retry_v2/integrity/tests').glob('*.json')):
        d = bind(p); need(d['returncode'] == 0, 'Regression failed')
        counts = re.findall(r'Ran (\d+) tests?', d['stderr'])
        count = int(counts[0]) if counts else json.loads(d['stdout'])['count']
        suites.append({'name': p.stem, 'count': count, 'evidence': rel(p)})
    need(len(suites) == 10, 'Missing regression suite')

    inputs = bind(CLOSE / 'results/index.json')
    old = bind(ROOT / 'runs/baseline_v1_evaluation_20261008/index.json')
    need(len(inputs['cases']) == 36, 'Need all36 cases')
    need([r['source_case'] for r in inputs['cases']] == [r['source_case'] for r in old['cases']], 'Case set/order changed')
    tests = contract_tests(inputs['cases'])
    cases, groups = [], {}
    for c, old_case in zip(inputs['cases'], old['cases']):
        verified = bind(ROOT / c['verified_summary_path'])
        frame_path = (ROOT / c['verified_summary_path']).with_name('per_frame.json')
        bind(frame_path, verified['per_frame_sha256'])
        need(c['metrics'] == old_case['metrics'] == verified['metrics'], 'Unapproved metric replacement')
        group, display, warning = classify(c)
        item = {**c, 'comparison_group': group, 'display_name': display, 'comparison_scope': warning,
                'evaluation_summary_sha256': sha(ROOT / c['verified_summary_path'])}
        if '/part2/Re10k-1/' in c['source_case']:
            item['actual_Gaussian_updates'] = 30
            item['claim_limits'] = ['Late bootstrap; input209/10 frames is not retained6/5 keyframes', 'Not fully optimized', 'Additional100epoch diagnostic is a separate validation experiment']
        cases.append(item)
        groups.setdefault(group, []).append(item)
    need(sorted(len(g) for g in groups.values()) == [2, 2, 2, 3, 3, 3, 7, 7, 7], 'Missing comparison member')

    refs = {
        'metrics': ['official_native_metrics/comparison.json', '../validation_stage01_20261007/stage1_metrics/vgg_v1/summary.json'],
        'gs': ['followthrough_20261009/debug_closeout_20261010/results.json', 'followthrough_20261009/room_outlier_closeout_20261011/results.json', 'followthrough_20261009/gs_room/short_comparison.json', 'followthrough_20261009/review/gs_room_rotation_review_20261009.json'],
        'colmap': ['colmap/summary.json', 'colmap/raw_reference/summary.json', 'closure_20261008/colmap_pairs/interpretation_v1.json'],
        'vggt': ['neural/vggt/summary.json', 'neural_full_replay/replay/summary.json', 'closure_20261009/vggt_full_acceptance.json'],
        'omega': ['neural/vggt_omega/summary.json', 'official_omega_sintel_native_v2/full/summary.json', 'closure_20261008/omega_protocol_resolution.json'],
        'i3dgs': ['i3dgs_trace_audit.json', 'i3dgs_official_room/independent_acceptance.json', 'followthrough_20261009/i3dgs/gpu_summary.json', 'followthrough_20261009/i3dgs/interpretation.json'],
        'geoquery': ['geoquery/verdict.json', 'closure_20261009/geoquery_full_acceptance_v1/receipt.json', 'remaining_20261009/acceptance_table.json'],
        'fusion': ['selective_rerun/postrun_v3/summary.json', 'fusion/adam_corrected_v1/summary.json', 'fusion/repeat_v1/summary.json'],
    }
    normalized = {}
    for kind, paths in refs.items():
        normalized[kind] = []
        for relative in paths:
            p = Path(BASE / relative)
            # Normalize lexical .. without resolving the HPC SSD symlinks.
            import os
            p = Path(os.path.abspath(p))
            bind(p)
            normalized[kind].append(rel(p))
    gs = read(BASE / refs['gs'][0])
    room = read(BASE / refs['gs'][1])
    need(not room['required_reevaluation_from_new_findings'] and not room['required_retraining_from_new_findings'], 'Unresolved GS repair')
    vggt = read(BASE / refs['vggt'][-1])
    omega = read(BASE / refs['omega'][1])
    need(vggt['coverage']['categories'] == 41 and omega['execution_integrity'] == 'PASS', 'Incomplete official reference execution')
    repaired = read(BASE / refs['fusion'][0])
    need(repaired['status'] == 'PASS_SCOPED_SELECTIVE_REPAIR_ACCEPTANCE', 'Unaccepted C1/C2 repair')

    def component(name, scope, limitations, ev, official='UNVERIFIED', applicable=True):
        return {'method_or_component': name, 'implementation': 'PASS' if applicable else 'N/A',
                'official_reproduction': official, 'project_adaptation': 'PASS' if applicable else 'N/A',
                'comparison_fairness': 'PASS' if applicable else 'N/A',
                'practical_readiness': 'READY_WITH_DECLARED_SCOPE' if applicable else 'N/A',
                'valid_scope': scope, 'limitations': limitations, 'blocking_issues_in_scope': [],
                'evidence_paths': ev, 'minimum_next_step': '冻结使用；改变输入/协议或提出更强结论时另行验证' if applicable else '无部署任务'}
    rows = [
        component('共享3DGS后端', '锁定官方代码的项目适配；room完整30k及已测项目设置', '原生31.640919与项目31.506592dB；已定位单视角伪影，原分数保留。严格rotation数值FAIL及训练统计等价UNVERIFIED保留；不再作为实用基线阻塞。', normalized['gs']),
        component('COLMAP+3DGS', 'Part1三场景、同后端30k、整体初始化流程比较', 'Re10k7.63219dB是保留的实际低分；原生注册/投影/导出/训练对齐通过。低视差支持困难场景解释，但没有唯一因果证明。', normalized['colmap'] + normalized['gs']),
        component('VGGT+3DGS', 'Part1三场景；crop/global50/250k点上限的已声明初始化适配', '已完成官方41类399序列quick无BA验证；AUC差-0.238至+0.721个百分点。官方严格数值等价仍未声明。', normalized['vggt'] + normalized['gs']),
        component('VGGT-Ω+3DGS', '官方416 Reproduction权重的Part1项目适配', '官方修复后Sintel入口max_size512已完成16场景；416文档差异有作者解释。AUC3差-0.5、AUC30差-1.937个百分点；不声称精确论文等价。', normalized['omega'] + normalized['gs']),
        component('i3dgs-online（full/sparse）', '相同原生默认即时流程下的输入密度比较；严格train-RGB协议', 'Re10k各30次GS更新，不能称充分收敛或与30k离线训练混排质量优劣。full209/sparse10输入、保留6/5关键帧。共同帧不足时ATE为N/A；无真实几何时完整性仅能作代理/定性结论。', normalized['i3dgs']),
        component('GeoQuery项目适配版', 'train-only参考、当前GS深度、两轮生成回灌的已声明流程', '官方推理接口与60k原生执行有证据；作者父模型/MVSFormer++深度/精确room参照缺失。不能将项目流程称为完整原论文等价复现。', normalized['geoquery']),
        component('C0/C1/C2配对对照', '3场景seed2026、共享R0和R1生成图、独立pseudo RNG、两轮更新', '只使用已修复C1/C2与已校验C0；同轮同训练步数比较。后续生成允许随各自模型变化；单种子不证明显著性，C2优于C1不是验收条件。', normalized['fusion'], official='N/A'),
        component('指标、相机与内容隔离', '已检查相机/指标路径与固定测试9/39/25、验证11/38/25', '项目表为float RGB的LPIPS-Alex；官方PNG/LPIPS-VGG或raw01诊断另列。场景已查看过，不能称新盲测。', normalized['metrics'] + normalized['gs'], official='PASS'),
        component('HI-SLAM2 / S3PO-GS', '未实际运行；作业Part2选Option A即可', '不列成已验证或已部署baseline。', [], official='N/A', applicable=False),
    ]
    source_plan = read(CLOSE / 'integrity_retry_v2/plan.json')
    scientific_source = {p: d for p, d in source_plan['source_sha256'].items()
                         if p.startswith('p4/') or p in ['configs/part1.json', 'configs/part2.json', 'configs/part3.json', 'configs/vendor-lock.json', 'configs/later_assets.lock.json'] or p.startswith('configs/evaluation_protocols/')}
    for p, digest in scientific_source.items():
        need(sha(ROOT / p) == digest, 'Production source drift since CPU check: ' + p)
    for p in [ROOT / 'configs/evaluation_protocols/content_disjoint_v1.json', ROOT / 'configs/evaluation_protocols/content_disjoint_validation_v1.json', CLOSE / 'batch_accounting.json', Path(__file__)]:
        bind(p)
    result = {'status': 'READY_FOR_DECLARED_PROJECT_COMPARISONS', 'version': 'baseline-practical-v1-20261011',
              'published_beijing': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'acceptance_basis': 'User2026-10-11 practical reliability amendment; exact original/bitwise equality not required. Historical strict tests and official numeric-equivalence UNVERIFIED retained.',
              'official_reproduction_column': 'Retains strict official-reproduction claims; complete benchmark executions and measured deltas are disclosed separately. UNVERIFIED here does not mean a discovered implementation fault.',
              'comparison_fairness_column': 'PASS only for explicitly declared within-group question; no cross-protocol total ranking.',
              'components': rows, 'blocking_repairs': [], 'mandatory_new_GPU_experiments': [],
              'disposition': {'retain': 'All36 approved content-disjoint project groups, native benchmark evidence and failure cases',
                  'historical_only': ['LegacyRe10k35-test/35-validation metrics', 'Old mixed-RNG C1/C2 results', 'Diagnostic point-deletion renders'],
                  'reevaluate_now': [], 'retrain_now': [],
                  'confirmed_general_METHOD_FAILURE': [],
                  'observed_failure_cases': ['NativeCOLMAP initialization has very poor Re10k rendering/pose agreement', 'room checkpoint has a confirmed view-dependent Gaussian artifact', 'i3dgs Re10k late bootstrap leaves30updates at default EOF'],
                  'not_claimed': ['Universal correctness', 'Statistical identity with papers', 'Fully optimized i3dgs comparison', 'GeoQuery exact author-pipeline equivalence', 'Fresh blind test or multi-seed significance']},
              'regression': {'existing_suite_count': len(suites), 'existing_assertion_or_test_count': sum(s['count'] for s in suites), 'release_contract_checks': tests},
              'new_compute_this_publication': {'GPU_seconds': 0, 'new_CNY': 0, 'new_jobs': 0},
              'preceding_CPU_batch_seconds': 49, 'scientific_source_sha256': scientific_source,
              'source_snapshot': rel(snapshot), 'source_snapshot_sha256': sha(snapshot),
              'protocols_changed': False, 'old_results_changed': False}
    write(OUT / 'acceptance_table.json', result)
    write(OUT / 'result_registry.json', {'version': result['version'], 'cases': cases,
                                       'comparison_groups': {k: [c['source_case'] for c in v] for k, v in groups.items()},
                                       'cross_group_ranking_allowed': False})
    write(OUT / 'regression.json', {'status': 'PASS', 'tests': tests, 'upstream_suites': suites})

    text = ['# Baseline 实用验收与冻结', '',
            '**当前实际使用的baseline已完成适用范围内的验收，可以作为后续创新的固定基础。没有待修复的已证实实现错误，也没有本轮必须追加的GPU验证。** 这是项目协议下的验收，不是宣称每篇论文均已精确复现。', '',
            '本次只完成证据整合、结果分组和版本冻结；没有训练、挑选更高分模型、合并训练补丁或改变科学协议。', '',
            '| 方法/组件 | 实现 | 官方复现 | 项目适配 | 比较公平性 | 有效范围及限制 |',
            '|---|---|---|---|---|---|']
    for row in rows:
        text.append('| ' + ' | '.join([row['method_or_component'], row['implementation'], row['official_reproduction'], row['project_adaptation'], row['comparison_fairness'], row['valid_scope'] + '；' + row['limitations']]) + ' |')
    text += ['', '官方复现列保留严格口径下的UNVERIFIED，没有事后设一个dB阈值把旧失败改为通过。完整官方执行与实际差值已经补齐到当前可取得的范围；按用户更新后的实用标准，不再为逐位相等或缺失作者私有产物无限追加实验。公平性PASS只针对本行声明的问题。', '',
             '## 已取得的关键证据', '',
             f'- GS room完整30k：原生PSNR {gs["official_native"]["PSNR"]:.6f}，项目{gs["project_adapter_debug"]["PSNR"]:.6f}。checkpoint/PLY一致、39帧原图回放、311相机/渲染差异定位完成。单帧遮挡保留，不按测试图删点。',
             '- VGGT：41类399序列3990帧17955对，官方quick无BA；AUC3/5/15/30差值分别+0.721/+0.482/−0.109/−0.238个百分点。',
             '- Ω：416 Reproduction权重、16个Sintel场景的修复后原生入口；AUC3=35.0%、AUC30=71.463%、AbsRel=0.09146、δ1.25=90.303%。',
             '- i3dgs：原生room参照、项目四种受控回放、六个已运行设置及Re10k额外优化诊断均有证据；旧默认30步结果未被诊断结果偷换。',
             '- GeoQuery：原生接口、独立因素对照、60k流程及30轮1170张生成的来源核对完成；项目C0/C1/C2配对修复已通过36动作、12训练阶段检查。',
             f'- 最后两组CPU复核：36组结果均与旧批准表逐帧/均值一致，2181份配对修复证据未变；10组共{sum(s["count"] for s in suites)}项现有测试/检查及6项发布防误用检查通过。原Git异常来自编译/Python缓存，递归源码内容一致。', '',
             '## 后续创新直接使用', '',
             '1. Part1仅在相同场景内比较三条整体初始化流程；不能把点云密度等差异全部归因于位姿。',
             '2. Part2使用i3dgs-online名称；full/sparse比较回答输入密度与即时建图表现，不代表等算力或充分收敛的离线质量。ATE只报告有效帧及覆盖率；没有真实几何时代理完整性指标必须明示。',
             '3. Part3使用已验收的R0/C0与`runs/part3_baseline_v1_candidate`中的C1/C2；固定seed2026作开发基线，同轮同迭代比较。创新试验另开输出目录，保留模型父子关系、真实/生成采样次数和生成成本。',
             '4. 测试仍走`python -m p4.baseline_results --source <已保存test评估> --output <新目录>`；调参走`p4.validation_results`。不得用旧Re10k35帧汇总，或混用Alex/VGG、float/PNG。',
             '5. 科学源码/配置哈希和源代码快照已冻结在`acceptance_table.json`。新增方法可以修改自己的实现，必须使用新版本及命名空间，不覆盖这里的baseline。', '',
             '## 旧结果处置与剩余边界', '',
             '- **保留使用：** 36组内容隔离后的项目结果，完整官方参照与所有低分/失败案例。',
             '- **只需重评：** 无新增项；已批准的Re10k9测试修正早已完成。',
             '- **必须重训：** 无新增项；C1/C2此前的真实抽样混杂已修复并重跑。',
             '- **方法失败：** 保留COLMAP Re10k的实际失败表现、room模型伪影和i3dgs晚bootstrap；没有证据将某个案例升级为方法普遍无效，也不把分数低自动判成实现错误。',
             '- **仍未承诺：** 论文/版本之间统计等价、充分优化i3dgs跨方法质量公平、GeoQuery作者原始整条流程等价、全新数据或多种子结论。这些是另一个实验问题，不是当前固定基线尚未完成的修复任务。',
             '- HI-SLAM2/S3PO-GS未运行，按作业Part2的Option A/B选择规则为N/A。本验收不等于整份作业的报告、额外数据和演示视频已经完成。', '',
             '证据与逐项适用范围：[机器验收表](acceptance_table.json)；36组分组结果：[结果表](RESULTS.zh-CN.md)与[机器索引](result_registry.json)；全部引用文件：[证据哈希](evidence_manifest.json)。', '',
             '复核命令：`python -B scripts/baseline_foundation_20261007/finalize_practical_baselines_20261011.py verify`。它检查发布证据和科学源码是否漂移；旧GPU/CPU验证命令保留于各证据的原始目录。', '']
    write(OUT / 'REPORT.zh-CN.md', '\n'.join(text))
    table = ['# 冻结项目结果（按比较问题分组）', '',
             '所有行均来自已通过`p4.baseline_results`的保存结果。PSNR/SSIM/LPIPS-Alex为float RGB指标；按图像算术平均。下列组不组成跨协议总排名，官方benchmark数字另见验收报告。', '']
    for group, entries in groups.items():
        table += ['## ' + group, '', entries[0]['comparison_scope'], '', '| 方法/阶段 | 测试图数 | PSNR dB ↑ | SSIM ↑ | LPIPS-Alex ↓ |', '|---|---:|---:|---:|---:|']
        for c in entries:
            m = c['metrics']
            table.append(f'| {c["display_name"]} | {m["frames"]} | {m["psnr_db"]:.6f} | {m["ssim"]:.6f} | {m["lpips_alex"]:.6f} |')
        if group.startswith('Part2'):
            table += ['', '默认即时终态；输入数量不等于最终关键帧数。Re10k两个模型各仅30次GS更新，不作为充分收敛质量基线。']
        table.append('')
    write(OUT / 'RESULTS.zh-CN.md', '\n'.join(table))
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            evidence[rel(p)] = {'sha256': sha(p), 'bytes': p.stat().st_size}
    write(OUT / 'evidence_manifest.json', {'files': evidence, 'scope': 'Publication/receipt binding; large inputs rehashed in completed CPU jobs12967757/12967764', 'GPU_seconds': 0})
    print(json.dumps({'status': result['status'], 'cases': len(cases), 'groups': len(groups), 'existing_checks': sum(s['count'] for s in suites), 'release_tests': len(tests), 'path': str(OUT)}, ensure_ascii=False))


def verify():
    manifest = read(OUT / 'evidence_manifest.json')
    for p, expected in manifest['files'].items():
        need(sha(ROOT / p) == expected['sha256'], 'Published evidence drift: ' + p)
    release = read(OUT / 'acceptance_table.json')
    for p, digest in release['scientific_source_sha256'].items():
        need(sha(ROOT / p) == digest, 'Baseline scientific source drift: ' + p)
    cases = read(OUT / 'result_registry.json')['cases']
    tests = contract_tests(cases)
    print(json.dumps({'status': 'PASS_RELEASE_EVIDENCE_AND_SCIENTIFIC_SOURCE', 'evidence_files': len(manifest['files']), 'source_files': len(release['scientific_source_sha256']), 'cases': len(cases), 'contract_checks': len(tests)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['publish', 'verify'])
    args = parser.parse_args()
    publish() if args.mode == 'publish' else verify()
