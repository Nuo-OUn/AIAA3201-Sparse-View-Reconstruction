"""Read completed i3dgs diagnostic evidence; write an isolated interpretation.

Uses SSH only for read-only JSON evidence. No scheduler, training, downloads,
source/model mutation, formal publication, or checkpoint selection.
"""
import json
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i3dgs_followthrough_20261009 as run

REMOTE_READER = r'''
import json,pathlib,hashlib
p=pathlib.Path('/hpc2hdd/home/hyan904/project/Project_4/runs/baseline_foundation_20261007/followthrough_20261009/i3dgs')
h=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
res={'source_gpu_summary_sha256':h(p/'gpu_summary.json'),'models':[],'changes_10_to_100':[]}
for case in ['re10k_full_strict','re10k_sparse_strict']:
    saved={}
    for ep in [0,1,10,100]:
        d=p/case/('epoch_'+str(ep))
        checks=json.loads((d/'reload_checks.json').read_text())
        rows=json.loads((d/'diagnostic_validation/per_frame.json').read_text())
        saved[ep]={r['image_name']:r for r in rows}
        res['models'].append({'case':case,'epoch':ep,
            'reload_checks_sha256':h(d/'reload_checks.json'),
            'per_frame_sha256':h(d/'diagnostic_validation/per_frame.json'),
            'loaded_pose_max_abs':max(r['pose_max_abs'] for r in checks),
            'restored_matrix_max_abs':max(r['restored_max_abs'] for r in checks),
            'independent_RGB_max_abs':max(r['independent_RGB_max_abs'] for r in checks if r['independent_RGB_max_abs'] is not None),
            'reload_identity_vs_recorded_max_abs':max(r['reload_identity_vs_recorded_max_abs'] for r in checks),
            'evaluated_frames':len(rows)})
    delta={k:[saved[100][n][k]-saved[10][n][k] for n in saved[10]] for k in ['psnr_db','ssim','lpips_alex']}
    res['changes_10_to_100'].append({'case':case,'deltas':{k:{'mean':sum(v)/len(v),'min':min(v),'max':max(v),
        'worse_frames':sum(x<0 if k!='lpips_alex' else x>0 for x in v),'total_frames':len(v)} for k,v in delta.items()}})
print(json.dumps(res))
'''


def main():
    summary = run.read(run.OUT / 'gpu_summary.json')
    if summary['status'] != 'PASS_SCOPED_RELOAD_AND_VALIDATION' or summary['diagnostic'] is not True:
        raise ValueError('Completed scoped diagnostic required')
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               'hyan904@hpc2login.hpc.hkust-gz.edu.cn', 'python3', '-']
    evidence = json.loads(subprocess.check_output(command, input=REMOTE_READER, text=True, timeout=35))
    if evidence['source_gpu_summary_sha256'] != run.sha256(run.OUT / 'gpu_summary.json'):
        raise ValueError('Remote and local GPU summary differ')
    rows = []
    for model in summary['models']:
        case, epoch = model['case'], model['epoch']
        sample = next(r for r in evidence['models'] if (r['case'], r['epoch']) == (case, epoch))
        if sample['per_frame_sha256'] != model['per_frame_sha256'] or sample['evaluated_frames'] != 11:
            raise ValueError('Per-frame evidence does not bind to summary')
        if any(sample[key] != 0 for key in ('loaded_pose_max_abs', 'restored_matrix_max_abs', 'independent_RGB_max_abs')):
            raise ValueError('Reload evidence changed; manually reassess interpretation')
        rows.append({'case': case, 'epoch': epoch, 'actual_Gaussian_updates': model['actual_Gaussian_updates'],
            'validation_frames': 11, 'PSNR_dB_float': model['metrics']['psnr_db'],
            'SSIM_3DGS': model['metrics']['ssim'], 'LPIPS_Alex_normalized': model['metrics']['lpips_alex'],
            'own_retained_train_rotation_mean_deg': model['pose_metrics']['rotation_mean_deg'],
            'own_retained_train_ATE_reference_units': model['pose_metrics']['ate_rmse'],
            'input_frames': model['pose_metrics']['attempted_frames'], 'retained_frames': model['pose_metrics']['common_frames'],
            'training_fit_names': model['alignment']['fit_image_names'],
            'scope': 'Re10k-1 approved validation11 only; strict train-only native snapshots, raw exposure, training-only Sim3, diagnostic not formal baseline',
            'evidence_path': str(run.OUT.relative_to(run.ROOT) / case / f'epoch_{epoch}' / 'diagnostic_validation/summary.json'),
            'per_frame_sha256': model['per_frame_sha256']})
    if [(r['case'], r['epoch']) for r in rows] != [(case, e) for case in run.CASES for e in run.EPOCHS]:
        raise ValueError('All predeclared models must be retained')
    deltas = []
    for case in run.CASES:
        by_epoch = {r['epoch']: r for r in rows if r['case'] == case}
        first, final = by_epoch[0], by_epoch[100]
        deltas.append({'case': case, 'from_epoch': 0, 'to_epoch': 100,
            'PSNR_dB': final['PSNR_dB_float']-first['PSNR_dB_float'],
            'SSIM': final['SSIM_3DGS']-first['SSIM_3DGS'],
            'LPIPS_Alex': final['LPIPS_Alex_normalized']-first['LPIPS_Alex_normalized']})
    result = {'status': 'SCOPED_VALIDATION_COMPLETE_FORMAL_PROTOCOL_UNCHANGED',
        'source_sha256': {'gpu_summary.json': run.sha256(run.OUT / 'gpu_summary.json'),
                          'cpu_audit.json': run.sha256(run.OUT / 'cpu_audit.json'),
                          'readonly_camera_followup.json': run.sha256(run.OUT / 'readonly_camera_followup.json')},
        'analysis_script_sha256': run.sha256(Path(__file__)), 'command': 'python -B scripts/baseline_foundation_20261007/i3dgs_followthrough_20261009_interpret.py',
        'gpu_worker_seconds': summary['wall_seconds'], 'rows': rows, 'change_0_to_100': deltas,
        'reload_and_per_frame_evidence': evidence,
        'dimensions': {'implementation': {'status': 'PASS', 'scope': '8 checkpoint reloads, pose metadata, per-save exposure restoration, finite raw validation renders, exact11 validation membership; no claim covering all i3dgs'},
            'official_reproduction': {'status': 'UNVERIFIED', 'reason': 'This is project Re10k data, no official benchmark target number; native test_hold and metrics differ.'},
            'project_adaptation': {'status': 'PASS', 'scope': 'This diagnostic validation adapter preserves frozen model/inputs and uses training-only alignment without heldout exposure fitting.'},
            'comparison_fairness': {'status': 'UNVERIFIED', 'reason': 'Online30-step and optional100-epoch answer different compute-budget questions; few retained frames and unmatched trajectory coverage; no final protocol adoption or convergence evidence.'}},
        'findings': [
            {'id': 'extra_native_optimization_matters', 'classification': 'OBSERVED_PROTOCOL_EFFECT', 'detail': 'Full +3.12950dB and sparse +3.68717dB PSNR from0 to100 epochs; not attributed solely to GS values because native finetune jointly updates pose/exposure.'},
            {'id': 'mixed_metric_change_10_to_100', 'classification': 'OBSERVED_SANITY_CAVEAT_NOT_PROVEN_BUG', 'detail': 'Both means PSNR improve, but7/11 individual PSNR andSSIM worsen; SSIM means decline while Alex improves on all11. Report the full distributions, no best-checkpoint selection.'},
            {'id': 'rotation_change', 'classification': 'OBSERVED_SANITY_CAVEAT_NOT_PROVEN_BUG', 'detail': 'Own-training-set mean rotation error rises from10 to100 epochs; reference is nonmetric SfM, fitting frames differ between full/sparse. This is not independent test-trajectory ATE or proof of physical pose degradation.'},
            {'id': 'reload_exposure', 'classification': 'NATIVE_SAVE_INFORMATION_GAP_SCOPED_RECOVERY_PASS', 'detail': 'JSON omits exposure; corresponding sidecar restored every keyframe exactly; independent compensation error0. Raw heldout scene.render uses neither restored colour matrix nor heldout fitting, so these metrics are not made invalid by the save gap.'},
            {'id': 'few_keyframes_and_alignment', 'classification': 'COVERAGE_LIMIT', 'detail': '209/10 input images yield6/5 retained frames, not6/5 images seen. Camera-center minor-axis ratio≈0.061/0.063; train-fit ATE is conditional on those points. Only one common retained name between full/sparse, no common-set ATE.'},
            {'id': 'convergence', 'classification': 'UNVERIFIED', 'detail': '100 epochs=630/530 total updates; no plateau criterion or longer comparison. Do not assert convergence, remaining undertraining, or METHOD_FAILURE just from absolute scores.'}],
        'minimum_next_steps': [
            {'action': 'Keep old results labelled native online/default EOF final state, with30 actual Gaussian updates and frame coverage.', 'requires_protocol_change': False, 'training': False},
            {'action': 'Preserve all8 fixed validation diagnostics. Do not choose100 or10 after looking at test results;100 was predetermined and remains a diagnostic.', 'requires_protocol_change': False, 'training': False},
            {'action': 'Before a formal post-optimization comparison, approve a uniform native finetune budget/output rule across scenes and settings, and disclose actual updates/time. Same epoch count is not equal compute.', 'requires_protocol_change': True, 'training': 'Only affected Part2 branches after approval'},
            {'action': 'If the intended claim is converged quality, predeclare a training/validation-only stopping or fixed-budget adequacy check before any larger run. Current evidence cannot select a converged epoch.', 'requires_protocol_change': True, 'training': 'Budget to estimate only if requested'},
            {'action': 'Only if future code needs exposure-compensated native reload, integrate tested checkpoint-specific sidecar after approval. No patch or re-evaluation is needed for existing raw heldout scores.', 'requires_protocol_change': 'Conditional', 'training': False}],
        'new_confirmed_implementation_errors': [], 'method_failure_claimed': False,
        'formal_publication': 'No formal table replacement. p4.validation_results intentionally refuses diagnostic=True.'}
    run.save(run.OUT / 'interpretation.json', result)
    lines = ['# i3dgs 验证集实测解释', '',
        '8 个已有模型的重载与 88 张批准 validation11 渲染完成，GPU worker 用时 12.89 秒。结论只覆盖本次诊断，没有修改正式模型或协议。', '',
        '| 输入 | epoch | 实际更新 | PSNR↑ | SSIM↑ | LPIPS-Alex↓ |', '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {'full' if 'full' in row['case'] else 'sparse'} | {row['epoch']} | {row['actual_Gaussian_updates']} | {row['PSNR_dB_float']:.4f} | {row['SSIM_3DGS']:.4f} | {row['LPIPS_Alex_normalized']:.4f} |")
    lines += ['', '以上全部为 **Re10k-1 validation11，256×256，严格 train-only，raw exposure，逐模型训练相机 Sim(3)，诊断结果**。LPIPS 为 Alex [-1,1]，不与官方 raw [0,1] VGG 混表。没有使用测试 RGB，也没有选最好 checkpoint。', '',
        '0→100 epoch 的 PSNR 分别增加 3.1295 / 3.6872 dB，说明原生追加优化显著影响该输入条件下的质量。30 步来自默认 EOF bootstrap，不能因此判代码错误；旧结果可保留为“原生在线默认末态”，不能称充分优化后的公平对照。', '',
        '需要披露的 sanity 现象：10→100 epoch 两组平均 PSNR 都提高约 0.44–0.46 dB，但各有 7/11 帧 PSNR 和 SSIM 下降；SSIM 均值分别下降 0.01271 / 0.00905，LPIPS-Alex 则全部 11 帧改善。训练拟合相机的平均旋转误差分别从 0.5902→0.8429°、1.1145→1.4293°。这些观察不能直接归因为实现错误、过拟合或方法失败；原生 finetune 同时更新 Gaussian、位姿和曝光。', '',
        '所有重载位姿差、对应时点曝光恢复差、独立曝光矩阵乘法差都为 0。原生 metadata 未保存曝光，但当前 heldout 渲染直接使用 scene.render，不使用 per-image 曝光，因此该保存缺口不影响这里的 raw 指标。', '',
        'full 看过 209 图、保留 6 关键帧；sparse 看过 10 图、保留 5。相机分布主要沿一轴，第二/第一空间奇异值约 0.061/0.063；ATE 仅对各自保留的训练帧和非度量 SfM 参考有效，两组只有一个共同保留帧，不能报告共同帧 ATE。每个 checkpoint 均独立拟合训练相机变换，未复用初始模型对齐。', '',
        '**100 epoch 是否充分优化仍未验证**。当前未规定收敛判据，没有更长预算的对照；不能把 630/530 步的绝对数量或低分直接称欠训练，也不能称已收敛。', '',
        '最小后续决定：保留旧在线默认结果并准确标注训练量；若正式论文要比较优化后质量，先批准跨场景统一的原生 finetune 预算与输出规则，再只更新受影响 Part 2 分支。100 epoch 已在本轮评估前固定，不能根据测试集择优替换正式结果；相同 epoch 也不是相同算力。当前没有必须修改核心训练代码的新增证据。', '',
        '可复跑命令：`python -B scripts/baseline_foundation_20261007/i3dgs_followthrough_20261009_interpret.py`。机器表、逐帧变化计数与来源哈希见 `interpretation.json`；原始指标见 `gpu_summary.json`，HPC 各 `epoch_*/diagnostic_validation/per_frame.json`。此解释脚本只读 SSH 产物，拒绝覆盖已存在输出。', '',
        '维度：实现检查 PASS（限定重载/验证接口）；官方数值复现 UNVERIFIED；项目适配 PASS（限定此次诊断）；论文级比较公平性 UNVERIFIED。正式发布入口 p4.validation_results 会拒绝 diagnostic=True，故此处保留独立诊断表，不冒充正式 baseline 表。', '']
    with (run.OUT / 'interpretation.zh-CN.md').open('x', encoding='utf8') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps({'status': result['status'], 'models': len(rows), 'new_confirmed_errors': 0, 'formal_protocol_changed': False}))


if __name__ == '__main__':
    main()
