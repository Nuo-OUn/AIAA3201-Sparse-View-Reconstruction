"""Recompute scene-equal tables from the released, verified result rows."""
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    'G1_Normal': 'Standard FT + Normal',
    'W0_Normal': 'DTS FT + Normal',
    'Random_Frame': 'DTS + Random',
    'QSS_Frame': 'Weaver-GS',
    'GSFixer_Official': 'GSFixer (official pretrained)',
}


def frame(path):
    return pd.read_csv(ROOT / 'results' / path)


def write_scene_means(rows, group_by, filename):
    means = rows.groupby(group_by, as_index=False).agg(
        psnr=('psnr', 'mean'),
        ssim=('ssim', 'mean'),
        lpips=('lpips', 'mean'),
        scenes=('scene', 'nunique'),
    )
    means.to_csv(ROOT / 'results' / filename, index=False, float_format='%.12g')
    return means


def reconstruction_table(title, rows, method_column='method'):
    lines = [
        '## ' + title,
        '',
        '| 方法 | View | 场景数 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows.itertuples(index=False):
        method = getattr(row, method_column)
        name = NAMES.get(method, method)
        lines.append(
            f'| {name} | {int(row.view)} | {int(row.scenes)} | '
            f'{row.psnr:.6f} | {row.ssim:.6f} | {row.lpips:.6f} |'
        )
    return '\n'.join(lines) + '\n'


def selector_table():
    lines = [
        '## 选帧诊断：21 个验证场景',
        '',
        '| 选择方法 | RGB MAE ↓ | PSNR ↑ | SSIM ↑ | 官方 LPIPS ↓ | 官方 E Regret ↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in frame('selector_scene_equal_means.csv').itertuples(index=False):
        lines.append(
            f'| {row.method} | {row.rgb_mae:.6f} | {row.psnr:.6f} | '
            f'{row.ssim:.6f} | {row.lpips:.6f} | {row.official_regret:.6f} |'
        )
    return '\n'.join(lines) + '\n'


def ablation_table():
    diagnostics = ROOT / 'results/scorer/diagnostic.json'
    full = json.loads(diagnostics.read_text(encoding='utf-8'))['scene_equal_mean']
    variants = [{'variant': 'Full deployed head', **full}]
    variants.extend(frame('ablations/scene_equal_summary.csv').to_dict('records'))
    lines = [
        '## 五项离线消融：原训练标签口径',
        '',
        '| 版本 | Top-1 ↑ | 成对准确率 ↑ | Regret ↓ | RGB MAE ↓ | 训练口径 LPIPS ↓ |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in variants:
        lines.append(
            f"| {row['variant']} | {row['top1']:.6f} | {row['pairwise_accuracy']:.6f} | "
            f"{row['regret']:.6f} | {row['rgb_mae']:.6f} | {row['lpips_vgg']:.6f} |"
        )
    lines.extend(['', '这些是缓存上的评分器消融，不是新的 30k 重建；其 LPIPS/Regret 沿用原训练标签，不能与上一表的官方 PNG 指标混用。'])
    return '\n'.join(lines) + '\n'


def main():
    formal = frame('official_active_per_scene.csv')
    assert len(formal) == 462 and (formal.status == 'VERIFIED').all() and set(formal.version) == {'original'}
    assert not formal.duplicated(['dataset', 'scene', 'view', 'method']).any()
    groups = ['dataset', 'method', 'view']
    main_means = write_scene_means(formal, groups, 'official_scene_equal_means.csv')

    controls = frame('controls_per_scene.csv')
    assert len(controls) == 84
    control_means = write_scene_means(controls, ['variant', 'view'], 'controls_scene_equal_means.csv')

    gsfixer = frame('official_gsfixer_ood_per_scene.csv')
    assert len(gsfixer) == 63
    gsfixer_means = write_scene_means(gsfixer, groups, 'official_gsfixer_ood_means.csv')

    tables = [reconstruction_table('DL3DV 主实验：28 场景', main_means[main_means.dataset == 'DL3DV'])]
    combined = pd.concat([main_means, gsfixer_means])
    for dataset, title in [('mipnerf360', 'Mip-NeRF 360：9 场景'), ('nerfbusters', 'NeRFBusters：12 场景')]:
        rows = combined[combined.dataset == dataset].sort_values(['method', 'view'])
        tables.append(reconstruction_table(title, rows))
    tables.append(reconstruction_table('6-view 固定候选池与随机种子对照：28 场景', control_means, 'variant'))
    tables.extend([selector_table(), ablation_table()])

    introduction = (
        '# 最终结果\n\n所有正式重建表按场景等权。指标精确值及逐场景记录以 CSV 为准；下表显示六位小数。'
        '四场景开发结果另见 `development/`，采用旧评估器，不并入正式表。\n\n'
    )
    (ROOT / 'results/RESULTS.md').write_text(introduction + '\n'.join(tables), encoding='utf-8')
    print(json.dumps(dict(status='PASS', main=336, ood=126, controls=84, official_gsfixer_ood=63,
                          total_formal=609, offline_ablations=5)))


if __name__ == '__main__':
    main()
