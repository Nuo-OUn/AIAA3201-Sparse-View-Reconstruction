"""Rebuild the main tables from committed measurements on CPU."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
METRICS = ('psnr', 'ssim', 'lpips_vgg')


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    summary = []
    for key, records in sorted(groups.items()):
        averages = {metric: mean(float(row[metric]) for row in records) for metric in METRICS}
        summary.append(dict(zip(keys, key), **averages))
    return summary


def _restoration_by_seed():
    rows = load(ROOT / 'results/scale12/generation_per_camera.csv')
    rows += load(ROOT / 'results/g1_repair/repair_per_camera.csv')
    common = [row for row in rows if row['common_all_modes'] == 'True']

    # The normal-mode table uses cameras shared by every mode, model and seed.
    camera_sets = defaultdict(dict)
    for row in common:
        group = (row['model'], row['mode'], row['seed'])
        camera_sets[row['pair']].setdefault(group, set()).add(row['camera_id'])
    for pair, groups in camera_sets.items():
        reference = next(iter(groups.values()))
        assert all(cameras == reference for cameras in groups.values()), pair

    normal = [dict(row, scene=row['pair'].removesuffix('__p0'))
              for row in common if row['mode'] == 'normal']
    videos = aggregate(normal, ('scene', 'model', 'training_seed', 'seed'))
    return aggregate(videos, ('scene', 'model', 'training_seed'))


def _reconstruction_by_seed():
    rows = [row for row in load(ROOT / 'results/scale12_30k/results.csv')
            if row['iteration'] == '30000' and row['split'] == 'test']
    assert len(rows) == 20 and not any(row['model'].startswith('G1') for row in rows)
    return rows


def tables():
    summaries = {}
    for name, by_seed in [('restoration_normal', _restoration_by_seed()),
                          ('reconstruction_30k_test', _reconstruction_by_seed())]:
        # W0_A and W0_B are training seeds of W0. Average them within each scene first.
        models = [dict(row, model=row['model'].split('_')[0]) for row in by_seed]
        by_scene = aggregate(models, ('scene', 'model'))
        summaries[f'{name}_by_scene'] = by_scene
        summaries[f'{name}_macro'] = aggregate(by_scene, ('model',))
        summaries[f'{name}_by_training_seed'] = by_seed
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)

    for name, rows in tables().items():
        with (output / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        if name.endswith('_macro'):
            print(name)
            print('| Model | PSNR ↑ | SSIM ↑ | LPIPS-VGG ↓ |\n|:--|--:|--:|--:|')
            for row in rows:
                print(f"| {row['model']} | {row['psnr']:.4f} | {row['ssim']:.5f} | {row['lpips_vgg']:.5f} |")


if __name__ == '__main__':
    main()
