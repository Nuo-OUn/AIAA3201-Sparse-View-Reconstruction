"""Publish fixed held-out visual comparisons from retained official-backend renders."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.common import atomic_json, load_json, sha256


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    methods = [('colmap', 'COLMAP + 3DGS'), ('vggt', 'VGGT + 3DGS'),
               ('vggt_omega', 'VGGT-Omega + 3DGS')]
    scenes = ['Waymo-405841', 'DL3DV-2', 'Re10k-1']
    evidence = {'selection': 'first, middle and last test frame by original index; identical across methods',
                'iteration': 30000, 'metric_split': 'test', 'model_updated': False, 'scenes': []}
    figures = ROOT / 'runs/part1/figures'
    figures.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        prepared = ROOT / 'data/prepared' / scene
        frames = sorted((f for f in load_json(prepared / 'manifest.json')['frames'] if f['split'] == 'test'),
                        key=lambda f: f['original_index'])
        selected = [frames[i] for i in sorted({0, len(frames) // 2, len(frames) - 1})]
        evaluations = []
        for method, label in methods:
            folder = ROOT / 'runs/part1' / scene / method / 'gs/evaluation/test/iteration_30000'
            summary = load_json(folder / 'summary.json')
            if (summary['status'] != 'complete' or summary['diagnostic'] is not False
                    or summary['split'] != 'test' or summary['iteration'] != 30000
                    or sha256(folder / 'per_frame.json') != summary['per_frame_sha256']):
                raise ValueError('Invalid retained test evaluation')
            rows = load_json(folder / 'per_frame.json')
            if len(rows) != len(frames) or {x['image_name'] for x in rows} != {x['image_name'] for x in frames}:
                raise ValueError('Test coverage mismatch')
            evaluations.append((folder, {row['image_name']: row for row in rows}))
        with Image.open(prepared / selected[0]['processed_path']) as first:
            aspect = first.width / first.height
        height = len(selected) * (2.9 / aspect + .45) + .65
        fig, axes = plt.subplots(len(selected), 4, figsize=(12, height), squeeze=False)
        receipt = {'scene': scene, 'selected': []}
        for i, frame in enumerate(selected):
            target = prepared / frame['processed_path']
            if sha256(target) != frame['processed_sha256']:
                raise ValueError('Target RGB changed')
            with Image.open(target) as im:
                axes[i, 0].imshow(im.copy())
            axes[i, 0].set_xlabel(frame['image_name'], fontsize=9)
            row_receipt = {'image_name': frame['image_name'], 'target_sha256': sha256(target), 'renders': []}
            for j, ((method, label), (folder, rows)) in enumerate(zip(methods, evaluations), 1):
                row = rows[frame['image_name']]
                path = folder / row['render_path']
                if (sha256(path) != row['render_sha256'] or row['target_sha256'] != frame['processed_sha256']):
                    raise ValueError('Render or its target provenance changed')
                with Image.open(path) as im:
                    axes[i, j].imshow(im.copy())
                axes[i, j].set_xlabel(f"PSNR {row['psnr_db']:.2f} / SSIM {row['ssim']:.3f} / LPIPS {row['lpips_alex']:.3f}", fontsize=8)
                row_receipt['renders'].append({'method': method, 'path': path.relative_to(ROOT).as_posix(),
                                               'sha256': row['render_sha256']})
            receipt['selected'].append(row_receipt)
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        for ax, title in zip(axes[0], ['Ground truth'] + [label for _, label in methods]):
            ax.set_title(title, fontsize=12)
        fig.suptitle(f'{scene} | held-out test views | 30,000 iterations', fontsize=14)
        fig.tight_layout(rect=[0, 0.01, 1, 0.955], h_pad=2.1, w_pad=.8)
        output = figures / f'qualitative_{scene}.png'
        fig.savefig(output, dpi=170, facecolor='white')
        plt.close(fig)
        receipt.update(figure=output.relative_to(ROOT).as_posix(), figure_sha256=sha256(output))
        evidence['scenes'].append(receipt)
    atomic_json(ROOT / 'runs/part1/qualitative_manifest.json', evidence)
    print('Published three fixed-view comparison figures with SHA-256 provenance')


if __name__ == '__main__':
    main()
