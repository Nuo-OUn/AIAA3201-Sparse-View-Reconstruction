"""Read-only release integrity, scene pairing, source and figure checks (CPU)."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def verify_file(path, digest, size=None):
    if size is not None:
        assert path.stat().st_size == size, path
    assert sha(path) == digest, path


def check_results():
    results = ROOT / 'results'
    rows = pd.read_csv(results / 'official_active_per_scene.csv')
    assert len(rows) == 462 and set(rows.version) == {'original'} and set(rows.status) == {'VERIFIED'}
    assert set(rows.metric_protocol) == {'gsfixer_public_png_vgg01_19e02169_v1'}
    assert not rows.duplicated(['dataset', 'scene', 'view', 'method']).any()

    for dataset, scenes, methods in [('DL3DV', 28, 4), ('mipnerf360', 9, 2), ('nerfbusters', 12, 2)]:
        subset = rows[rows.dataset == dataset]
        assert set(subset.view) == {3, 6, 9} and subset.method.nunique() == methods, dataset
        assert (subset.groupby(['method', 'view']).scene.nunique() == scenes).all(), dataset
        for view, view_rows in subset.groupby('view'):
            scene_sets = [set(group.scene) for _, group in view_rows.groupby('method')]
            assert all(scene_ids == scene_sets[0] for scene_ids in scene_sets), (dataset, view)

    group_by = ['dataset', 'method', 'view']
    metrics = ['psnr', 'ssim', 'lpips']
    means = rows.groupby(group_by)[metrics].mean().sort_index()
    stored = pd.read_csv(results / 'official_scene_equal_means.csv').set_index(group_by).sort_index()
    np.testing.assert_allclose(means.to_numpy(), stored[metrics].to_numpy(), atol=1e-10)

    controls = pd.read_csv(results / 'controls_per_scene.csv')
    assert len(controls) == 84 and (controls.groupby('variant').scene.nunique() == 28).all()
    gsfixer = pd.read_csv(results / 'official_gsfixer_ood_per_scene.csv')
    assert len(gsfixer) == 63 and not gsfixer.duplicated(['dataset', 'scene', 'view']).any()
    assert len(pd.read_csv(results / 'ablations/scene_equal_summary.csv')) == 5


def check_scorer():
    split = read('configs/scorer_split.json')
    train, validation = split['train'], split['validation']
    assert len(train) == 91 and len(validation) == 21
    assert set(train).isdisjoint(validation)
    test = set((ROOT / 'configs/test_scene_ids.txt').read_text().split())
    assert test.isdisjoint(train) and test.isdisjoint(validation)

    model = read('models/frame_scorer.json')
    assert model['original_checkpoint_sha256'] == '47cdb9a938f87fb2f764a80cf554bd3c39ac64e7362a9a91357cda330107bd61'
    verify_file(ROOT / 'models/frame_scorer.pt', model['export_checkpoint_sha256'])


def check_sources():
    metric_source = ROOT / 'code/gsfixer_public_metric'
    for entry in read(metric_source / 'official_source.json')['files']:
        verify_file(metric_source / 'official' / entry['path'], entry['sha256'])
    for path in (ROOT / 'code').rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=path.name)


def check_figures():
    import fitz

    figures = ROOT / 'visualization'
    for entry in read(figures / 'sources/asset_manifest.json')['files']:
        verify_file(figures / entry['path'], entry['sha256'], entry['bytes'])
    for example in read(figures / 'data/trajectory_examples.json'):
        for image in example['images'].values():
            assert image['camera_id'] == example['camera_id'], image['local']
            verify_file(figures / image['local'], image['sha256'])
    for example in read(figures / 'data/reconstruction_selected.json'):
        images = [method['image'] for method in example['methods'].values()]
        assert len({image['target']['sha256'] for image in images}) == 1
        sizes = set()
        for image in images:
            with Image.open(figures / image['render']['path']) as rendered:
                sizes.add(rendered.size)
        assert len(sizes) == 1

    pdfs = list(figures.glob('0*/*.pdf'))
    assert len(pdfs) == 16
    for path in pdfs:
        with fitz.open(path) as document:
            assert len(document) == 1 and len(document[0].get_text()) > 40, path.name
            page = document[0]
            for block in page.get_text('blocks'):
                x0, y0, x1, y1 = block[:4]
                assert min(x0, y0) >= -1 and x1 <= page.rect.width + 1 and y1 <= page.rect.height + 1, (path.name, block[:4])
    with fitz.open(figures / 'Weaver-GS_visualizations.pdf') as atlas:
        assert len(atlas) == 5


def main():
    manifest = ROOT / 'provenance/release_manifest.json'
    if manifest.exists():
        for entry in read(manifest)['files']:
            verify_file(ROOT / entry['file'], entry['sha256'], entry['bytes'])
    check_results()
    check_scorer()
    check_sources()
    check_figures()
    print(json.dumps(dict(status='PASS', formal_reconstructions=609, main=336, ood=126, controls=84,
                          gsfixer_ood=63, offline_ablations=5, figures=16, original_scorer=True)))


if __name__ == '__main__':
    main()
