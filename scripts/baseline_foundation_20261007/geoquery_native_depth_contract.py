"""CPU-only native room depth/index/normalization contract; no inferred depth.

Synthetic arrays are explicitly fixtures, never inputs to a scored experiment.
The point visibility reference is decoded independently from COLMAP tracks.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007/closure_20261008/geoquery_native'
OUT = BASE / 'depth_contract_cpu_v2'
sys.path.insert(0, str(ROOT / 'scripts/baseline_foundation_20261007'))
from geoquery_native_room_parser import independent_images


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def point_multiset(points, colors):
    return Counter(row.tobytes()+color.tobytes() for row, color in zip(points, colors))


def visible_source_points(sparse, train_names):
    image_ids = set()
    with (sparse / 'images.bin').open('rb') as f:
        count = struct.unpack('<Q', f.read(8))[0]
        for _ in range(count):
            ident = struct.unpack('<i', f.read(4))[0]
            f.seek(60, 1)
            chars = []
            while True:
                c = f.read(1)
                if c == b'\0':
                    break
                if not c:
                    raise ValueError('Truncated name')
                chars.append(c)
            if b''.join(chars).decode() in train_names:
                image_ids.add(ident)
            observations = struct.unpack('<Q', f.read(8))[0]
            f.seek(24 * observations, 1)
    assert len(image_ids) == len(train_names)
    points, colors, selected = [], [], []
    with (sparse / 'points3D.bin').open('rb') as f:
        count = struct.unpack('<Q', f.read(8))[0]
        for index in range(count):
            row = struct.unpack('<QdddBBBd', f.read(43))
            tracks = struct.unpack('<Q', f.read(8))[0]
            observed = {struct.unpack('<ii', f.read(8))[0] for _ in range(tracks)}
            points.append(row[1:4])
            colors.append(row[4:7])
            if image_ids & observed:
                selected.append(index)
        assert not f.read(1)
    return np.asarray(points, np.float32), np.asarray(colors, np.uint8), np.asarray(selected)


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    installation = json.loads((BASE / 'installation_finalize_v2/receipt.json').read_text())
    if installation['status'] != 'OFFLINE_NATIVE_IMPORT_BUILD_DATA_PASS_GPU_TRAINING_UNVERIFIED':
        raise ValueError('Native environment and parser must pass first')
    OUT.mkdir(exist_ok=False)
    scene = ROOT / 'data/raw/official_validation/geoquery_room'
    sparse = scene / 'sparse/0'
    native_file = ROOT / 'vendor/geoquery/examples_geoquery/gsplat/datasets/colmap_sparse_depth.py'
    if sha(native_file) != '29285684afa9824ae0f6764de62cff3a6bda0ea2485671790c7b3c642488fa2c':
        raise ValueError('Unreviewed native source')
    source_hashes = {p.name: sha(p) for p in sparse.glob('*.bin')}
    save(OUT / 'criteria.json', {
        'source_sha256': source_hashes, 'native_dataset_sha256': sha(native_file),
        'depth_membership_and_index': 'Exact 9 author training names; exact local dataset image_id -> depth identity.',
        'synthetic_depth': 'Constant camera-z (2 + item/8) in original source units; normalized version is multiplied by the independently checked positive Sim(3) scale.',
        'loader': 'Exact array equality, no implicit rescaling; confidence behavior reported separately.',
        'point_visibility': 'Exact retained coordinate/color multiset, including duplicate multiplicities, selected from independently decoded observation tracks; normalized coordinates within 128*float32_epsilon*max(1,expected_coordinate_magnitude).',
        'known_camera_projection': '128*float64_epsilon*max(1,coordinate magnitude,condition number) for original vs normalized synthetic camera points.',
        'scope': 'CPU loading/coordinate interface only; fixtures do not establish depth accuracy or native training.'})
    image_reference = independent_images(sparse / 'images.bin')
    names = sorted(image_reference)
    split = json.loads((scene / 'train_test_split_9.json').read_text())
    train_names = [names[i] for i in split['train_ids']]
    source_points, source_colors, selected = visible_source_points(sparse, set(train_names))
    sys.path.insert(0, str(ROOT / 'vendor/geoquery/examples_geoquery/gsplat'))
    from datasets.colmap_sparse_depth import Parser, Dataset
    cases = []
    for normalize in (False, True):
        mode = 'normalized' if normalize else 'source_units'
        depth_root = OUT / mode / 'synthetic_reference_only'
        parser = Parser(str(scene), factor=4, normalize=normalize, n_views=9,
                        dataset_type='mipnerf360', depth_dir=str(depth_root))
        assert parser.image_names == names
        assert list(parser.train_indices) == split['train_ids']
        transform = np.asarray(parser.transform, np.float64)
        linear = transform[:3, :3]
        scale = float(np.sqrt(np.trace(linear.T @ linear) / 3))
        assert np.isfinite(scale) and scale > 0
        assert np.allclose(linear.T @ linear, np.eye(3) * scale**2, rtol=0,
                           atol=128*np.finfo(float).eps*max(1, scale**2))
        assert np.linalg.det(linear) > 0
        arrays, fixtures, geometry = [], [], []
        for item, name in enumerate(train_names):
            index = names.index(name)
            camera_id = parser.camera_ids[index]
            w, h = parser.imsize_dict[camera_id]
            z = 2 + item/8
            depth = np.full((h, w), z*scale, np.float32)
            file = depth_root / 'mipnerf360/geoquery_room/9_views/depth' / (Path(name).stem+'.npy')
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open('xb') as f:
                np.save(f, depth, allow_pickle=False)
            arrays.append(depth)
            fixtures.append({'train_item': item, 'global_index': index, 'name': name,
                'file': str(file.relative_to(ROOT)), 'sha256': sha(file), 'shape': list(depth.shape),
                'source_camera_z': z, 'written_camera_z': float(depth[0, 0])})
            # Independent known camera-space points, then world -> normalized world.
            original_c2w = image_reference[name]['c2w']
            cam_points = np.array([[0, 0, z, 1], [.1, -.2, z, 1], [-.3, .1, z, 1]])
            world = cam_points @ original_c2w.T
            transformed = world @ transform.T
            recovered = transformed @ np.linalg.inv(parser.camtoworlds[index]).T
            expected = cam_points[:, :3] * scale
            bound = 128*np.finfo(float).eps*max(1, abs(expected).max(), np.linalg.cond(parser.camtoworlds[index]))
            error = float(abs(recovered[:, :3]-expected).max())
            assert error <= bound, (name, error, bound)
            original_xy = cam_points[:, :2]/cam_points[:, 2:3]
            normalized_xy = recovered[:, :2]/recovered[:, 2:3]
            assert float(abs(original_xy-normalized_xy).max()) <= bound
            geometry.append({'name': name, 'camera_space_max_error': error, 'absolute_tolerance': float(bound)})
        full_expected = source_points.astype(np.float64) @ linear.T + transform[:3, 3]
        point_bound = 128*np.finfo(np.float32).eps*max(1, abs(full_expected).max())
        assert parser.points.shape == full_expected.shape
        assert float(abs(parser.points-full_expected).max()) <= point_bound
        assert np.array_equal(parser.points_rgb, source_colors)
        full_point_error = float(abs(parser.points-full_expected).max())
        expected_membership = point_multiset(parser.points[selected], parser.points_rgb[selected])
        dataset = Dataset(parser, split='train')
        assert len(dataset) == 9 and set(dataset.reference_depths) == set(range(9))
        reads = []
        for item, name in enumerate(train_names):
            data = dataset[item]
            assert data['image_id'] == item
            assert np.array_equal(dataset.get_reference_depth(item), arrays[item])
            assert list(data['image'].shape[:2]) == list(arrays[item].shape)
            assert np.isfinite(data['image'].numpy()).all()
            reads.append(name)
        assert not (set(reads) & {names[i] for i in split['test_ids']})
        # Native source contains identical point/color pairs. Compare multiplicities
        # so duplicate geometry is retained exactly, without requiring unique IDs
        # to survive a coordinate-only array export or depending on set order.
        assert len(parser.points) == len(selected)
        assert point_multiset(parser.points, parser.points_rgb) == expected_membership
        cases.append({'mode': mode, 'status': 'PASS', 'normalization_scale': scale,
            'source_point_count': len(source_points), 'retained_point_count': len(selected),
            'full_source_point_max_abs_error': full_point_error, 'point_absolute_tolerance': float(point_bound),
            'retained_geometry_color_multiset_exact': True,
            'retained_identical_point_color_duplicates': len(selected)-len(expected_membership),
            'depth_arrays_exactly_loaded': 9, 'training_RGB_reads': reads,
            'normalization_geometry': geometry, 'synthetic_fixtures': fixtures,
            'native_depth_loader_rescales_depth': False, 'native_confidence_mask_used': False})
    assert source_hashes == {p.name: sha(p) for p in sparse.glob('*.bin')}
    result = {'status': 'CPU_NATIVE_DEPTH_INDEX_VISIBILITY_NORMALIZATION_PASS', 'cases': cases,
        'job_id': os.environ['SLURM_JOB_ID'], 'gpu_seconds': 0, 'actual_depth_inference': False,
        'native_training_executed': False,
        'information_access': 'Parser reads first test RGB for image dimensions. Dataset RGB reads only train9. SfM points originate from all311 images, then native Dataset filters tracks to points observed by train9.',
        'next_depth_requirement': 'Write predicted camera-z in native normalized camera units and its exact image grid before loading. The loader does not rescale or mask confidence. DA3 remains an explicitly declared alternative to paper MVSFormer++.'}
    save(OUT / 'receipt.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}))


if __name__ == '__main__':
    main()
