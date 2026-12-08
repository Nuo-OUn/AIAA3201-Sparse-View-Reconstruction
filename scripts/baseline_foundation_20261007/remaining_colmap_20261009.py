"""Independent bearing-parallax and planar-fit evidence on frozen TRAIN pairs."""
import hashlib
import os
from pathlib import Path
import sqlite3
import numpy as np
from geoquery_native_output_audit import read, save, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'runs/baseline_foundation_20261007'
OUT = BASE / 'remaining_20261009/colmap_geometry'


def bearing_angles(x, y, a, b, ka, kb):
    def rays(p, w, k):
        u = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(k).T @ w[:3, :3]
        return u / np.linalg.norm(u, axis=1, keepdims=True)
    u, v = rays(x, a, ka), rays(y, b, kb)
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1)))


def stats(a):
    a = np.asarray(a, float)
    if not len(a):
        return {'n': 0}
    return {'n': len(a), 'median_degrees': float(np.median(a)), 'p10_degrees': float(np.quantile(a, .1)),
            'p90_degrees': float(np.quantile(a, .9)), 'fraction_le_0_1_degree': float(np.mean(a <= .1)),
            'fraction_le_0_5_degree': float(np.mean(a <= .5)), 'fraction_le_1_degree': float(np.mean(a <= 1.))}


def selftest():
    k = np.array([[200., 0, 128.], [0, 200., 128.], [0, 0, 1.]])
    a = np.eye(4); b = np.eye(4); b[0, 3] = -.2
    theta = bearing_angles(np.array([[128., 128.]]), np.array([[108., 128.]]), a, b, k, k)[0]
    if abs(theta - np.degrees(np.arctan(.1))) > 1e-12:
        raise ValueError('Independent known-ray angle failed')
    q = np.array([[0., -1, 0], [1., 0, 0], [0, 0, 1]])
    a[:3, :3] = q; b[:3, :3] = q
    rotated = bearing_angles(np.array([[128., 128.]]), np.array([[108., 128.]]), a, b, k, k)[0]
    if abs(rotated - theta) > 1e-12:
        raise ValueError('World rotation invariance failed')
    return {'known_angle': 'PASS', 'world_rotation_invariance': 'PASS', 'angle_degrees': theta}


def main():
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_GPUS'):
        raise RuntimeError('CPU allocation required')
    import cv2
    import pycolmap
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / 'criteria.json', {'source_sha256': sha(__file__), 'selftest': selftest(),
        'input_selection': 'Exactly previous preselected TRAIN-only pair lists, no re-selection by scores.',
        'reference_usage': 'Independent evaluator only; estimated reference trajectory is not sensor ground truth.',
        'homography': 'OpenCV RANSAC 2px, confidence .999, maxIters2000, seed2026 per pair; descriptive inlier fraction only.',
        'bearing_angles': 'World-ray separation per verified match, no project conversion function, degrees; observation noise/pose errors remain included.',
        'acceptance': 'Synthetic formula checks and source immutability only; no invented method-quality thresholds.',
        'versions': {'numpy': np.__version__, 'opencv': cv2.__version__, 'pycolmap': pycolmap.__version__},
        'formal_protocol_changed': False, 'no_optimization': True})
    reports = []
    for scene in ('Re10k-1', 'DL3DV-2', 'Waymo-405841'):
        work = ROOT / 'runs/part1' / scene / 'colmap/colmap_work'
        source = BASE / 'closure_20261008/colmap_pairs' / (scene + '_selected_pairs.json')
        audit = read(BASE / 'closure_20261008/colmap_pairs' / (scene + '.json'))
        prep = ROOT / 'data/prepared' / scene
        manifest = read(prep / 'manifest.json'); ref = read(prep / 'eval_reference.json')
        train = {r['image_name'] for r in manifest['frames'] if r['split'] == 'train'}
        refs = {r['image_name']: r for r in ref['frames'] if r['image_name'] in train}
        if sha(prep / 'eval_reference.json') != audit['reference_sha256']:
            raise ValueError('Reference changed')
        convention = read(prep / 'reference_verification.json') if not ref.get('pose_convention_verified') else None
        model = pycolmap.Reconstruction(work / 'selected_text')
        db = work / 'database.db'; wal = work / 'database.db-wal'
        if wal.exists() and wal.stat().st_size:
            raise ValueError('Nonempty WAL; immutable read would miss changes')
        db_hash = sha(db)
        if db_hash != audit['database_sha256']['database.db']:
            raise ValueError('Database changed')
        connection = sqlite3.connect(db.as_uri() + '?mode=ro&immutable=1', uri=True)
        names = dict(connection.execute('SELECT image_id,name FROM images'))
        if not set(names.values()) <= train:
            raise ValueError('Test image in database')
        points, rows = {}, []
        angles_all = {'native': [], 'reference': []}
        for group, pid, i, j, count, gap in read(source)['rows']:
            n1, n2 = names[i], names[j]
            for iid in (i, j):
                if iid not in points:
                    nr, nc, data = connection.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?', (iid,)).fetchone()
                    points[iid] = np.frombuffer(data, np.float32).reshape(nr, nc)[:, :2].astype(float)
            nr, nc, data = connection.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?', (pid,)).fetchone()
            idx = np.frombuffer(data, np.uint32).reshape(nr, nc)
            x, y = points[i][idx[:, 0]], points[j][idx[:, 1]]
            cameras = []
            for iid, name in ((i, n1), (j, n2)):
                im = model.images[iid]; w = np.eye(4); w[:3] = im.cam_from_world().matrix()
                r = refs[name]; c = np.asarray(r.get('c2w', r.get('candidate_c2w_unverified')), float)
                if 'c2w' not in r and convention['selected_convention'] == 'w2c': c = np.linalg.inv(c)
                k = np.asarray(r['K_processed'], float); k[:2, 2] += .5
                cameras.append((w, model.cameras[im.camera_id].calibration_matrix(), np.linalg.inv(c), k))
            aa, bb = cameras
            row = {'names': [n1, n2], 'pair_id': pid, 'matches': len(x), 'rank_gap': gap, 'angles': {}}
            for key, wa, wb, ka, kb in [('native', aa[0], bb[0], aa[1], bb[1]), ('reference', aa[2], bb[2], aa[3], bb[3])]:
                angles = bearing_angles(x, y, wa, wb, ka, kb)
                row['angles'][key] = stats(angles); angles_all[key].extend(angles.tolist())
            cv2.setRNGSeed(2026)
            h, mask = cv2.findHomography(x, y, cv2.RANSAC, 2., maxIters=2000, confidence=.999)
            row['homography_inlier_fraction_2px'] = float(mask.mean()) if h is not None else None
            rows.append(row)
        connection.close()
        if sha(db) != db_hash:
            raise ValueError('Source changed while read')
        report = {'scene': scene, 'status': 'MEASURED_GEOMETRY_NOT_CAUSAL_PROOF', 'pairs': rows,
            'aggregate_angles': {k: stats(v) for k, v in angles_all.items()},
            'homography_pair_fraction_median': float(np.median([r['homography_inlier_fraction_2px'] for r in rows if r['homography_inlier_fraction_2px'] is not None])),
            'selection_sha256': sha(source), 'database_sha256': db_hash,
            'interpretation': 'High homography support or low ray separation is consistent with weak triangulation, including planar/pure-rotation/low-parallax alternatives. It does not uniquely prove a cause or certify either estimated trajectory.'}
        save(OUT / (scene + '.json'), report)
        reports.append({k: v for k, v in report.items() if k != 'pairs'})
    save(OUT / 'summary.json', {'status': 'MEASURED', 'scenes': reports, 'gpu_seconds': 0, 'job_id': os.environ['SLURM_JOB_ID']})
    print('Independent COLMAP geometry measured')


if __name__ == '__main__':
    main()
