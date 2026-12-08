"""Verify ambiguous reference pose direction from training RGB geometry only."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from p4.common import atomic_json, load_json, sha256

VERIFICATION_THRESHOLDS = {
    'min_pairs': 6, 'max_median_sampson_px': 1.5,
    'min_positive_depth_fraction': .8, 'min_error_ratio': 3., 'min_loser_error_px': 2.,
}


def summarize_verification(evidence):
    """Derive the v1 direction decision from measured pair scores, not a flag."""
    for pair in evidence:
        if not isinstance(pair.get('matches'), int) or pair['matches'] < 25:
            raise ValueError('Reference verification requires at least 25 matches per pair')
        for name in ['c2w', 'w2c']:
            score = pair.get('scores', {}).get(name, {})
            error = score.get('median_sampson_px')
            positive = score.get('positive_depth_fraction')
            if (not isinstance(error, (int, float)) or not np.isfinite(error) or error < 0
                    or not isinstance(positive, (int, float)) or not np.isfinite(positive)
                    or not 0 <= positive <= 1):
                raise ValueError('Reference verification contains invalid geometric scores')
    aggregate = {}
    for name in ['c2w', 'w2c']:
        aggregate[name] = {
            'median_sampson_px': float(np.median([e['scores'][name]['median_sampson_px'] for e in evidence])) if evidence else 1e9,
            'positive_depth_fraction': float(np.median([e['scores'][name]['positive_depth_fraction'] for e in evidence])) if evidence else 0.,
        }
    winner = min(aggregate, key=lambda n: aggregate[n]['median_sampson_px'])
    best, other = aggregate[winner], aggregate['w2c' if winner == 'c2w' else 'c2w']
    t = VERIFICATION_THRESHOLDS
    verified = (len(evidence) >= t['min_pairs']
                and best['median_sampson_px'] < t['max_median_sampson_px']
                and best['positive_depth_fraction'] > t['min_positive_depth_fraction']
                and other['median_sampson_px'] > max(t['min_error_ratio'] * best['median_sampson_px'],
                                                    t['min_loser_error_px']))
    return aggregate, winner if verified else None


def skew(t):
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def fundamental(c2w1, c2w2, k1, k2):
    relative = np.linalg.inv(c2w2) @ c2w1
    return np.linalg.inv(k2).T @ skew(relative[:3, 3]) @ relative[:3, :3] @ np.linalg.inv(k1)


def sampson(f, a, b):
    x = np.c_[a, np.ones(len(a))]
    y = np.c_[b, np.ones(len(b))]
    fx = x @ f.T
    fty = y @ f
    den = (fx[:, :2] ** 2).sum(axis=1) + (fty[:, :2] ** 2).sum(axis=1)
    return np.abs((y * fx).sum(axis=1)) / np.sqrt(np.maximum(den, 1e-20))


def verify(prepared: Path, max_pairs=16, pair_gap=12):
    import cv2
    reference_path = prepared / 'eval_reference.json'
    ref = load_json(reference_path)
    if ref.get('pose_convention_verified'):
        return {'status': 'already_verified'}
    frames = [f for f in ref['frames'] if f['split'] == 'train']
    # Separated pairs improve translation observability; every selected RGB is train.
    choices = sorted(set((int(i), min(int(i)+pair_gap, len(frames)-1))
                         for i in np.linspace(0, len(frames)-pair_gap-2, max_pairs)))
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher()
    cache = {}
    evidence = []
    for i, j in choices:
        for index in [i, j]:
            if index not in cache:
                frame = frames[index]
                path = prepared / frame['processed_path']
                if path.parent != prepared / 'train/images':
                    raise ValueError('Convention verification only permits training images')
                cache[index] = sift.detectAndCompute(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), None)
        kp1, d1 = cache[i]
        kp2, d2 = cache[j]
        if d1 is None or d2 is None:
            continue
        matches = [m[0] for m in matcher.knnMatch(d1, d2, k=2)
                   if len(m) == 2 and m[0].distance < .75 * m[1].distance]
        if len(matches) < 30:
            continue
        a = np.float64([kp1[m.queryIdx].pt for m in matches])
        b = np.float64([kp2[m.trainIdx].pt for m in matches])
        _, mask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.5, .999)
        if mask is None or np.count_nonzero(mask) < 25:
            continue
        a, b = a[mask.ravel() > 0], b[mask.ravel() > 0]
        raw1 = np.array(frames[i]['candidate_c2w_unverified'])
        raw2 = np.array(frames[j]['candidate_c2w_unverified'])
        k1, k2 = np.array(frames[i]['K_processed']), np.array(frames[j]['K_processed'])
        scores = {}
        for name, c1, c2 in [('c2w', raw1, raw2), ('w2c', np.linalg.inv(raw1), np.linalg.inv(raw2))]:
            f = fundamental(c1, c2, k1, k2)
            if np.linalg.norm(f) < 1e-12:
                scores[name] = 1e9
                continue
            errors = sampson(f, a, b)
            p1 = k1 @ np.linalg.inv(c1)[:3]
            p2 = k2 @ np.linalg.inv(c2)[:3]
            x = cv2.triangulatePoints(p1, p2, a.T, b.T)
            x = x / np.where(np.abs(x[3:]) < 1e-10, 1e-10, x[3:])
            positive = ((np.linalg.inv(c1) @ x)[2] > 0) & ((np.linalg.inv(c2) @ x)[2] > 0)
            scores[name] = {'median_sampson_px': float(np.median(errors)),
                            'positive_depth_fraction': float(positive.mean())}
        if not all(isinstance(v, dict) for v in scores.values()):
            continue
        evidence.append({'names': [frames[i]['image_name'], frames[j]['image_name']],
                         'matches': len(a), 'scores': scores})
    aggregate, selected = summarize_verification(evidence)
    result = {'schema_version': 1, 'verified': selected is not None, 'selected_convention': selected,
              'reference_sha256': sha256(reference_path), 'train_rgb_only': True,
              'method': 'independent_SIFT_RANSAC_Sampson_and_cheirality_v1', 'pair_gap_train_frames': pair_gap,
              'thresholds': dict(VERIFICATION_THRESHOLDS),
              'aggregate': aggregate, 'evidence': evidence}
    atomic_json(prepared / 'reference_verification.json', result)
    return result


def main():
    import json
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--pair-gap', type=int, default=12)
    args = p.parse_args()
    result = verify(args.prepared, pair_gap=args.pair_gap)
    print(json.dumps(result, indent=2))
    if not result.get('verified', result.get('status') == 'already_verified'):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
