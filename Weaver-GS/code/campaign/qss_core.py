"""QSS discrete selection contracts; no image editing and no GT at inference."""
import hashlib
import json
import math

MODES = ('normal', 'reverse', 'nonuniform')


def scene_split(scenes, seed=20261106):
    assert len(set(scenes)) == 32
    ordered = sorted(scenes, key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    return {'train': ordered[6:], 'validation': ordered[:6]}


def candidate_index(target_ids, mode_ids):
    """Exact identity only. Nonuniform context cameras never replace targets."""
    assert set(mode_ids) == set(MODES)
    maps = {}
    for mode, ids in mode_ids.items():
        assert len(set(ids)) == len(ids), 'Ambiguous duplicate camera within a path'
        maps[mode] = {cid: i for i, cid in enumerate(ids)}
    result = [{m: maps[m][cid] for m in MODES if cid in maps[m]} for cid in target_ids]
    assert all(result), 'Missing target camera: cannot substitute a neighbour'
    return result


def forbid_target_gt(value):
    """Inference packets explicitly whitelist sparse refs, never evaluation GT."""
    if isinstance(value, dict):
        for k, v in value.items():
            assert k not in {'gt', 'target_gt', 'quality_label', 'gt_rgb', 'real_target',
                             'metrics', 'evaluation', 'ground_truth'}, k
            forbid_target_gt(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            forbid_target_gt(v)


def select_segments(errors, compatibility, lam, mu, min_length=5):
    """Exact semi-Markov DP. Missing candidate is +inf, never imputed.

    A short segment is legal only if the candidate's entire availability
    island is shorter than min_length. Optional switching cannot create an
    exception. Final segments obey the same rule as internal ones.
    compatibility[t][previous_mode][current_mode] compares cameras t-1,t.
    """
    T = len(errors)
    assert T and min_length >= 1 and lam >= 0 and mu >= 0
    assert all(len(row) == 3 for row in errors)
    assert all(any(math.isfinite(x) for x in row) for row in errors)
    assert len(compatibility) == T
    islands = {}
    for mode in range(3):
        t = 0
        while t < T:
            if not math.isfinite(errors[t][mode]):
                t += 1
                continue
            start = t
            while t < T and math.isfinite(errors[t][mode]):
                t += 1
            for i in range(start, t):
                islands[i, mode] = (start, t)
    # dp[end][mode] = (cost, segments), intervals end-exclusive.
    dp = [{} for _ in range(T+1)]
    for end in range(1, T+1):
        for mode in range(3):
            if (end-1, mode) not in islands:
                continue
            island_start, island_end = islands[end-1, mode]
            unary, internal = 0., 0.
            for start in range(end-1, island_start-1, -1):
                unary += errors[start][mode]
                if start < end-1:
                    internal += compatibility[start+1][mode][mode]
                short = end-start < min_length
                exception = (short and start == island_start and end == island_end
                             and island_end-island_start < min_length)
                if short and not exception:
                    continue
                candidates = [(0., [])] if start == 0 else [
                    (cost+lam*compatibility[start][prev][mode]+mu, segments)
                    for prev, (cost, segments) in dp[start].items() if prev != mode]
                for previous, segments in candidates:
                    cost = previous + unary + lam*internal
                    if mode not in dp[end] or cost < dp[end][mode][0]:
                        dp[end][mode] = (cost, segments + [dict(
                            start=start, end=end, mode=mode, availability_exception=exception)])
    if not dp[T]:
        raise ValueError('No feasible sequence under camera availability and minimum segment length')
    cost, segments = min(dp[T].values(), key=lambda x: x[0])
    modes = [s['mode'] for s in segments for _ in range(s['start'], s['end'])]
    assert len(modes) == T
    return dict(cost=cost, modes=modes, segments=segments, switches=len(segments)-1,
                mean_segment_length=T/len(segments),
                proportions={m:modes.count(i)/T for i,m in enumerate(MODES)})


def ranking_target(a, b, scales):
    """Two training-only normalized errors; contradictory pairs get no vote.

    a/b=(RGB MAE, LPIPS). Both scales are fitted on training scenes only.
    A positive target means candidate a is better. Equal pairs are ignored.
    """
    assert all(x > 0 and math.isfinite(x) for x in scales)
    delta = [(y-x)/s for x,y,s in zip(a,b,scales)]
    if delta[0]*delta[1] < 0 or not any(delta):
        return 0., 0.
    margin = sum(delta)/2
    return (1. if margin > 0 else -1.), min(1., abs(margin))
