"""Proposed occurrence correspondence for the diagnosed native 15/16 join.

Approved by the user on Nov12; see approved_camera_recovery_20261112.json.
No camera matrices, images, paths, RNG or optimizer state are modified here.
"""
from collections import defaultdict

POLICY = 'native_join_15_16_preserve_49_occurrences_v1'
MODES = ('normal', 'reverse', 'nonuniform')
DENSE_INDICES = sorted(list(range(0, 97, 4)) + list(range(1, 48, 2)))


def duplicates(ids):
    groups = defaultdict(list)
    for i, cid in enumerate(ids):
        groups[cid].append(i)
    return [indices for indices in groups.values() if len(indices) > 1]


def exact_join_candidates(target_ids, mode_ids):
    """Retain original exact-ID behavior unless the known join is duplicated.

    Normal and Reverse retain the corresponding temporal occurrence. For a
    Nonuniform view, prefer an explicitly retained original camera over an
    interpolated context camera at that same exact physical identity.
    The repeated odd occurrence 15 can use retained occurrence 16 because its
    camera ID is identical; no neighbouring *different* camera is substituted.
    """
    from qss_core import candidate_index
    if len(target_ids) != 49 or set(mode_ids) != set(MODES):
        raise ValueError('Expected original 49-frame three-mode path')
    if not duplicates(target_ids):
        return candidate_index(target_ids, mode_ids)
    if duplicates(target_ids) != [[15, 16]]:
        raise ValueError('Unreviewed duplicate outside the diagnosed native join')
    if any(len(mode_ids[m]) != 49 for m in MODES):
        raise ValueError('Mode frame count changed')
    if mode_ids['normal'] != target_ids or mode_ids['reverse'] != target_ids[::-1]:
        raise ValueError('Normal/Reverse occurrence provenance changed')
    nonuniform = mode_ids['nonuniform']
    for index, dense in enumerate(DENSE_INDICES):
        if dense % 2 == 0 and nonuniform[index] != target_ids[dense // 2]:
            raise ValueError('Nonuniform retained original camera changed')
    for indices in duplicates(nonuniform):
        if (any(DENSE_INDICES[i] not in (31, 32) for i in indices)
                or nonuniform[indices[0]] != target_ids[15]):
            raise ValueError('Unreviewed Nonuniform duplicate')
    result = []
    for target, cid in enumerate(target_ids):
        row = dict(normal=target, reverse=48-target)
        matches = [i for i, value in enumerate(nonuniform) if value == cid]
        if matches:
            # Exact original occurrence first, then another retained original,
            # then the single exact-identity context allowed by the old mapper.
            row['nonuniform'] = min(matches, key=lambda i: (
                DENSE_INDICES[i] != 2*target,
                DENSE_INDICES[i] % 2 != 0,
                abs(DENSE_INDICES[i]-2*target), i))
        for mode, index in row.items():
            if mode_ids[mode][index] != cid:
                raise ValueError('A candidate changed physical camera identity')
        result.append(row)
    return result
