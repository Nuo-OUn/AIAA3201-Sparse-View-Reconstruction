"""Camera sampling, paired augmentation and diffusion targets used by native training."""
import random

import numpy as np


def modes(length):
    """Return the 49 real-frame indices of each trajectory, including both anchors."""
    if length < 60:
        raise ValueError('Need >=60 distinct real frames, never interpolate GT')

    normal = np.linspace(0, length - 1, 49).round().astype(int)
    # Three common interior cameras are required for cross-trajectory comparisons.
    chosen = {0, length - 1, int(normal[9]), int(normal[23]), int(normal[38])}
    proposed = np.rint(np.linspace(0, 1, 49) ** 1.45 * (length - 1)).astype(int)
    # Quantization may repeat indices. Fill remaining slots near 30% of the clip.
    fill_order = np.argsort(np.abs(np.linspace(0, 1, length) - .3))
    for candidates in (proposed, fill_order):
        for index in candidates:
            if len(chosen) == 49:
                break
            chosen.add(int(index))

    nonuniform = np.asarray(sorted(chosen))
    assert len(nonuniform) == 49 and len(set(normal)) == 49
    assert nonuniform[0] == normal[0] and nonuniform[-1] == normal[-1]
    assert not np.array_equal(normal, nonuniform)
    assert len(set(normal[1:-1]) & set(nonuniform[1:-1])) >= 3
    return {'normal': normal.tolist(), 'reverse': normal[::-1].tolist(),
            'nonuniform': nonuniform.tolist()}


def schedule(pair_ids, seed=20261023):
    count = len(pair_ids)
    assert count >= 16 and count % 4 == 0 and len(set(pair_ids)) == count
    rng = random.Random(seed)
    rows = []
    for repeat in range(20):
        order = list(pair_ids)
        rng.shuffle(order)
        augmentation = 'reverse' if repeat % 2 == 0 else 'nonuniform'
        for pair in order:
            rows.append(dict(
                update=len(rows) + 1, pair=pair, repeat=repeat, augmentation=augmentation,
                timestep=rng.randrange(1000),
                noise_seeds=[rng.randrange(2**31), rng.randrange(2**31)],
                text_dropout=rng.random() < .1, receiver=len(rows) % 2,
            ))
    return rows


def common_indices(first, second):
    if len(first) != 49 or len(second) != 49 or len(set(first)) != 49 or len(set(second)) != 49:
        raise ValueError('49 distinct physical camera IDs required per sequence')
    common = sorted(set(first[1:-1]) & set(second[1:-1]))
    if len(common) < 3:
        raise ValueError('Fewer than three common non-reference cameras')
    return [first.index(x) for x in common], [second.index(x) for x in common], common


def noisy_target(clean, noise, alpha, prediction_type):
    import torch

    alpha = torch.as_tensor(alpha, device=clean.device, dtype=torch.float32)
    sample = alpha.sqrt() * clean.float() + (1 - alpha).sqrt() * noise.float()
    if prediction_type == 'v_prediction':
        target = alpha.sqrt() * noise.float() - (1 - alpha).sqrt() * clean.float()
    elif prediction_type == 'epsilon':
        target = noise.float()
    elif prediction_type == 'sample':
        target = clean.float()
    else:
        raise ValueError(prediction_type)
    return sample.to(clean.dtype), target


def clean_estimate(z, prediction, alpha, prediction_type):
    import torch

    alpha = torch.as_tensor(alpha, device=z.device, dtype=torch.float32)
    if prediction_type == 'v_prediction':
        return alpha.sqrt() * z.float() - (1 - alpha).sqrt() * prediction.float()
    if prediction_type == 'epsilon':
        return (z.float() - (1 - alpha).sqrt() * prediction.float()) / alpha.sqrt()
    if prediction_type == 'sample':
        return prediction.float()
    raise ValueError(prediction_type)


def consistency(rgb_a, rgb_b, ids_a, ids_b):
    positions_a, positions_b, camera_ids = common_indices(ids_a, ids_b)
    return (rgb_a[positions_a] - rgb_b[positions_b]).abs().mean(), camera_ids
