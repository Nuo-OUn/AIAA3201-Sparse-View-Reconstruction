"""Frozen camera, fusion and sampling policies. No GT or quality input."""
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F

def camera_id(c):
    payload = {
        key: np.asarray(getattr(c, key), dtype=np.float64).tolist()
        for key in ("K", "w2c")
    }
    payload.update(width=int(c.width), height=int(c.height))
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def mode_views(normal):
    from scipy.spatial.transform import Rotation, Slerp

    assert len(normal) == 49
    dense = []
    for left, right in zip(normal, normal[1:]):
        left_pose = np.linalg.inv(left.w2c)
        right_pose = np.linalg.inv(right.w2c)
        rotations = Rotation.from_matrix(np.stack([left_pose[:3, :3], right_pose[:3, :3]]))
        midpoint = np.eye(4)
        midpoint[:3, :3] = Slerp([0, 1], rotations)([0.5]).as_matrix()[0]
        midpoint[:3, 3] = (left_pose[:3, 3] + right_pose[:3, 3]) / 2
        dense.extend([left, left._replace(w2c=np.linalg.inv(midpoint))])
    dense.append(normal[-1])

    # Even positions are original cameras. Odd positions add context in the first half.
    indices = sorted([*range(0, 97, 4), *range(1, 48, 2)])
    assert len(indices) == len(set(indices)) == 49
    return dict(normal=normal, reverse=normal[::-1], nonuniform=[dense[i] for i in indices])


def fuse(images, tau=.05):
    """Fuse up to three RGB observations. Confidence measures agreement across modes."""
    count = len(images)
    assert 1 <= count <= 3 and images.shape[-1] == 3 and torch.isfinite(images).all()
    if count == 1:
        return images[0].clone(), torch.ones_like(images[0, ..., 0]), dict(raw_confidence_mean=1., modes=1)

    center = images.mean(dim=0) if count == 2 else images.median(dim=0).values
    distance = (images - center).abs().mean(-1)
    weights = torch.exp(-distance / tau).clamp_min(1e-6)
    weights = weights / weights.sum(0, keepdim=True)
    result = (weights[..., None] * images).sum(0)

    pairwise = [(images[i] - images[j]).abs().mean(-1) for i in range(count) for j in range(i)]
    disagreement = torch.stack(pairwise).mean(0)
    confidence = torch.exp(-disagreement / tau).clamp(.05, 1.)
    raw_mean = confidence.mean()
    confidence = confidence / raw_mean
    normalized_mean = float(confidence.mean())
    assert abs(normalized_mean - 1) < 1e-5
    return result, confidence, dict(
        modes=count,
        disagreement_mean=float(disagreement.mean()),
        raw_confidence_mean=float(raw_mean),
        normalized_weight_mean=normalized_mean,
    )


def weighted_loss(image, target, confidence, lambda_dssim):
    from utils.loss_utils import create_window

    image = image[None]
    target = target[None]
    weight = confidence.to(image.device, image.dtype)[None, None]
    assert torch.isfinite(weight).all() and bool((weight >= 0).all())
    weight = weight / weight.mean()
    window = create_window(11, 3).to(image)

    def local_mean(tensor):
        return F.conv2d(tensor, window, padding=5, groups=3)

    mu_image = local_mean(image)
    mu_target = local_mean(target)
    mu_image_sq = mu_image.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_product = mu_image * mu_target
    var_image = local_mean(image * image) - mu_image_sq
    var_target = local_mean(target * target) - mu_target_sq
    cov = local_mean(image * target) - mu_product
    ssim = ((2 * mu_product + .01**2) * (2 * cov + .03**2)) / (
        (mu_image_sq + mu_target_sq + .01**2) * (var_image + var_target + .03**2)
    )
    return (1 - lambda_dssim) * ((image - target).abs() * weight).mean() + lambda_dssim * ((1 - ssim) * weight).mean()


def select_row(row, arm, visit):
    modes = sorted(row['variants'])
    if arm == 'A':
        mode = 'normal'
    elif arm == 'B':
        mode = modes[visit % len(modes)]
    else:
        mode = 'fused'
    return dict(
        cam_info=row['cam_info'],
        image=row['fused'] if arm == 'C' else row['variants'][mode],
        confidence=row.get('confidence') if arm == 'C' else None,
        camera_id=row['camera_id'],
        mode=mode,
    )
