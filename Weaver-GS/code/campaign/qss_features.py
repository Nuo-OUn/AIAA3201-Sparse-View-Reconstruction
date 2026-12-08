"""Shared train/dev descriptors. Dev path receives no target images or labels."""
import math

import numpy as np
import torch
from gpu_tasks import checked
from qss_core import MODES
from qss_model import descriptor
from qssp_patch import local_patch_features


def encode(extractor, images):
    batches = [extractor(images[i:i + 8]) for i in range(0, len(images), 8)]
    return {key: torch.cat([batch[key] for batch in batches]) for key in ("cls", "patch")}


def photo(frame):
    from PIL import Image
    with Image.open(checked(frame["rgb"])) as image:
        pixels = np.array(image.convert("RGB"), copy=True)
    assert pixels.shape == (480, 720, 3)
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 255


def blur_energy(image):
    gray = image.float().mean(0)
    return float((gray[1:] - gray[:-1]).abs().mean() + (gray[:, 1:] - gray[:, :-1]).abs().mean())


def cameras_of(frames):
    return [frame["camera"] for frame in frames]


def build(extractor, rgb, defects, refs, cameras, mapping, parent_iteration):
    """Input RGB is read-only; only feature embeddings are averaged."""
    assert len(mapping) == len(cameras) == 49 and defects.shape == (49, 3, 480, 720)
    candidates = {mode: encode(extractor, rgb[mode]) for mode in MODES}
    defect_features = encode(extractor, defects)
    reference_cls = encode(extractor, refs)["cls"]
    vectors = torch.zeros(49, 3, 768 * 5 + 8)
    available = torch.zeros(49, 3, dtype=torch.bool)

    endpoint_poses = [torch.tensor(cameras[i]["w2c"]).float() for i in (0, 48)]
    endpoint_centers = [torch.linalg.inv(pose)[:3, 3] for pose in endpoint_poses]
    span = torch.linalg.vector_norm(endpoint_centers[1] - endpoint_centers[0]).clamp_min(1e-6)
    for t, row in enumerate(mapping):
        peers = torch.stack([candidates[mode]["cls"][i] for mode, i in row.items()]).mean(0)
        pose = torch.tensor(cameras[t]["w2c"]).float()
        intrinsics = torch.tensor(cameras[t]["K"]).float()
        center = torch.linalg.inv(pose)[:3, 3]
        distances = [torch.linalg.vector_norm(center - endpoint) for endpoint in endpoint_centers]
        nearest = 0 if distances[0] <= distances[1] else 1
        rotation = pose[:3, :3] @ endpoint_poses[nearest][:3, :3].T
        angle = torch.acos(((rotation.trace() - 1) / 2).clamp(-1, 1)) / math.pi
        for mode, frame in row.items():
            position = frame / 48
            extras = torch.tensor([
                position, 1 - position, min(position, 1 - position), parent_iteration / 30000,
                float(intrinsics[0, 0] / 720), float(intrinsics[1, 1] / 480),
                float(min(distances) / span), float(angle),
            ])
            index = MODES.index(mode)
            vectors[t, index] = descriptor(candidates[mode]["cls"][frame], defect_features["cls"][t],
                                           reference_cls[nearest], extras, peers)
            available[t, index] = True

    local = local_patch_features(candidates, defect_features, mapping)
    return dict(vectors=vectors, patch_vectors=torch.cat([vectors[:, :, -8:], local], dim=-1),
                available=available, compatibility=torch.zeros(49, 3, 3), support=[],
                candidate_indices=mapping, features_use_GT=False, pixels_modified=False)

