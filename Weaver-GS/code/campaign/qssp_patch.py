from qss_core import MODES
import torch
import torch.nn.functional as F
def local_patch_features(candidate_features, defect_features, mapping):
    features = torch.zeros(49, 3, 96)
    for t, row in enumerate(mapping):
        peers = torch.stack([candidate_features[m]['patch'][i] for m, i in row.items()]).mean(0)
        peers = torch.nn.functional.normalize(peers, dim=-1)
        for mode, index in row.items():
            candidate = candidate_features[mode]['patch'][index]
            distances = torch.stack([
                1 - (candidate * defect_features['patch'][t]).sum(-1),
                1 - (candidate * peers).sum(-1),
            ]).reshape(2, 24, 36)
            # Each 6x6 patch block is one of 4x6 spatial cells.
            cells = distances.reshape(2, 4, 6, 6, 6).permute(0, 1, 3, 2, 4).reshape(2, 24, 36)
            features[t, MODES.index(mode)] = torch.stack([
                cells.mean(-1), torch.quantile(cells, .9, dim=-1)
            ], dim=-1).flatten()
    assert torch.isfinite(features).all()
    return features

