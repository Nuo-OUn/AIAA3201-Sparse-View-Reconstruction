"""Inspect the deployed scorer or score cached candidate features on CPU."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/campaign'))
from qss_model import QualityHead, predict_scores


def load():
    metadata = json.loads((ROOT / 'models/frame_scorer.json').read_text(encoding='utf-8'))
    state = torch.load(ROOT / 'models/frame_scorer.pt', map_location='cpu', weights_only=True)
    model = QualityHead()
    model.load_state_dict(state['state'], strict=True)
    model.eval()
    return model, state, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inspect', 'score'])
    parser.add_argument('--features', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model, state, metadata = load()

    if args.action == 'inspect':
        print(json.dumps({
            'architecture': metadata['architecture'],
            'parameters': sum(p.numel() for p in model.parameters()),
            'original_checkpoint_sha256': metadata['original_checkpoint_sha256'],
            'fit_scenes': len(metadata['train_scenes']),
            'validation_scenes': len(metadata['validation_scenes']),
        }))
        return

    if args.features is None or args.output is None:
        parser.error('score requires --features and --output')
    if args.output.exists():
        raise FileExistsError('Output already exists')
    features = torch.load(args.features, map_location='cpu', weights_only=True)
    vectors = features['vectors']
    available = features['available'].bool()
    if vectors.shape[-1] != 3848 or vectors.shape[:-1] != available.shape or not torch.isfinite(vectors[available]).all():
        raise ValueError('Invalid features')
    if not available.any(dim=-1).all():
        raise ValueError('A camera has no available candidate')

    scores = predict_scores(model, vectors, state['mean'], state['std'], state['input_mask'])
    scores = scores.masked_fill(~available, -torch.inf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'scores': scores, 'choice': scores.argmax(-1)}, args.output)


if __name__ == '__main__':
    main()
