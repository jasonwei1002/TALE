"""Extract frozen-encoder features for linear probing (run from finetune/).

Reads the raw downstream cache written by cache_downstream.py, applies the encoder's
own preprocessing (all four methods use the MERL-style min-max + aVL/aVF swap), runs the
encoder in eval mode (fp32, no grad) and writes
  <data-root>/features/<tag>/{task}_{split}.npy   float32 (N, D)
Encoders are frozen and deterministic in eval mode (no dropout/BN updates), so caching
features gives the same linear probe as running the encoder every epoch.

  python extract_features.py --method tale    --ckpt ../checkpoints/tale_vit_small_ecg_encoder.pth --tag tale
  python extract_features.py --method jepa    --ckpt ../checkpoints/jepa_vit_small_stage1.pt --tag jepa_stage1
  python extract_features.py --method merl    --ckpt ../baselines/merl/weights/res18_best_encoder.pth --tag merl
  python extract_features.py --method supreme --ckpt ../baselines/supreme/weights/best_model.pth --tag supreme
MELP needs its own environment: see extract_features_melp.py.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from cache_downstream import TASKS, merl_style
from models.resnet1d import ResNet18
from models.vit1d import vit_small
from models.supreme_vit1d import vit_tiny as supreme_vit_tiny

SPLITS = ('train', 'val', 'test')


def _state(ckpt):
    if isinstance(ckpt, dict):
        for k in ('state_dict', 'model_state_dict'):
            if k in ckpt:
                return ckpt[k]
    return ckpt


def _load(model, sd, allowed_missing):
    res = model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not k.startswith(allowed_missing)]
    assert not bad, f'missing encoder weights: {bad[:5]}'
    print('unexpected keys ignored:', len(res.unexpected_keys))


def build(method, ckpt_path):
    """Returns (encoder, fn: preprocessed batch -> features)."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if method in ('tale', 'jepa'):
        model = vit_small(num_classes=0)   # num_classes=0: forward returns mean-pooled tokens
        sd = _state(ckpt)
        if method == 'jepa':               # Stage-1 checkpoint: take the EMA target encoder
            sd = sd.get('model', sd)
            sd = {k[len('target_encoder.'):]: v for k, v in sd.items() if k.startswith('target_encoder.')}
        # attentive_pooler is unused by forward() (mean pooling) and absent from Stage-1
        _load(model, sd, ('head', 'linear', 'attentive_pooler'))
        return model, model
    if method == 'merl':
        model = ResNet18(num_classes=1)
        sd = {k: v for k, v in _state(ckpt).items() if not k.startswith('linear.')}
        _load(model, sd, ('linear',))
        model.linear = torch.nn.Identity()  # features = global-average-pooled layer4 (512-d)
        return model, model
    if method == 'supreme':
        # official finetune: vit_tiny, patch 125, weights from 'ecg_encoder_state_dict';
        # their head is applied per token then averaged == linear head on mean-pooled tokens
        model = supreme_vit_tiny(num_leads=12, patch_size=125)
        _load(model, ckpt['ecg_encoder_state_dict'], ('head',))
        return model, lambda x: model(x).mean(dim=1)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['tale', 'jepa', 'merl', 'supreme'])
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--data-root', default=Path(__file__).resolve().parents[2] / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--batch-size', default=256, type=int)
    a = ap.parse_args()

    model, fn = build(a.method, a.ckpt)
    model = model.cuda().eval()
    out = a.data_root / 'features' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for task in TASKS:
            for split in SPLITS:
                x = np.load(a.data_root / 'cache' / f'{task}_{split}_x.npy', mmap_mode='r')
                feats = []
                for s in range(0, len(x), a.batch_size):
                    b = torch.from_numpy(merl_style(np.asarray(x[s:s + a.batch_size]))).cuda()
                    feats.append(fn(b).float().cpu().numpy())
                feats = np.concatenate(feats)
                np.save(out / f'{task}_{split}.npy', feats)
                print(f'{a.tag} {task} {split}: {feats.shape}', flush=True)


if __name__ == '__main__':
    main()
