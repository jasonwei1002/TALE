"""MELP features for linear probing, matching MELP's own probe (SSLFineTuner):
backbone in eval mode, feats = ecg_encoder.ext_ecg_emb(ecg) (attentional pool -> LN -> mean, 256-d),
same MERL-style preprocessing as the other methods.

Needs Python 3.10 (fairseq_signals_backbone breaks on 3.12): run with the separate venv
  <melp-env>/bin/python extract_features_melp.py --ckpt ../baselines/melp/weights --tag melp
The authors' full re-trained model (HF xjc1022/MELP-repro, MELP PR #6) has no ext_ecg_emb; the
same feature is computed from its modules (see ext_ecg_emb below):
  <melp-env>/bin/python extract_features_melp.py --ckpt ../baselines/melp/weights_repro --tag melp_repro
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

from cache_downstream import TASKS, merl_style


def ext_ecg_emb(enc, ecg):
    """Official MELP probe feature: attentional pool -> LN -> mean over queries (before proj_contrast)."""
    if hasattr(enc, 'ext_ecg_emb'):
        return enc.ext_ecg_emb(ecg)
    x = enc.ecg_encoder(source=ecg.float(), mask=False, features_only=True)['x'].float()
    return enc.ln_contrast(enc.attn_pool_contrast(x)).mean(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='local copy of HF fuyingw/MELP_Encoder or xjc1022/MELP-repro')
    ap.add_argument('--tag', default='melp')
    ap.add_argument('--data-root', default=Path(__file__).resolve().parents[2] / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--batch-size', default=128, type=int)
    a = ap.parse_args()
    model = AutoModel.from_pretrained(a.ckpt, trust_remote_code=True, torch_dtype=torch.float32)
    enc = model.ecg_encoder.cuda().eval()
    out = a.data_root / 'features' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for task in TASKS:
            for split in ('train', 'val', 'test'):
                x = np.load(a.data_root / 'cache' / f'{task}_{split}_x.npy', mmap_mode='r')
                feats = [ext_ecg_emb(enc, torch.from_numpy(merl_style(np.asarray(x[s:s + a.batch_size]))).cuda())
                         .float().cpu().numpy() for s in range(0, len(x), a.batch_size)]
                feats = np.concatenate(feats)
                np.save(out / f'{task}_{split}.npy', feats)
                print(f'{a.tag} {task} {split}: {feats.shape}', flush=True)


if __name__ == '__main__':
    main()
