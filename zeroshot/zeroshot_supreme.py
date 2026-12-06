"""SuPreME zero-shot predictions in the format of zeroshot_bootstrap.py (run from zeroshot/).

Uses the authors' full model (baselines/supreme/weights/best_model.pth, 'model_state_dict':
ViT-tiny ECG encoder, MedCPT text encoder, projection heads and the Cardiac Fusion Network)
with SuPreME's own model code (baselines/supreme/code) and its released zero-shot prompts
(HF dataset mingscai/SuPreME, zeroshot/eval_prompt.json; local copy in
baselines/supreme/hf_dataset). Scores follow SuPreME.forward in eval mode: patch-level ECG
embeddings and the projected prompt embeddings go through the CFN, and the logits are
averaged over its output dimension (the sigmoid of the official evaluator is monotonic and
omitted). The text side is computed once per test set instead of once per batch.
Inputs are the cached downstream test arrays with the MERL-style preprocessing, which is
also SuPreME's own (min-max, aVL/aVF swap, ICBEB first 2500 samples zero-padded).

Note: the official scripts/evaluate.py loads the DDP checkpoint with strict=False without
removing the 'module.' prefix, which silently leaves the model at random initialisation;
here the prefix is removed and the load is checked.

  HF_HUB_OFFLINE=1 python zeroshot_supreme.py --tag supreme_repro
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'zeroshot'
SUP = ROOT / 'baselines' / 'supreme'
sys.path.insert(0, str(ROOT / 'finetune'))
from cache_downstream import TASKS, merl_style  # noqa: E402

NET = {'ecg_model': 'vit_tiny', 'num_leads': 12, 'patch_size': 125, 'num_classes': 295,
       'text_model': 'ncbi/MedCPT-Query-Encoder', 'freeze_layers': 12, 'feature_dim': 768,
       'dropout': 0.1, 'projection_head': {'mlp_hidden_size': 256, 'projection_size': 256}}   # configs/vit.yaml


def load_model(ckpt, device):
    sys.path.insert(0, str(SUP / 'code'))
    from models.supreme import SuPreME
    model = SuPreME(device=device, network_config=NET)
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict']
    sd = {k.removeprefix('module.'): v for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    # position_ids is a non-persistent buffer in current transformers
    missing = [k for k in res.missing_keys if not k.endswith('position_ids')]
    unexpected = [k for k in res.unexpected_keys if not k.endswith('position_ids')]
    assert not missing and not unexpected, (missing, unexpected)
    # its _tokenize calls batch_encode_plus (removed in current transformers); same arguments
    model._tokenize = lambda text: model.tokenizer(text, add_special_tokens=True, truncation=True, max_length=256,
                                                   padding='max_length', return_tensors='pt')
    return model.to(device).eval()


@torch.no_grad()
def class_emb(model, texts, device):
    tok = model._tokenize(texts)
    t = model.get_text_emb(tok.input_ids.to(device), tok.attention_mask.to(device))
    return normalize(model.proj_t(t), dim=-1)


@torch.no_grad()
def scores(model, x, t):
    e = normalize(model.ext_ecg_emb(x), dim=-1)
    return model.tqn(e, t).mean(dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=SUP / 'weights' / 'best_model.pth', type=Path)
    ap.add_argument('--prompts', default=SUP / 'hf_dataset' / 'zeroshot' / 'eval_prompt.json', type=Path)
    ap.add_argument('--tag', default='supreme_repro')
    ap.add_argument('--data-root', default=ROOT.parent / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--batch-size', default=128, type=int)
    ap.add_argument('--check-only', action='store_true', help='load weights and prompts, no forward pass')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() and not a.check_only else 'cpu'
    model = load_model(a.ckpt, device)
    prompts = json.load(open(a.prompts))
    out = OUT / a.tag
    for task, (_, sub, name) in TASKS.items():
        gt = np.load(a.data_root / 'cache' / f'{task}_test_y.npy')
        csv = ROOT / 'finetune' / 'data_split' / sub / f'{name}_test.csv'
        classes = list(pd.read_csv(csv, nrows=1).columns[-gt.shape[1]:])
        texts = [prompts[c] for c in classes]
        if a.check_only:
            print(f'{name}: {len(classes)} classes, {len(gt)} test records, e.g. {classes[0]} -> {texts[0]!r}')
            continue
        out.mkdir(parents=True, exist_ok=True)
        x = np.load(a.data_root / 'cache' / f'{task}_test_x.npy', mmap_mode='r')
        t = class_emb(model, texts, device)
        pred = np.concatenate([
            scores(model, torch.from_numpy(merl_style(np.asarray(x[s:s + a.batch_size]))).float().to(device), t)
            .float().cpu().numpy() for s in range(0, len(x), a.batch_size)])
        np.savez(out / f'{name}.npz', pred=pred, gt=gt, classes=np.array(classes))
        auc = 100 * np.mean([roc_auc_score(gt[:, i], pred[:, i]) for i in range(gt.shape[1])])
        print(f'{a.tag} {name}: AUROC {auc:.2f}', flush=True)
    if not a.check_only:
        with open(out / 'ckpt.json', 'w') as f:
            json.dump({'ckpt': str(a.ckpt.resolve()), 'prompts': str(a.prompts.resolve()),
                       'source': 'github.com/mingscai/SuPreME @ e997ccb; HF mingscai/SuPreME'}, f)


if __name__ == '__main__':
    main()
