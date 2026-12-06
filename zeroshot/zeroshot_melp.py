"""MELP zero-shot predictions in the format of zeroshot_bootstrap.py (run from zeroshot/).

Uses the authors' full model (HF xjc1022/MELP-repro, MELP PR #6; local copy in
baselines/melp/weights_repro) with its own tokenizer, CKEPE prompts and class embedding
(MELPModel.zeroshot_weights), and scores = cosine(ECG, class), as in MELP's
scripts/hf/eval_zeroshot_hf.py and scripts/zeroshot/test_zeroshot.py. Inputs are the cached
downstream test arrays with the MERL-style preprocessing, which is also MELP's own (min-max,
aVL/aVF swap). Writes <repo>/experiments/zeroshot/<tag>/<set>.npz for
`zeroshot_bootstrap.py boot`.

Needs the melp venv (Python 3.10, fairseq_signals_backbone):
  HF_HUB_OFFLINE=1 <melp-env>/bin/python zeroshot_melp.py --model ../baselines/melp/weights_repro --tag melp_repro
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'zeroshot'
sys.path.insert(0, str(ROOT / 'finetune'))
from cache_downstream import TASKS, merl_style  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', default='melp_repro')
    ap.add_argument('--data-root', default=ROOT.parent / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--batch-size', default=128, type=int)
    a = ap.parse_args()
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    prompts = json.load(open(Path(a.model) / 'prompts' / 'CKEPE_prompt.json'))
    out = OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for task, (_, sub, name) in TASKS.items():
        x = np.load(a.data_root / 'cache' / f'{task}_test_x.npy', mmap_mode='r')
        gt = np.load(a.data_root / 'cache' / f'{task}_test_y.npy')
        csv = ROOT / 'finetune' / 'data_split' / sub / f'{name}_test.csv'
        classes = list(pd.read_csv(csv, nrows=1).columns[-gt.shape[1]:])
        w = model.zeroshot_weights(tok, [prompts[c] for c in classes])
        with torch.no_grad():
            pred = np.concatenate([
                (model.encode_ecg(torch.from_numpy(merl_style(np.asarray(x[s:s + a.batch_size]))).cuda()) @ w)
                .float().cpu().numpy() for s in range(0, len(x), a.batch_size)])
        np.savez(out / f'{name}.npz', pred=pred, gt=gt, classes=np.array(classes))
        auc = 100 * np.mean([roc_auc_score(gt[:, i], pred[:, i]) for i in range(gt.shape[1])])
        print(f'{a.tag} {name}: AUROC {auc:.2f}', flush=True)
    with open(out / 'ckpt.json', 'w') as f:
        json.dump({'model': str(Path(a.model).resolve()),
                   'source': 'HF xjc1022/MELP-repro @ c1ad3dd6d008414441555ec292203d7a2ea7170c'}, f)


if __name__ == '__main__':
    main()
