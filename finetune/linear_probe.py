"""Linear probing on cached frozen features (run from finetune/ after extract_features.py).

Default protocol (MERL ICML 2024 appendix Table 11, applied identically to every method):
  linear head on frozen features, AdamW lr 1e-3, wd 1e-4, batch 16, 100 epochs,
  cosine annealing per step with 5 linear warm-up steps, BCE loss;
  reported number = test macro-AUROC at the epoch with the best validation AUROC.
The 1%/10% subsets use the same train_test_split(random_state=split_seed) as ECGDataset.
All seeds are trained at once as one stacked head: AdamW is element-wise and each seed
has its own initialisation and batch order, so this equals separate runs.

--schedule legacy reproduces MERL's official finetune/main_single.py (Adam + MultiStepLR([40], 0.1)
stepped every iteration and every epoch, i.e. lr 1e-3 for 40 steps then 1e-4).

  python linear_probe.py --tag tale            # 6 tasks x 3 ratios x 5 seeds
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from cache_downstream import TASKS


def macro_auc(y, logits):
    return 100 * roc_auc_score(y, logits, average='macro')


def probe(xtr, ytr, xva, yva, xte, yte, seeds, a):
    dev = 'cuda'
    S, D, C = len(seeds), xtr.shape[1], ytr.shape[1]
    Xtr, Ytr = torch.from_numpy(xtr).to(dev), torch.from_numpy(ytr).float().to(dev)
    Xva, Xte = torch.from_numpy(xva).to(dev), torch.from_numpy(xte).to(dev)
    # per-seed nn.Linear default init, stacked
    W, b, gens = [], [], []
    for s in seeds:
        torch.manual_seed(s)
        lin = torch.nn.Linear(D, C)
        W.append(lin.weight.data.t().clone())
        b.append(lin.bias.data.clone())
        g = torch.Generator(device='cpu')
        g.manual_seed(s)
        gens.append(g)
    W = torch.stack(W).to(dev).requires_grad_()       # (S, D, C)
    b = torch.stack(b).to(dev).requires_grad_()       # (S, C)
    n = len(Xtr)
    steps_per_epoch = math.ceil(n / a.batch_size)
    total = steps_per_epoch * a.epochs
    if a.schedule == 'legacy':
        opt = torch.optim.Adam([W, b], lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[40], gamma=0.1)
    else:
        opt = torch.optim.AdamW([W, b], lr=a.lr, weight_decay=a.wd)
        warm = a.warmup_steps

        def lr_at(t):  # t = number of completed steps
            if t < warm:
                return (t + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    hist = {'val': [], 'test': []}
    best_lt = None   # test logits at each seed's best-val epoch (--save-logits)
    for ep in range(a.epochs):
        perms = torch.stack([torch.randperm(n, generator=g) for g in gens]).to(dev)  # (S, n)
        for st in range(steps_per_epoch):
            idx = perms[:, st * a.batch_size:(st + 1) * a.batch_size]              # (S, B)
            logits = torch.bmm(Xtr[idx], W) + b[:, None]                            # (S, B, C)
            # sum over seeds of each seed's mean BCE -> independent gradients per seed
            loss = F.binary_cross_entropy_with_logits(logits, Ytr[idx], reduction='none').mean((1, 2)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if a.schedule == 'legacy':
            sched.step()  # MERL's main_single.py also steps once per epoch
        with torch.no_grad():
            lv = (torch.einsum('nd,sdc->snc', Xva, W) + b[:, None]).cpu().numpy()
            lt = (torch.einsum('nd,sdc->snc', Xte, W) + b[:, None]).cpu().numpy()
        hist['val'].append([macro_auc(yva, lv[i]) for i in range(S)])
        hist['test'].append([macro_auc(yte, lt[i]) for i in range(S)])
        if a.save_logits:
            vs = np.array(hist['val'])
            better = vs[-1] > vs[:-1].max(0) if ep else np.ones(S, bool)  # same argmax rule as below
            best_lt = lt.copy() if best_lt is None else np.where(better[:, None, None], lt, best_lt)
    v, t = np.array(hist['val']), np.array(hist['test'])                            # (E, S)
    rows = []
    for i, s in enumerate(seeds):
        e = int(np.argmax(v[:, i]))
        rows.append(dict(seed=s, best_val_epoch=e, val_auc=v[e, i], test_auc=t[e, i],
                         test_last=t[-1, i], test_max=t[:, i].max()))
    return (rows, best_lt) if a.save_logits else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--tasks', nargs='*', default=list(TASKS))
    ap.add_argument('--ratios', nargs='*', type=int, default=[1, 10, 100])
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--split-seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup-steps', type=int, default=5)
    ap.add_argument('--schedule', default='cosine', choices=['cosine', 'legacy'])
    ap.add_argument('--save-logits', action='store_true',
                    help='also save test logits at the best-val epoch per seed (<out>/<tag>__<protocol>.npz)')
    ap.add_argument('--data-root', default=Path(__file__).resolve().parents[2] / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--out', default=Path(__file__).resolve().parents[1] / 'experiments' / 'linear_probe', type=Path)
    a = ap.parse_args()
    fdir, cdir = a.data_root / 'features' / a.tag, a.data_root / 'cache'
    a.out.mkdir(parents=True, exist_ok=True)
    proto = f'{a.schedule}_ep{a.epochs}_lr{a.lr:g}_bs{a.batch_size}'
    out_csv = a.out / f'{a.tag}__{proto}.csv'
    rows, logits = [], {}
    for task in a.tasks:
        f = {s: np.load(fdir / f'{task}_{s}.npy').astype(np.float32) for s in ('train', 'val', 'test')}
        y = {s: np.load(cdir / f'{task}_{s}_y.npy') for s in ('train', 'val', 'test')}
        for r in a.ratios:
            idx = np.arange(len(f['train']))
            if r != 100:  # same subset as ECGDataset(ratio=r, split_seed=...)
                idx, _ = train_test_split(idx, train_size=r / 100, random_state=a.split_seed)
            t0 = time.time()
            res = probe(f['train'][idx], y['train'][idx], f['val'], y['val'], f['test'], y['test'], a.seeds, a)
            if a.save_logits:
                res, logits[f'{task}_{r}'] = res
                np.savez_compressed(a.out / f'{a.tag}__{proto}.npz', **logits)
            for row in res:
                rows.append(dict(tag=a.tag, protocol=proto, task=task, ratio=r, n_train=len(idx), **row))
            m = np.array([x['test_auc'] for x in res])
            print(f'{a.tag} {task} {r}%: test@bestval {m.mean():.2f} ± {m.std(ddof=1) if len(m) > 1 else 0:.2f}'
                  f'  ({time.time() - t0:.0f}s)', flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
    print('saved', out_csv)


if __name__ == '__main__':
    main()
