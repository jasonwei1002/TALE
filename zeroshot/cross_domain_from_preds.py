"""Table IV zero-shot cross-domain cells from saved per-sample zero-shot predictions (run from zeroshot/).

Protocol of MERL: average the target-set zero-shot AUROC over the target classes that overlap
with the source categories (see cross_domain_map.py). Predictions are read
from <repo>/experiments/zeroshot/<tag>/<set>.npz written by zeroshot_bootstrap.py predict or
zeroshot_melp.py, so it works for any model whose predictions are saved (e.g. MELP).

  python cross_domain_from_preds.py --tags tale melp_repro
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from cross_domain_map import CROSS_DOMAIN_OVERLAPS

OUT = Path(__file__).resolve().parents[1] / 'experiments' / 'zeroshot'
# Table IV column order
CELLS = [('ptbxl_super_class', 'icbeb'), ('ptbxl_super_class', 'chapman'), ('icbeb', 'ptbxl_super_class'),
         ('icbeb', 'chapman'), ('chapman', 'ptbxl_super_class'), ('chapman', 'icbeb')]


def cells(tag):
    res = []
    for src, tgt in CELLS:
        d = np.load(OUT / tag / f'{tgt}.npz')
        cls = list(d['classes'])
        aucs = [roc_auc_score(d['gt'][:, cls.index(c)], d['pred'][:, cls.index(c)])
                for c in CROSS_DOMAIN_OVERLAPS[(src, tgt)]]
        res.append(100 * np.mean(aucs))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    a = ap.parse_args()
    print(f'{"tag":<14s}' + ''.join(f'{s[:5]}->{t[:5]:<7s}' for s, t in CELLS) + 'average')
    for t in a.tags:
        r = cells(t)
        print(f'{t:<14s}' + ''.join(f'{v:<14.2f}' for v in r) + f'{np.mean(r):.2f}')


if __name__ == '__main__':
    main()
