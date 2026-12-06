"""Cache the downstream ECGs once as raw arrays for feature extraction.

For every task/split in data_split/ this writes, under <data-root>/cache/:
  {task}_{split}_x.npy  float32 (N, 12, 5000): raw signal after the same truncation /
                        zero-padding as ECGDataset, *before* normalisation, file lead order
  {task}_{split}_y.npy  uint8 (N, C) labels, row order = csv order
Encoder-specific preprocessing (e.g. MERL-style min-max + aVL/aVF swap, see
merl_style()) is applied at feature-extraction time.
Run from finetune/:  python cache_downstream.py
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset

# task -> (dataset family, split dir, csv prefix)
TASKS = {
    'ptbxl-super': ('ptbxl', 'ptbxl/super_class', 'ptbxl_super_class'),
    'ptbxl-sub': ('ptbxl', 'ptbxl/sub_class', 'ptbxl_sub_class'),
    'ptbxl-form': ('ptbxl', 'ptbxl/form', 'ptbxl_form'),
    'ptbxl-rhythm': ('ptbxl', 'ptbxl/rhythm', 'ptbxl_rhythm'),
    'icbeb': ('icbeb', 'icbeb', 'icbeb'),
    'chapman': ('chapman', 'chapman', 'chapman'),
}
LABEL_START = {'ptbxl': 6, 'icbeb': 7, 'chapman': 3}


def merl_style(x):
    """ECGDataset preprocessing: per-record min-max to [0, 1], swap leads 4/5 (aVL/aVF)."""
    x = (x - x.min(axis=(-2, -1), keepdims=True)) / (
        x.max(axis=(-2, -1), keepdims=True) - x.min(axis=(-2, -1), keepdims=True) + 1e-8)
    x = x.copy()
    x[..., [4, 5], :] = x[..., [5, 4], :]
    return x


class RawECG(Dataset):
    def __init__(self, family, root, csv):
        self.family, self.root = family, str(root)
        col = {'ptbxl': 'filename_hr', 'icbeb': 'filename', 'chapman': 'ecg_path'}[family]
        self.paths = csv[col].astype(str).tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        if self.family == 'ptbxl':
            ecg = wfdb.rdsamp(os.path.join(self.root, p))[0].T[:, :5000]
        elif self.family == 'icbeb':
            ecg = wfdb.rdsamp(os.path.join(self.root, p))[0].T[:, :2500]
            ecg = np.pad(ecg, ((0, 0), (0, 2500)), 'constant', constant_values=0)[:, :5000]
        else:
            path = p if (os.path.isabs(p) and os.path.exists(p)) else os.path.join(self.root, p.lstrip(os.sep))
            ecg = loadmat(path)['val'].astype(np.float32)[:, :5000]
        return torch.from_numpy(np.ascontiguousarray(ecg, dtype=np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=Path(__file__).resolve().parents[2] / 'datasets' / 'finetune', type=Path)
    ap.add_argument('--split-root', default=Path(__file__).resolve().parent / 'data_split', type=Path)
    ap.add_argument('--workers', default=8, type=int)
    ap.add_argument('--tasks', nargs='*', default=list(TASKS))
    a = ap.parse_args()
    out = a.data_root / 'cache'
    out.mkdir(exist_ok=True)
    roots = {'ptbxl': a.data_root / 'ptbxl', 'icbeb': a.data_root / 'icbeb', 'chapman': a.data_root}
    for task in a.tasks:
        family, sdir, prefix = TASKS[task]
        for split in ('train', 'val', 'test'):
            fx, fy = out / f'{task}_{split}_x.npy', out / f'{task}_{split}_y.npy'
            if fx.exists() and fy.exists():
                print('skip', fx.name)
                continue
            csv = pd.read_csv(a.split_root / sdir / f'{prefix}_{split}.csv')
            y = csv.iloc[:, LABEL_START[family]:].values.astype(np.uint8)
            x = np.lib.format.open_memmap(str(fx) + '.tmp', mode='w+', dtype=np.float32,
                                          shape=(len(csv), 12, 5000))
            loader = DataLoader(RawECG(family, roots[family], csv), batch_size=64,
                                num_workers=a.workers, shuffle=False)
            i = 0
            for b in loader:
                x[i:i + len(b)] = b.numpy()
                i += len(b)
            x.flush()
            del x
            os.replace(str(fx) + '.tmp', fx)
            np.save(fy, y)
            print(f'{task} {split}: {len(csv)} records', flush=True)


if __name__ == '__main__':
    main()
