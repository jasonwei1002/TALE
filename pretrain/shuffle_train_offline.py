"""Rewrite train.npy / train.csv in one fixed random order (train_shuf.npy / train_shuf.csv).

With the file already in random order, training can read contiguous blocks of records
(see BlockShuffleSampler in utils/utils_dataset.py) instead of random single records:
train.npy (85 GB) usually does not fit in the page cache, and random 120 KB reads are
much slower than the GPU. Run once from pretrain/:  python shuffle_train_offline.py
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import DATASETS_ROOT

p = argparse.ArgumentParser()
p.add_argument('--data-dir', default=str(DATASETS_ROOT / 'pretrain'))
p.add_argument('--seed', type=int, default=42)
p.add_argument('--segment', type=int, default=32768, help='output rows buffered in RAM per pass')
p.add_argument('--threads', type=int, default=12)
a = p.parse_args()

src_npy = os.path.join(a.data_dir, 'train.npy')
src_csv = os.path.join(a.data_dir, 'train.csv')
dst_npy = os.path.join(a.data_dir, 'train_shuf.npy')
dst_csv = os.path.join(a.data_dir, 'train_shuf.csv')

src = np.load(src_npy, mmap_mode='r')
n = src.shape[0]
perm = np.random.default_rng(a.seed).permutation(n)   # new row i = old row perm[i]
np.save(os.path.join(a.data_dir, 'train_shuf_perm.npy'), perm)

# --- csv (reports + labels), same permutation
df = pd.read_csv(src_csv, low_memory=False)
assert len(df) == n, (len(df), n)
df.iloc[perm].to_csv(dst_csv, index=False)
del df
print('csv written', flush=True)

# --- npy: per output segment, read its source rows in ascending order (near-sequential
# scan) into a RAM buffer, then write the segment sequentially
dst = np.lib.format.open_memmap(dst_npy, mode='w+', dtype=src.dtype, shape=src.shape)
t0 = time.time()
for s in range(0, n, a.segment):
    e = min(s + a.segment, n)
    rows = perm[s:e]
    order = np.argsort(rows)
    buf = np.empty((e - s,) + src.shape[1:], dtype=src.dtype)

    def fill(part):
        for j in part:
            buf[j] = src[rows[j]]

    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(fill, np.array_split(order, a.threads * 4)))
    dst[s:e] = buf
    dst.flush()
    done = e / n
    el = time.time() - t0
    print(f'{e}/{n} rows  {el / 60:.1f} min elapsed, ~{el / done * (1 - done) / 60:.1f} min left', flush=True)
del dst

# --- verify a sample of rows
chk = np.load(dst_npy, mmap_mode='r')
for i in np.random.default_rng(0).choice(n, 200, replace=False):
    assert np.array_equal(chk[i], src[perm[i]]), i
print('verified 200 rows; done in %.1f min' % ((time.time() - t0) / 60))
