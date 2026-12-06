"""MELP and TALE panels of the CSN t-SNE figure (Fig. 2; figures/tsne_{melp,tale}.png).

Same embedding space as the TALE panel (the zero-shot ECG embedding, L2-normalised; MELP:
MELPModel.encode_ecg) and the same filtering and t-SNE settings for both
(samples whose first label is one of the seven shown classes; perplexity 40,
early exaggeration 4, PCA init, seed 42). Panel style as in the paper: no axes, title or
legend (the legend is figures/tsne_legend.pdf).

  HF_HUB_OFFLINE=1 <melp-env>/bin/python tsne_melp.py extract --model ../baselines/melp/weights_repro
  python tsne_melp.py plot
  HF_HUB_OFFLINE=1 python tsne_melp.py extract-tale --ckpt <..._ckpt.pth> --emb <out.npz>   # TALE: ECGCLIP.ext_ecg_emb
  python tsne_melp.py plot --emb <out.npz> --out ../figures/tsne_tale.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / 'experiments' / 'zeroshot' / 'melp_repro' / 'chapman_test_emb.npy'
DATA = ROOT.parent / 'datasets' / 'finetune' / 'cache'
sys.path.insert(0, str(ROOT / 'finetune'))

COLORS = {'SA': '#FF0000', 'ALS': '#00AA00', 'APB': '#0000FF', 'AF': '#00CCCC',
          'SVT': '#CC00CC', 'TWC': '#AAAA00', 'ST': '#000000'}
ABBREV = {'sinus arrhythmia': 'SA', 'atrial left shift': 'ALS', 'left shift': 'ALS',
          'atrial premature': 'APB', 'premature atrial': 'APB', 'atrial fibrillation': 'AF',
          'supraventricular tachycardia': 'SVT', 't-wave change': 'TWC', 't wave change': 'TWC',
          'two': 'TWC', 'st-change': 'ST', 'st change': 'ST', 'stdd': 'ST'}


def to_abbrev(name):
    n = name.lower()
    return next((a for k, a in ABBREV.items() if k in n), name)


def extract(a):
    import torch
    from transformers import AutoModel
    from cache_downstream import merl_style
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, torch_dtype=torch.float32).cuda().eval()
    x = np.load(DATA / 'chapman_test_x.npy', mmap_mode='r')
    with torch.no_grad():
        emb = np.concatenate([model.encode_ecg(torch.from_numpy(merl_style(np.asarray(x[s:s + 128]))).cuda(),
                                               normalize=True).cpu().numpy() for s in range(0, len(x), 128)])
    np.save(EMB, emb)
    print('saved', EMB, emb.shape)


def extract_tale(a):
    # same data pipeline as zeroshot_bootstrap.py; embedding = ECGCLIP.ext_ecg_emb
    import os
    import torch
    from torch.utils.data import DataLoader
    sys.path.append(str(ROOT / 'utils'))
    import utils_builder
    from zeroshot_val import get_zero_dataset
    from config import config
    model = utils_builder.ECGCLIP(config['network'])
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu'))
    model = model.cuda().eval()
    zc = config['zeroshot']
    s = zc['test_sets']['chapman']
    ds = get_zero_dataset(os.path.join(zc['meta_data_path'], s['data_path']),
                          os.path.join(zc['meta_split_path'], s['split_path']), mode='test', dataset_name='chapman')
    embs = []
    with torch.no_grad():
        for ecg, _ in DataLoader(ds, batch_size=256, num_workers=4, shuffle=False):
            e = model.ext_ecg_emb(ecg.cuda())
            embs.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    np.savez(a.emb, emb=np.concatenate(embs), y=np.asarray(ds.labels), classes=np.array(ds.labels_name))
    print('saved', a.emb)


def plot(a):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    if a.emb.suffix == '.npz':
        d = np.load(a.emb)
        emb, y, cls = d['emb'], d['y'], list(d['classes'])
    else:
        emb = np.load(a.emb)
        y = np.load(DATA / 'chapman_test_y.npy')
        cls = list(pd.read_csv(ROOT / 'finetune' / 'data_split' / 'chapman' / 'chapman_test.csv', nrows=1).columns[-y.shape[1]:])
    ab = np.array([to_abbrev(c) for c in cls])
    primary = ab[np.argmax(y, axis=1)]
    keep = np.isin(primary, list(COLORS))
    print(f'keeping {keep.sum()} / {len(keep)} samples')
    xy = TSNE(n_components=2, random_state=42, perplexity=40, max_iter=1000, init='pca',
              early_exaggeration=4.0).fit_transform(emb[keep])
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for k, c in COLORS.items():
        m = primary[keep] == k
        ax.scatter(xy[m, 0], xy[m, 1], c=c, s=25, alpha=0.75, linewidths=0)
    ax.set_axis_off()
    fig.savefig(a.out, bbox_inches='tight', dpi=300)
    print('saved', a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--model', required=True)
    t = sub.add_parser('extract-tale')
    t.add_argument('--ckpt', required=True)
    t.add_argument('--emb', required=True, type=Path)
    p = sub.add_parser('plot')
    p.add_argument('--emb', default=EMB, type=Path)
    p.add_argument('--out', default=ROOT / 'figures' / 'tsne_melp.png', type=Path)
    a = ap.parse_args()
    {'extract': extract, 'extract-tale': extract_tale, 'plot': plot}[a.cmd](a)


if __name__ == '__main__':
    main()
