"""Zero-shot AUROC with test-set bootstrap confidence intervals (run from zeroshot/).

Zero-shot has no training randomness for a fixed checkpoint, so its uncertainty is
estimated by resampling the test records (B replicates, with replacement):
  * per test set: macro-AUROC point estimate + percentile 95% CI;
  * six-set average: each set resampled independently in every replicate;
  * with two or more tags: paired difference (same resampled records for both
    models) with 95% CI and a two-sided bootstrap p-value.
Classes whose resample has no positive (or no negative) record are left out of the
macro average of that replicate (only rare PTB-XL sub/form/rhythm and Chapman classes;
the fraction is printed).

  python zeroshot_bootstrap.py predict --ckpt ../checkpoints/tale_vit_small.pth --tag tale
  python zeroshot_bootstrap.py boot --tags tale [other_tag ...] --B 1000
  python zeroshot_bootstrap.py predict --merl --ckpt ../baselines/merl/weights/res18_best_ckpt.pth --tag merl
MERL (--merl) uses its own ECGCLIP class from baselines/merl/code (pooler-output text embedding,
256-token padding), with the same downstream data, CKEPE prompts and evaluation functions.
Predictions use the same pipeline as the zero-shot validation during training
(utils/zeroshot_val.py: ECGDataset, CKEPE prompts, softmax_eval=True) and are saved to <repo>/experiments/zeroshot/<tag>/<set>.npz.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'zeroshot'


def predict(a):
    import torch
    import yaml
    from torch.utils.data import DataLoader
    sys.path.append(str(ROOT / 'utils'))
    import utils_builder
    from zeroshot_val import get_class_emd, get_ecg_emd, get_zero_dataset
    from config import config

    if a.merl:
        import importlib.util
        sys.path.insert(0, str(ROOT / 'baselines' / 'merl' / 'code' / 'utils'))   # its resnet1d / vit1d
        spec = importlib.util.spec_from_file_location(
            'merl_builder', ROOT / 'baselines' / 'merl' / 'code' / 'utils' / 'utils_builder.py')
        merl_builder = importlib.util.module_from_spec(spec)
        ours = {m: sys.modules.pop(m) for m in ('resnet1d', 'vit1d') if m in sys.modules}   # same names as ours
        spec.loader.exec_module(merl_builder)
        sys.modules.update(ours)
        net = {'ecg_model': 'resnet18', 'num_leads': 12, 'text_model': 'ncbi/MedCPT-Query-Encoder',
               'free_layers': 12, 'feature_dim': 768,
               'projection_head': {'mlp_hidden_size': 256, 'projection_size': 256}}
        model = merl_builder.ECGCLIP(net)
        # its _tokenize calls batch_encode_plus (removed in current transformers); same arguments
        model._tokenize = lambda text: model.tokenizer(text, add_special_tokens=True, truncation=True, max_length=256,
                                                       padding='max_length', return_tensors='pt')
    else:
        model = utils_builder.ECGCLIP(config['network'])
    res = model.load_state_dict(torch.load(a.ckpt, map_location='cpu'), strict=False)
    assert not res.missing_keys and not res.unexpected_keys, res
    model = model.cuda().eval()
    zc = config['zeroshot']
    with open(zc['prompt_dict']) as f:
        prompts = yaml.load(f, Loader=yaml.FullLoader)
    out = OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for name, s in zc['test_sets'].items():
        ds = get_zero_dataset(os.path.join(zc['meta_data_path'], s['data_path']),
                              os.path.join(zc['meta_split_path'], s['split_path']),
                              mode='test', dataset_name='ptbxl' if 'ptbxl' in name else name)
        loader = DataLoader(ds, batch_size=zc['batch_size'], num_workers=a.workers, shuffle=False)
        w = get_class_emd(model, [prompts[c] for c in ds.labels_name])
        pred = get_ecg_emd(model, loader, w, softmax_eval=True)
        gt = np.asarray(ds.labels)
        np.savez(out / f'{name}.npz', pred=pred, gt=gt, classes=np.array(ds.labels_name))
        auc = 100 * np.mean([roc_auc_score(gt[:, i], pred[:, i]) for i in range(gt.shape[1])])
        print(f'{a.tag} {name}: AUROC {auc:.2f}', flush=True)
    with open(out / 'ckpt.json', 'w') as f:
        json.dump({'ckpt': str(Path(a.ckpt).resolve())}, f)


def macro_auc(gt, pred):
    """Macro AUROC over classes that have both labels; returns (auc, n_skipped)."""
    aucs = []
    for i in range(gt.shape[1]):
        p = gt[:, i].sum()
        if 0 < p < len(gt):
            aucs.append(roc_auc_score(gt[:, i], pred[:, i]))
    return 100 * np.mean(aucs), gt.shape[1] - len(aucs)


def boot(a):
    tags = a.tags
    sets = sorted(p.stem for p in (OUT / tags[0]).glob('*.npz') if not p.stem.endswith('_emb'))   # skip t-SNE embeddings
    order = ['ptbxl_super_class', 'ptbxl_sub_class', 'ptbxl_form', 'ptbxl_rhythm', 'icbeb', 'chapman']
    sets = [s for s in order if s in sets] + [s for s in sets if s not in order]
    data = {t: {s: np.load(OUT / t / f'{s}.npz') for s in sets} for t in tags}
    rng = np.random.default_rng(a.seed)
    point = {t: {} for t in tags}
    reps = {t: np.zeros((a.B, len(sets))) for t in tags}
    rows = []
    for j, s in enumerate(sets):
        gt = data[tags[0]][s]['gt']
        for t in tags:
            assert np.array_equal(data[t][s]['gt'], gt), f'{t} {s}: different test labels'
            point[t][s] = macro_auc(gt, data[t][s]['pred'])[0]
        skipped = 0
        for b in range(a.B):
            idx = rng.integers(0, len(gt), len(gt))
            for t in tags:
                reps[t][b, j], k = macro_auc(gt[idx], data[t][s]['pred'][idx])
            skipped += k
        print(f'{s}: {skipped / a.B:.2f} classes/replicate skipped (of {gt.shape[1]})')
    names = sets + ['average']
    for t in tags:
        r = np.c_[reps[t], reps[t].mean(1)]
        pt = list(point[t].values())
        pt.append(np.mean(pt))
        for j, n in enumerate(names):
            lo, hi = np.percentile(r[:, j], [2.5, 97.5])
            rows.append(dict(tag=t, set=n, auroc=pt[j], ci_lo=lo, ci_hi=hi, boot_std=r[:, j].std(ddof=1)))
    for t in tags[1:]:   # paired difference: tags[0] - t
        d = np.c_[reps[tags[0]] - reps[t], reps[tags[0]].mean(1) - reps[t].mean(1)]
        for j, n in enumerate(names):
            pd_ = [r['auroc'] for r in rows if r['tag'] == tags[0] and r['set'] == n][0] - \
                  [r['auroc'] for r in rows if r['tag'] == t and r['set'] == n][0]
            lo, hi = np.percentile(d[:, j], [2.5, 97.5])
            p = min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()))
            rows.append(dict(tag=f'{tags[0]}-{t}', set=n, auroc=pd_, ci_lo=lo, ci_hi=hi,
                             boot_std=d[:, j].std(ddof=1), p_value=p))
    import pandas as pd
    df = pd.DataFrame(rows)
    f = OUT / f'bootstrap__{"__".join(tags)}__B{a.B}.csv'
    df.to_csv(f, index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(df.to_string(index=False))
    print('saved', f)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('predict')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--merl', action='store_true', help='load the checkpoint into MERL\'s own ECGCLIP')
    p.add_argument('--workers', type=int, default=6)
    b = sub.add_parser('boot')
    b.add_argument('--tags', nargs='+', required=True)
    b.add_argument('--B', type=int, default=1000)
    b.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    predict(a) if a.cmd == 'predict' else boot(a)


if __name__ == '__main__':
    main()
