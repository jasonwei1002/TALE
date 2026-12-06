"""
Fig. 3 of the paper: what L_local changes.

(a) Per-class zero-shot AUROC difference, TALE (full) minus w/o L_local, on PTB-XL
    Rhythm and Sub, with 95% percentile CIs from 1000 paired test resamples; only
    classes whose CI excludes 0 and with >= MIN_POS_FOREST positives are drawn.
(b) R-peak-aligned word->patch attention. For each record the attention of the
    class's CKEPE prompt words is averaged over words, expressed as a ratio to
    uniform attention (1 = uniform) and averaged over all beats, with R peaks and
    P/QRS/ST/T/baseline segments from the PTB-XL+ ECGDeli fiducial points
    (global annotation; files are downloaded on first use);
    curves are the mean over records with a 95% t-interval. Panels: the class with
    the largest significant gain among classes with >= MIN_POS positive test records
    in Rhythm and in Sub, and sinus rhythm (300 random records) as reference.

Usage (from the repo root; needs the zero-shot test predictions of both models, written by
`zeroshot/zeroshot_bootstrap.py predict`):
    python visualize/plot_beat_aligned_attention.py \
        --ckpt checkpoints/tale_vit_small.pth --zs-full experiments/zeroshot/tale \
        --ckpt-ablation <w/o L_local ckpt> --zs-ablation experiments/zeroshot/<w/o L_local tag>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
from wfdb import processing

sys.path.insert(0, str(Path(__file__).parent))
import attention_utils as P

ROOT = Path(__file__).parent.parent
FS = 500
PRE, POST = 200, 300          # samples around the R peak (-400 .. +600 ms)
MIN_POS = 25
MIN_POS_FOREST = 8       # classes with fewer positives are left out of panel (a)
N_BOOT = 1000
N_SR = 300
TASKS = [("rhythm", "ptbxl_rhythm", "Rhythm"), ("sub_class", "ptbxl_sub_class", "Sub")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(ROOT / "checkpoints/tale_vit_small.pth"))
    p.add_argument("--ckpt-ablation", required=True, help="checkpoint trained with trainer.use_local_loss=False")
    p.add_argument("--zs-full", default=str(ROOT / "experiments/zeroshot/tale"))
    p.add_argument("--zs-ablation", required=True)
    p.add_argument("--data_root", default=str(ROOT.parent / "datasets" / "finetune"))
    p.add_argument("--output", default=str(ROOT / "figures/fig-local-effect.pdf"))
    p.add_argument("--ptbxl-plus-cache", default=str(ROOT.parent / "datasets" / "finetune" / "ptbxl_plus" / "fiducial_points" / "ecgdeli"))
    p.add_argument("--stats-dir", default=str(ROOT / "experiments/local_effect"))
    return p.parse_args()


def class_deltas(args):
    """Per-class zero-shot AUROC difference (full - ablation) with paired bootstrap CIs."""
    rows = []
    rng = np.random.RandomState(0)
    for _, npz, name in TASKS:
        a = np.load(f"{args.zs_full}/{npz}.npz")
        b = np.load(f"{args.zs_ablation}/{npz}.npz")
        y, pa, pb = a["gt"], a["pred"], b["pred"]
        idx = rng.randint(0, len(y), (N_BOOT, len(y)))
        for j, c in enumerate(a["classes"]):
            n = int(y[:, j].sum())
            if n == 0 or n == len(y):
                continue
            d = roc_auc_score(y[:, j], pa[:, j]) - roc_auc_score(y[:, j], pb[:, j])
            bs = [roc_auc_score(y[i, j], pa[i, j]) - roc_auc_score(y[i, j], pb[i, j])
                  for i in idx if 0 < y[i, j].sum() < len(i)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(task=name, cls=str(c), n_pos=n, delta=100 * d, lo=100 * lo, hi=100 * hi))
    return pd.DataFrame(rows)


def word_attention(model, ecg, prompt):
    """[n_words, n_patches] attention of the prompt's content words."""
    a, t = P.extract_attention(model, ecg, prompt, "cuda")
    a, t = P.merge_subwords(a, t)
    a, t = P.fix_hyphenated_words(a, t)
    a, t = P.deduplicate_words(a, t)
    keep = [i for i, w in enumerate(t)
            if w.lower() not in P._STOPWORDS and len(w) > 1 and w not in ("[CLS]", "[SEP]")]
    return a[keep]


def detect_beats(sig):
    """R peaks in lead II, the premature ones (RR < 0.85 x median RR), and the standardized signal."""
    sig = (sig - np.median(sig)) / sig.std()
    r = processing.xqrs_detect(sig, fs=FS, verbose=False)
    if len(r) < 4:
        return None
    r = processing.correct_peaks(sig, r, search_radius=25, smooth_window_size=50, peak_dir="compare")
    r = np.unique(r[(r > 100) & (r < len(sig) - 150)])
    if len(r) < 4:
        return None
    rr = np.diff(r)
    prem = np.r_[False, rr < 0.85 * np.median(rr)]
    return r, r[prem], sig


PTBXL_PLUS = "https://physionet.org/files/ptb-xl-plus/1.0.1/fiducial_points/ecgdeli"
SEGMENTS = ["P", "QRS", "ST", "T", "baseline"]


def fiducials(ecg_id, cache):
    """Per-beat ECGDeli fiducial points of PTB-XL+ (global annotation), downloaded once into ``cache``."""
    import urllib.request
    import wfdb
    name = f"{ecg_id:05d}_points_global"
    path = Path(cache) / f"{name}.atr"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{PTBXL_PLUS}/{ecg_id // 1000 * 1000:05d}/{name}.atr"
        urllib.request.urlretrieve(url, path)
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    pts = {}
    for x, note in zip(ann.sample, ann.aux_note):
        pts.setdefault(note.strip(), []).append(int(x))
    return {k: np.array(sorted(v)) for k, v in pts.items()}


def segment_masks(pts, n=5000):
    """Sample masks of the P wave, QRS, ST segment, T wave and the T-offset-to-next-P-onset baseline."""
    def spans(on, off, max_len):
        m = np.zeros(n, bool)
        for a in pts.get(on, []):
            b = pts.get(off, np.array([]))
            b = b[(b > a) & (b - a <= max_len)]
            if len(b):
                m[a:b[0] + 1] = True
        return m
    masks = {"P": spans("p-wave onset", "p-wave offset", 150),
             "QRS": spans("QRS onset", "QRS offset", 200),
             "ST": spans("QRS offset", "t-wave onset", 250),
             "T": spans("t-wave onset", "t-wave offset", 300),
             "baseline": spans("t-wave offset", "p-wave onset", 1000)}
    return masks


def segment_ratio(v, mask):
    return float(v[mask].mean()) if mask.sum() >= 10 else np.nan


def aligned_curves(args, models, prompts, task, cls, max_records=None):
    csv = f"{ROOT}/finetune/data_split/ptbxl/{task}/ptbxl_{task}_test.csv"
    ds = P.ECGDataset(data_path=f"{args.data_root}/ptbxl", csv_file=csv, mode="test", dataset_name="ptbxl")
    ecg_ids = pd.read_csv(csv)["ecg_id"].values
    ids = np.where(ds.labels[:, ds.labels_name.index(cls)] == 1)[0]
    if max_records and len(ids) > max_records:
        ids = np.sort(np.random.RandomState(0).choice(ids, max_records, replace=False))
    per_rec = {k: [] for k in models}
    beats, corr, seg_rows, offsets = [], {k: [] for k in models}, [], {s: [] for s in ("p-wave onset", "QRS onset", "QRS offset", "t-wave offset")}
    for idx in ids:
        ecg, _ = ds[idx]
        pts = fiducials(int(ecg_ids[idx]), args.ptbxl_plus_cache)
        r = pts.get("R peak", np.array([], int))
        r = r[(r >= PRE) & (r < 5000 - POST)]
        if len(r) == 0:
            continue
        for key in offsets:  # fiducial times relative to the nearest R peak, for the panel's segment bands
            for x in pts.get(key, []):
                d = x - r[np.argmin(np.abs(r - x))]
                if -PRE <= d < POST:
                    offsets[key].append(d)
        sig = ecg[1].numpy()
        sig = (sig - np.median(sig)) / sig.std()
        beats.append(np.mean([sig[x - PRE: x + POST] for x in r], 0))
        masks = segment_masks(pts)
        for k, m in models.items():
            a = word_attention(m, ecg, prompts[cls])
            n = a.shape[1]
            v = np.repeat(a.mean(0) * n, 5000 // n)
            per_rec[k].append(np.mean([v[x - PRE: x + POST] for x in r], 0))
            corr[k].append(np.corrcoef(a)[np.triu_indices(len(a), 1)].mean())
            seg_rows.append(dict(cls=cls, model=k, ecg_id=int(ecg_ids[idx]), **{sname: segment_ratio(v, mk) for sname, mk in masks.items()}))
    med = {k: float(np.median(v)) for k, v in offsets.items() if len(v)}
    return ({k: np.stack(v) for k, v in per_rec.items()}, np.mean(beats, 0),
            {k: float(np.mean(v)) for k, v in corr.items()}, pd.DataFrame(seg_rows), med)


def main():
    args = parse_args()
    out_dir = Path(args.stats_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    deltas = class_deltas(args)
    deltas.to_csv(out_dir / "class_delta_zeroshot.csv", index=False)
    sig = deltas[((deltas.lo > 0) | (deltas.hi < 0)) & (deltas.n_pos >= MIN_POS_FOREST)].copy()
    print(sig.round(2).to_string(index=False))

    picks = []
    for task, _, name in TASKS:
        cand = deltas[(deltas.task == name) & (deltas.lo > 0) & (deltas.n_pos >= MIN_POS)]
        picks.append((task, cand.sort_values("delta").iloc[-1].cls))
    picks.append(("rhythm", "SR"))
    print("attention panels:", picks)

    prompts = yaml.load(open(ROOT / "zeroshot/CKEPE_prompt.json"), Loader=yaml.FullLoader)
    models = {"full": P.load_model(args.ckpt, "cuda"), "wo_local": P.load_model(args.ckpt_ablation, "cuda")}
    t = np.arange(-PRE, POST) / FS * 1000
    curves, rows = {}, []
    segs = []
    for task, cls in picks:
        c, beat, corr, seg, med = aligned_curves(args, models, prompts, task, cls, N_SR if cls == "SR" else None)
        curves[cls] = (c, beat, med)
        segs.append(seg)
        for k in models:
            m = c[k].mean(0)
            rows.append(dict(cls=cls, model=k, n=len(c[k]),
                             qrs_st=m[(t >= -50) & (t < 300)].mean(),
                             baseline=m[(t >= -400) & (t < -100)].mean(),
                             at_r=m[(t >= -10) & (t < 10)].mean(), peak_ms=t[m.argmax()], word_corr=corr[k]))
    seg = pd.concat(segs)
    seg.to_csv(out_dir / "segment_attention_per_record.csv", index=False)
    print(seg.groupby(["cls", "model"])[SEGMENTS].mean().round(3).to_string())
    att = pd.DataFrame(rows)
    att.to_csv(out_dir / "aligned_attention_summary.csv", index=False)
    print(att.round(3).to_string(index=False))

    # ---- figure ----
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    })
    col = {"full": "#1f5aa6", "wo_local": "#d95f02"}
    fig = plt.figure(figsize=(3.5, 4.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1.0], hspace=0.55, wspace=0.12)

    ax = fig.add_subplot(gs[0, :])
    sig = sig.sort_values(["task", "delta"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(sig))
    clr = np.where(sig.delta > 0, col["full"], col["wo_local"])
    for yi, r, c in zip(y, sig.itertuples(), clr):
        ax.plot([r.lo, r.hi], [yi, yi], color=c, lw=0.8)
    ax.scatter(sig.delta, y, c=clr, s=9, zorder=3)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.cls} ({r.task}, {r.n_pos})" for r in sig.itertuples()], fontsize=6.5)
    ax.set_ylim(-0.7, len(sig) - 0.3)
    for k in range(1, len(sig)):
        if sig.task[k] != sig.task[k - 1]:
            ax.axhline(k - 0.5, color="0.75", lw=0.5)
    ax.set_xlabel(r"$\Delta$ zero-shot AUROC (%), full $-$ w/o $\mathcal{L}_{\mathrm{local}}$", labelpad=1)
    ax.set_title("(a) Classes with a significant change", loc="left", pad=3)

    for i, (_, cls) in enumerate(picks):
        ax = fig.add_subplot(gs[1, i])
        c, beat, med = curves[cls]
        ax.axhline(1.0, color="0.55", lw=0.6, ls=":")
        for on, off in [("p-wave onset", None), ("QRS onset", "QRS offset")]:
            if on in med and off in med:
                ax.axvspan(med[on] / FS * 1000, med[off] / FS * 1000, color="0.85", lw=0, zorder=0)
        for k, lab, ls in [("full", "TALE (full)", "-"), ("wo_local", r"w/o $\mathcal{L}_{\mathrm{local}}$", "--")]:
            m = c[k].mean(0)
            h = stats.t.ppf(0.975, len(c[k]) - 1) * c[k].std(0, ddof=1) / np.sqrt(len(c[k]))
            ax.fill_between(t, m - h, m + h, color=col[k], alpha=0.2, lw=0)
            ax.plot(t, m, color=col[k], ls=ls, lw=0.9, label=lab)
        ax2 = ax.twinx()
        ax2.plot(t, beat, color="0.35", lw=0.5, alpha=0.6)
        ax2.set_ylim(beat.min() - 0.3 * np.ptp(beat), beat.max() + 2.4 * np.ptp(beat))
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_title(f"{cls} ($n$={len(c['full'])})", pad=2)
        ax.set_xlim(t[0], t[-1])
        ax.set_xticks([-200, 0, 200, 400])
        ax.set_xticklabels(["", "0", "", "400"])
        ax.set_ylim(0.2, 1.9)
        if i == 0:
            ax.set_ylabel("Attention / uniform")
        else:
            ax.set_yticklabels([])
        if i == 1:
            ax.set_xlabel("Time from R peak (ms)", labelpad=1)
    fig.text(0.0, 0.405, "(b) R-peak-aligned word\u2013patch attention", fontsize=8)
    fig.axes[1].legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.1, fontsize=6)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(str(Path(args.output).with_suffix(".png")), dpi=300, bbox_inches="tight")
    print("saved", args.output)


if __name__ == "__main__":
    main()
