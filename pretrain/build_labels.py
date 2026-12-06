"""Add the diagnostic label columns used by L_CMA to train.csv / val.csv (run from pretrain/,
after preprocess.py).

Labels come from the SuPreME report annotations (https://huggingface.co/datasets/mingscai/SuPreME,
pretrain/filt_ann_dedup_csv_70b/{train,val}_annotate_dedup_70b.csv; 0/1 columns per diagnosis).
For every MIMIC-IV-ECG record (matched on study_id, over both SuPreME files):
  1. label names are harmonized (hyphens and commas removed, "av" -> "atrioventricular",
     a few synonyms, see canonical()); SuPreME columns with the same harmonized name are merged
     with a logical OR;
  2. `normal` is set to 0 when the record has any other label;
  3. records without a SuPreME annotation get all-zero labels.
The output keeps six metadata columns and appends the label columns:
  study_id, subject_id, cart_id, ecg_time, report_length, total_report, <labels...>

  python build_labels.py --supreme-dir <SuPreME>/pretrain/filt_ann_dedup_csv_70b
  python build_labels.py --supreme-dir ... --check   # compare with existing label columns, write nothing
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd
from config import DATASETS_ROOT

META = [
    "study_id",
    "subject_id",
    "cart_id",
    "ecg_time",
    "report_length",
    "total_report",
]
SUPREME_FILES = ["train_annotate_dedup_70b.csv", "val_annotate_dedup_70b.csv"]
SYNONYMS = {
    "pvcs": "premature ventricular contractions",
    "ventricular premature complex": "premature ventricular contractions",
    "premature ventricular complex": "premature ventricular contractions",
    "atrial premature complex": "premature atrial contractions",
    "repol abnormalities": "repolarization abnormalities",
    "myocardial infarction or cerebro vascular accidents": "myocardial infarction or cerebrovascular accident",
}


def canonical(name):
    s = name.lower().replace("-", " ").replace(",", "")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\batrial ventricular\b", "atrioventricular", s)
    s = re.sub(r"\bav\b", "atrioventricular", s)
    s = SYNONYMS.get(s, s)
    return re.sub(r"\bpvcs\b", SYNONYMS["pvcs"], s)


def load_supreme(sdir):
    frames = []
    for f in SUPREME_FILES:
        with open(Path(sdir) / f, newline="") as fh:
            header = next(csv.reader(fh))
        cols = [c for c in header if c != "total_report"]
        frames.append(
            pd.read_csv(
                Path(sdir) / f,
                usecols=cols,
                dtype={
                    c: np.uint8 for c in cols if c not in ("subject_id", "study_id")
                },
            )
        )
    sup = pd.concat(frames, ignore_index=True)
    assert not sup.study_id.duplicated().any()
    raw = [c for c in sup.columns if c not in ("subject_id", "study_id")]
    names = []  # harmonized names, in order of first appearance
    for c in raw:
        if canonical(c) not in names:
            names.append(canonical(c))
    labels = np.zeros((len(sup), len(names)), np.uint8)
    for c in raw:
        labels[:, names.index(canonical(c))] |= sup[c].to_numpy()
    j = names.index("normal")
    other = np.delete(labels, j, axis=1).any(1)
    labels[other, j] = 0
    return pd.DataFrame(labels, columns=names, index=sup.study_id.to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--supreme-dir", required=True, type=Path)
    ap.add_argument("--data-dir", default=DATASETS_ROOT / "pretrain", type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    lab = load_supreme(a.supreme_dir)
    print(f"SuPreME: {len(lab)} records, {lab.shape[1]} harmonized labels")
    for split in a.splits:
        path = a.data_dir / f"{split}.csv"
        df = pd.read_csv(path, low_memory=False)
        new = lab.reindex(df.study_id.to_numpy()).fillna(0).astype(np.uint8)
        print(
            f"{split}: {len(df)} records, {int(df.study_id.isin(lab.index).sum())} with a SuPreME annotation"
        )
        if a.check:
            old = df.columns[6:]
            print(
                f"  label columns: {len(old)} existing / {new.shape[1]} rebuilt; same order: {list(old) == list(new.columns)}"
            )
            missing = [c for c in old if c not in new.columns]
            extra = [c for c in new.columns if c not in old]
            if missing or extra:
                print("  only existing:", missing, "\n  only rebuilt:", extra)
            bad = [
                (c, int((df[c].to_numpy() != new[c].to_numpy()).sum()))
                for c in old
                if c in new.columns
            ]
            bad = [b for b in bad if b[1]]
            print(f"  columns that differ: {len(bad)}", bad[:20])
            continue
        out = pd.concat(
            [df[META].reset_index(drop=True), new.reset_index(drop=True)], axis=1
        )
        out.to_csv(path, index=False)
        print(f"  wrote {path} ({out.shape[1]} columns)")


if __name__ == "__main__":
    main()
