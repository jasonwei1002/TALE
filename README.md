# TALE: Two-stage Alignment Learning for ECG

Code for **"Predictive Pretraining and Multi-Granularity ECG-Language Alignment for Generalizable
ECG Interpretation"** (under review at IEEE Transactions on Multimedia).

Pretrained weights: <https://huggingface.co/jasonwei1002/TALE>

TALE pretrains a ViT-S 12-lead ECG encoder in two stages:

1. **Stage 1** (`ECG-JEPA/`): Joint Embedding Predictive Architecture (JEPA) pretraining on
   MIMIC-IV-ECG, predicting masked patches in latent space.
2. **Stage 2** (`pretrain/`, `utils/`): ECG–report alignment with three objectives:
   - **L_CMA**, a contrastive loss that uses the Jaccard overlap of diagnostic labels to split
     in-batch pairs into positives (`J ≥ τ_J`), down-weighted soft negatives (`0 < J < τ_J`, weight ρ)
     and hard negatives (`J = 0`) — multi-positive matching + soft-negative down-weighting
     (`clip_loss_jaccard` in `utils/utils_loss.py`);
   - **L_UMA**, a unimodal self-consistency loss between two dropout views of the ECG embedding;
   - **L_local**, a token-level loss aligning report words with temporal ECG patches
     (`gloria_local_loss`).

The models are evaluated by zero-shot classification and linear probing on six tasks
(PTB-XL Super/Sub/Form/Rhythm, CPSC2018, CSN).

## Repository layout

| Path | Contents |
|---|---|
| `ECG-JEPA/` | Stage 1 (adapted from [kweimann/ECG-JEPA](https://github.com/kweimann/ECG-JEPA)) |
| `pretrain/` | Stage 2 entry point (`main.py`), config (`config.py`), data preparation, sweeps, Optuna search |
| `utils/` | model (`utils_builder.py`), losses (`utils_loss.py`), trainer, datasets, zero-shot validation |
| `finetune/` | downstream data cache, feature extraction, linear probing, data splits (`data_split/`) |
| `zeroshot/` | zero-shot predictions with bootstrap CIs, cross-domain evaluation, baselines, t-SNE |
| `visualize/` | Fig. 3 (effect of L_local) |
| `baselines/` | how to obtain and evaluate MERL, SuPreME and MELP |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.14 and one NVIDIA A100 80GB. The text encoder
[`ncbi/MedCPT-Query-Encoder`](https://huggingface.co/ncbi/MedCPT-Query-Encoder) is downloaded from
the Hugging Face Hub on first use.

All scripts are run from their own directory (e.g. `cd pretrain && ...`).

## Data

Datasets are expected next to the repository, in `../datasets` (change `DATASETS_ROOT` in
`pretrain/config.py` and `zeroshot/config.py`, or `--data-root` of the evaluation scripts):

```
datasets/
├── pretrain/
│   ├── mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/   # MIMIC-IV-ECG v1.0
│   ├── train.npy, train.csv, val.npy, val.csv                          # preprocess.py, build_labels.py
│   └── train_shuf.npy, train_shuf.csv                                  # pretrain/shuffle_train_offline.py
└── finetune/
    ├── ptbxl/        # PTB-XL v1.0.3 (records500/ ...)
    ├── icbeb/        # CPSC2018 training set (A0001.hea/.mat ...)
    └── chapman/      # Chapman-Shaoxing-Ningbo (WFDBRecords/ ...)
```

| Dataset | Use | Source |
|---|---|---|
| MIMIC-IV-ECG v1.0 | pre-training (ECG signals + paired reports) | <https://physionet.org/content/mimic-iv-ecg/1.0/> |
| SuPreME report labels | diagnostic labels of the MIMIC-IV-ECG reports (Jaccard overlap in L_CMA) | <https://huggingface.co/datasets/mingscai/SuPreME> (`pretrain/filt_ann_dedup_csv_70b/{train,val}_annotate_dedup_70b.csv`) |
| PTB-XL v1.0.3 | downstream: Super, Sub, Form, Rhythm | <https://physionet.org/content/ptb-xl/1.0.3/> |
| CPSC2018 | downstream | <http://2018.icbeb.org/Challenge.html> |
| Chapman-Shaoxing-Ningbo (CSN) | downstream | <https://physionet.org/content/ecg-arrhythmia/1.0.0/> |

Fig. 3 also uses the ECGDeli fiducial points of
[PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/), which the script downloads itself.

- **Pre-training data.** `pretrain/preprocess.py` cleans the reports, keeps those with at least
  4 words (771,693 records) and splits them at the record level
  (`train_test_split(test_size=0.02, random_state=42)`: 756,259 train / 15,434 val).
  Stage 2 reads `train.csv`/`val.csv` with six metadata columns (`study_id, subject_id, cart_id,
  ecg_time, report_length, total_report`) followed by one 0/1 column per diagnostic label, which
  L_CMA uses to compute the Jaccard overlap. `pretrain/build_labels.py` derives the 280 label
  columns from the SuPreME report labels above (records matched on `study_id`; label names
  harmonized and duplicates merged; `normal` removed when a record has any other label; records
  without an annotation get all-zero labels) and writes them into `train.csv`/`val.csv`.
  `shuffle_train_offline.py` then writes `train_shuf.*` in a fixed random order, which training
  reads in contiguous blocks:

  ```bash
  cd pretrain
  python preprocess.py
  python build_labels.py --supreme-dir <SuPreME>/pretrain/filt_ann_dedup_csv_70b
  python shuffle_train_offline.py
  ```
- **Downstream data.** The train/val/test splits are those of
  [MERL](https://github.com/cheliu-computation/MERL-ICML2024) and are included in
  `finetune/data_split/`. `finetune/cache_downstream.py` caches all splits once as arrays for the
  evaluation scripts.

## Pretrained weights

```bash
hf download jasonwei1002/TALE --include "*.pt" "*.pth" --local-dir checkpoints
```

| File | Contents |
|---|---|
| `checkpoints/tale_vit_small.pth` | full TALE model (ECG encoder, MedCPT, projection heads), for zero-shot |
| `checkpoints/tale_vit_small_ecg_encoder.pth` | TALE ECG encoder only, for linear probing |
| `checkpoints/jepa_vit_small_stage1.pt` | Stage-1 JEPA checkpoint, the initialization of Stage 2 |

## Training

**Stage 1** (optional; the released Stage-1 checkpoint can be used instead):

```bash
cd ECG-JEPA && bash launch.sh      # best step by PTB-XL Super val linear probe -> ../checkpoints/stage1_jepa/best_chkpt.pt
```

**Stage 2.** The defaults in `pretrain/config.py` are the configuration of the released model
(τ_J = 0.3, ρ = 0.3, λ = 2.0, γ₃ = 10, lr 3e-4, weight decay 1e-3, batch 1024, MedCPT layers frozen
with a trainable token-embedding table). Training uses one GPU (`torchrun --nproc_per_node=1`;
about 76 GB of GPU memory), selects the checkpoint and stops early on the average zero-shot AUROC
over the six downstream **validation** sets, and saves `vit_small_bestZeroShotAll_{ckpt,encoder}.pth`
(the released model) together with `bestMimicVal` and `last` checkpoints.

```bash
cd pretrain && bash launch.sh                   # -> ../checkpoints/tale/
```

Any config entry can be overridden without editing the file, e.g. for the ablations:

```bash
TALE_OVERRIDES="trainer.use_local_loss=False" bash launch.sh             # w/o L_local
bash sweep.sh abl "wo_local|trainer.use_local_loss=False" \
                  "infonce|trainer.use_jaccard_mask=False"            # train + evaluate several runs
```

| Override | Variant |
|---|---|
| `network.use_jepa_init=False` | w/o JEPA initialization |
| `network.stage1_ckpt=<MAE best_chkpt.pt>` | MAE initialization (`ECG-JEPA/launch.sh` with `--method mae`) |
| `trainer.use_jaccard_mask=False` | plain InfoNCE instead of L_CMA |
| `trainer.jaccard_pos_agg='out',trainer.soft_neg_scale=1.0` | SupCon-style loss |
| `trainer.soft_neg_scale=0.0` / `1.0` | ρ = 0 / ρ = 1 |
| `trainer.jaccard_t=<τ_J>` | positive threshold |
| `trainer.use_local_loss=False` / `use_uma_loss=False` / `use_cma_loss=False` | remove a loss term |
| `trainer.local_text_granularity='sentence'` | sentence-level L_local |
| `network.uma_shared_proj=True` | one projection head for both UMA views |
| `trainer.seed=<n>` | training seed (must be ≥ 42) |

## Evaluation

```bash
cd finetune
python cache_downstream.py                                   # once
python extract_features.py --method tale --ckpt ../checkpoints/tale_vit_small_ecg_encoder.pth --tag tale
python linear_probe.py --tag tale                            # 6 tasks x {1, 10, 100}% x 5 probe seeds

cd ../zeroshot
python zeroshot_bootstrap.py predict --ckpt ../checkpoints/tale_vit_small.pth --tag tale
python zeroshot_bootstrap.py boot --tags tale [<other tag> ...]   # 95% CIs + paired differences
python cross_domain_from_preds.py --tags tale                # cross-domain zero-shot (Table IV)
```

- **Linear probing**: frozen encoder in eval mode, linear head trained with AdamW (lr 1e-3,
  weight decay 1e-4), batch 16, 100 epochs, per-step cosine schedule with 5 warm-up steps; the
  test macro-AUROC at the epoch with the best validation AUROC is reported, averaged over 5 probe
  seeds. Results go to `experiments/linear_probe/`.
- **Zero-shot**: class embeddings from the CKEPE prompts (`zeroshot/CKEPE_prompt.json`, from MERL);
  test macro-AUROC with 1,000 bootstrap resamples of the test records. Predictions go to
  `experiments/zeroshot/<tag>/`.
- Baselines: see [`baselines/README.md`](baselines/README.md).
- Fig. 3: `visualize/plot_beat_aligned_attention.py` (needs a model trained without L_local);
  Fig. 2 (t-SNE): `zeroshot/tsne_melp.py`.

## Acknowledgements

This code builds on [MERL](https://github.com/cheliu-computation/MERL-ICML2024),
[ECG-JEPA](https://github.com/kweimann/ECG-JEPA) and
[SuPreME](https://github.com/mingscai/SuPreME); see [`LICENSE`](LICENSE).

## Citation

The BibTeX entry will be added upon publication.
