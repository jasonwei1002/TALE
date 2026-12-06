# Stage 1: JEPA pre-training of the ECG encoder

This directory is adapted from [kweimann/ECG-JEPA](https://github.com/kweimann/ECG-JEPA)
(MIT License; paper: [arXiv:2410.13867](https://arxiv.org/abs/2410.13867)). TALE uses the ViT-S
configuration [`configs/pretrain/ViTS_mimic.yaml`](configs/pretrain/ViTS_mimic.yaml)
(`min/max_keep_ratio` are the fractions of patches that are *kept*, i.e. 75–85% are masked).

Changes with respect to the original repository:

- periodic linear probing on PTB-XL Super (`--probe-*` options); the step with the best
  validation AUROC is saved as `<out>/best_chkpt.pt` (the released `jepa_vit_small_stage1.pt` is this checkpoint without the optimizer state), which Stage 2 starts from;
- `--method mae`: an MAE objective with the same encoder, masks and predictor (`models/MAE.py`),
  used as the Stage-1 control;
- `--block-size`: reads blocks of consecutive records from an offline-shuffled `.npy`
  (see `pretrain/shuffle_train_offline.py`), for data that does not fit in the page cache;
- logging with SwanLab.

Run from this directory (the input is the `train.npy` written by `pretrain/preprocess.py`):

```bash
bash launch.sh
```
