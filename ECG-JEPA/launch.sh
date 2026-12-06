#!/bin/bash
# Stage 1: JEPA pre-training of the ViT-S ECG encoder on MIMIC-IV-ECG (run from ECG-JEPA/).
# Every 2,500 steps a linear probe on PTB-XL Super (val) is run; the best step is saved as
# <out>/best_chkpt.pt; to start Stage 2 from it, set network.stage1_ckpt in pretrain/config.py
# (or TALE_OVERRIDES="network.stage1_ckpt=../checkpoints/stage1_jepa/best_chkpt.pt").
# Add `--method mae` for the MAE control.
DATA=${DATA:-../../datasets}

python -m pretrain \
  --data "mimic-iv-ecg=$DATA/pretrain/train.npy" \
  --probe-data "$DATA/finetune/ptbxl" \
  --probe-train-csv "../finetune/data_split/ptbxl/super_class/ptbxl_super_class_train.csv" \
  --probe-val-csv "../finetune/data_split/ptbxl/super_class/ptbxl_super_class_val.csv" \
  --probe-interval 2500 \
  --probe-steps 5000 \
  --out "../checkpoints/stage1_jepa" \
  --config "ViTS_mimic"
