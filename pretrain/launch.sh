#!/usr/bin/env bash
# Run from pretrain/:  bash launch.sh
export OMP_NUM_THREADS=4

# Stage 2 with the default config (= the released TALE model): one 80 GB GPU, batch 1024.
# Checkpoints go to SWEEP_CKPT_FOLDER (default: <repo>/checkpoints/tale).
export SWEEP_CKPT_FOLDER=${SWEEP_CKPT_FOLDER:-../checkpoints/tale}
torchrun --nproc_per_node=1 main.py
