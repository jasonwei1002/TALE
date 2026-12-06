#!/usr/bin/env bash
# Sequential Stage-2 sweep on one GPU, each run followed by evaluation of its
# downstream-val-selected checkpoint (bestZeroShotAll: zero-shot test predictions + linear probe).
# Early stopping on avg zero-shot val AUROC (config default).
#   bash sweep.sh <sweep_name> "<run_name>|<TALE_OVERRIDES>" ["<run_name>|<overrides>" ...]
# e.g.
#   bash sweep.sh abl "wo_local|trainer.use_local_loss=False" "tauJ0.1|trainer.jaccard_t=0.1"
# Checkpoints: <repo>/checkpoints/<sweep_name>/<run_name>/ (+ run_config.json, selection_log.csv)
# Results tag: <sweep_name>_<run_name>  (experiments/linear_probe/, experiments/zeroshot/)
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$(cd .. && pwd)
SWEEP=$1; shift
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 SWANLAB_MODE=${SWANLAB_MODE:-online}
mkdir -p "$REPO/checkpoints/$SWEEP"
for spec in "$@"; do
  RUN=${spec%%|*}; OV=${spec#*|}
  DIR="$REPO/checkpoints/$SWEEP/$RUN"; TAG="${SWEEP}_${RUN}"; LOG="$DIR/train.log"
  mkdir -p "$DIR"
  if [[ -f "$DIR/vit_small_last_encoder.pth" && -f "$DIR/DONE" ]]; then echo "skip $RUN (done)"; continue; fi
  echo "=== $(date '+%F %T') train $RUN  overrides: $OV"
  TALE_RUN="$TAG" TALE_OVERRIDES="$OV" SWEEP_CKPT_FOLDER="$DIR" \
    torchrun --nproc_per_node=1 main.py > "$LOG" 2>&1 || { echo "!!! $RUN training failed, see $LOG"; continue; }
  touch "$DIR/DONE"
  echo "=== $(date '+%F %T') eval $RUN"
  ( cd "$REPO/finetune" && python extract_features.py --method tale --ckpt "$DIR/vit_small_bestZeroShotAll_encoder.pth" --tag "$TAG" \
      && python linear_probe.py --tag "$TAG" ) > "$DIR/eval_probe.log" 2>&1 || echo "!!! $RUN probe failed"
  ( cd "$REPO/zeroshot" && python zeroshot_bootstrap.py predict --ckpt "$DIR/vit_small_bestZeroShotAll_ckpt.pth" --tag "$TAG" --workers 4 ) \
      > "$DIR/eval_zeroshot.log" 2>&1 || echo "!!! $RUN zero-shot failed"
  grep -h "test@bestval" "$DIR/eval_probe.log" | tail -18
  grep -h "AUROC" "$DIR/eval_zeroshot.log"
  echo "=== $(date '+%F %T') done $RUN"
done
