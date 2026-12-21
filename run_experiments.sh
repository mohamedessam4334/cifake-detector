#!/usr/bin/env bash
# Runs every experiment in PLAN (adapted to CPU). Usage: bash run_experiments.sh
set -e
T=${THREADS:-2}
CNN_EP=10; RES_EP=6
tr() { python3 -m src.train --threads $T "$@"; }

# E2: learning-rate study (ResNet-18, 25% of train data, 4 epochs, 32px)
for lr in 1e-3 1e-4 1e-5; do
  tr --model resnet --lr $lr --epochs 4 --train_fraction 0.25 --run_name e2_resnet_lr$lr
done
# choose the LR with best final-epoch *validation* accuracy
BEST_LR=$(python3 - <<'PY'
import pandas as pd
best = max(["1e-3","1e-4","1e-5"], key=lambda l: pd.read_csv(f"results/metrics/e2_resnet_lr{l}_history.csv").val_acc.max())
print(best)
PY
)
echo "BEST_LR=$BEST_LR" | tee results/metrics/best_lr.txt

# E4: input size (same 25% / 4 epochs / best lr): 32 vs 64 px
tr --model resnet --lr $BEST_LR --epochs 4 --train_fraction 0.25 --img_size 32 --run_name e4_resnet_img32
tr --model resnet --lr $BEST_LR --epochs 4 --train_fraction 0.25 --img_size 64 --run_name e4_resnet_img64

# E1: main comparison, full data. CNN: 3 seeds. ResNet: 1 seed.
for s in 42 43 44; do
  tr --model cnn --epochs $CNN_EP --seed $s --run_name e1_cnn_seed$s
done
tr --model resnet --lr $BEST_LR --epochs $RES_EP --seed 42 --run_name e1_resnet_seed42

# E3: training-set size (10/25/50%; 100% = E1 seed 42)
for f in 0.1 0.25 0.5; do
  tr --model cnn --epochs $CNN_EP --train_fraction $f --run_name e3_cnn_frac$f
  tr --model resnet --lr $BEST_LR --epochs $RES_EP --train_fraction $f --run_name e3_resnet_frac$f
done
echo ALL_DONE
