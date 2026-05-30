#!/usr/bin/env bash
set -euo pipefail

# Same-dataset / same-model experiment.
# Trains on dev split and evaluates on test split for each (dataset, model) pair.

# ---- paths ----
ROOT=${ROOT:-"data/calibration_processed"}      # output of prepare_fit.sh
EXP_ROOT=${EXP_ROOT:-"experiments/separate"}    # where trained runs are saved
PY=${PY:-python}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-"reliability/train.py"}
EVAL_SCRIPT=${EVAL_SCRIPT:-"reliability/eval.py"}

DATASETS=("csl" "phoenix")
MODELS=("two-stream" "spamo")

for dataset in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    echo ">>> Training on $dataset / $model"

    python "$TRAIN_SCRIPT" \
      --train-jsonl "${ROOT}/${dataset}/${model}/minimal_components_dev.jsonl" \
      --val-jsonl   "${ROOT}/${dataset}/${model}/minimal_components_test.jsonl" \
      --out-dir     "${EXP_ROOT}/${dataset}/${model}"

    echo ">>> Evaluating on $dataset / $model"
    python "$EVAL_SCRIPT" \
      --train-out-dir "${EXP_ROOT}/${dataset}/${model}" \
      --jsonl         "${ROOT}/${dataset}/${model}/minimal_components_test.jsonl" \
      --out-dir       "${EXP_ROOT}/${dataset}/${model}/eval_test"
  done
done
