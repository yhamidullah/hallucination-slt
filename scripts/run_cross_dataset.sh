#!/usr/bin/env bash
set -euo pipefail

# Cross-dataset generalization experiment.
# For each model, trains on one dataset and evaluates on the other.

# ---- paths ----
ROOT=${ROOT:-"data/calibration_processed"}
EXP_ROOT=${EXP_ROOT:-"experiments/cross-dataset"}
PY=${PY:-python}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-"reliability/train.py"}
EVAL_SCRIPT=${EVAL_SCRIPT:-"reliability/eval.py"}

MODELS=("two-stream" "spamo")

for model in "${MODELS[@]}"; do
  echo ">>> Cross-dataset: ${model}  (train=phoenix → val=csl)"
  python "$TRAIN_SCRIPT" \
    --train-jsonl "${ROOT}/phoenix/${model}/minimal_components_dev.jsonl" \
    --val-jsonl   "${ROOT}/csl/${model}/minimal_components_test.jsonl" \
    --out-dir     "${EXP_ROOT}/phoenix_to_csl/${model}"

  python "$EVAL_SCRIPT" \
    --train-out-dir "${EXP_ROOT}/phoenix_to_csl/${model}" \
    --jsonl         "${ROOT}/csl/${model}/minimal_components_test.jsonl" \
    --out-dir       "${EXP_ROOT}/phoenix_to_csl/${model}/eval_test"

  echo ">>> Cross-dataset: ${model}  (train=csl → val=phoenix)"
  python "$TRAIN_SCRIPT" \
    --train-jsonl "${ROOT}/csl/${model}/minimal_components_dev.jsonl" \
    --val-jsonl   "${ROOT}/phoenix/${model}/minimal_components_test.jsonl" \
    --out-dir     "${EXP_ROOT}/csl_to_phoenix/${model}"

  python "$EVAL_SCRIPT" \
    --train-out-dir "${EXP_ROOT}/csl_to_phoenix/${model}" \
    --jsonl         "${ROOT}/phoenix/${model}/minimal_components_test.jsonl" \
    --out-dir       "${EXP_ROOT}/csl_to_phoenix/${model}/eval_test"
done
