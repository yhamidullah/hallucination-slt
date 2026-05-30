#!/usr/bin/env bash
set -euo pipefail

# Cross-model generalization experiment.
# For each dataset, trains on one model and evaluates on the other.

# ---- paths ----
ROOT=${ROOT:-"data/calibration_processed"}
EXP_ROOT=${EXP_ROOT:-"experiments/cross-model"}
PY=${PY:-python}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-"reliability/train.py"}
EVAL_SCRIPT=${EVAL_SCRIPT:-"reliability/eval.py"}

DATASETS=("csl" "phoenix")

for dataset in "${DATASETS[@]}"; do
  echo ">>> Cross-model: ${dataset}  (train=spamo → val=two-stream)"
  python "$TRAIN_SCRIPT" \
    --train-jsonl "${ROOT}/${dataset}/spamo/minimal_components_dev.jsonl" \
    --val-jsonl   "${ROOT}/${dataset}/two-stream/minimal_components_test.jsonl" \
    --out-dir     "${EXP_ROOT}/${dataset}/spamo_to_two-stream"

  python "$EVAL_SCRIPT" \
    --train-out-dir "${EXP_ROOT}/${dataset}/spamo_to_two-stream" \
    --jsonl         "${ROOT}/${dataset}/two-stream/minimal_components_test.jsonl" \
    --out-dir       "${EXP_ROOT}/${dataset}/spamo_to_two-stream/eval_test"

  echo ">>> Cross-model: ${dataset}  (train=two-stream → val=spamo)"
  python "$TRAIN_SCRIPT" \
    --train-jsonl "${ROOT}/${dataset}/two-stream/minimal_components_dev.jsonl" \
    --val-jsonl   "${ROOT}/${dataset}/spamo/minimal_components_test.jsonl" \
    --out-dir     "${EXP_ROOT}/${dataset}/two-stream_to_spamo"

  python "$EVAL_SCRIPT" \
    --train-out-dir "${EXP_ROOT}/${dataset}/two-stream_to_spamo" \
    --jsonl         "${ROOT}/${dataset}/spamo/minimal_components_test.jsonl" \
    --out-dir       "${EXP_ROOT}/${dataset}/two-stream_to_spamo/eval_test"
done
