#!/usr/bin/env bash
set -euo pipefail

# Cross-both generalization experiment.
# All combinations where BOTH dataset AND model differ between train and val.

# ---- paths ----
ROOT=${ROOT:-"data/calibration_processed"}
EXP_ROOT=${EXP_ROOT:-"experiments/cross-both"}
PY=${PY:-python}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-"reliability/train.py"}
EVAL_SCRIPT=${EVAL_SCRIPT:-"reliability/eval.py"}

DATASETS=("csl" "phoenix")
MODELS=("two-stream" "spamo")

for SRC_DS in "${DATASETS[@]}"; do
  for TGT_DS in "${DATASETS[@]}"; do
    [[ "${SRC_DS}" == "${TGT_DS}" ]] && continue

    for SRC_M in "${MODELS[@]}"; do
      for TGT_M in "${MODELS[@]}"; do
        [[ "${SRC_M}" == "${TGT_M}" ]] && continue

        OUT_DIR="${EXP_ROOT}/${SRC_DS}_to_${TGT_DS}/${SRC_M}_to_${TGT_M}"
        mkdir -p "${OUT_DIR}"

        echo ">>> Cross-both: train=(${SRC_DS}, ${SRC_M})  →  val=(${TGT_DS}, ${TGT_M})"
        python "$TRAIN_SCRIPT" \
          --train-jsonl "${ROOT}/${SRC_DS}/${SRC_M}/minimal_components_dev.jsonl" \
          --val-jsonl   "${ROOT}/${TGT_DS}/${TGT_M}/minimal_components_test.jsonl" \
          --out-dir     "${OUT_DIR}"

        python "$EVAL_SCRIPT" \
          --train-out-dir "${OUT_DIR}" \
          --jsonl         "${ROOT}/${TGT_DS}/${TGT_M}/minimal_components_test.jsonl" \
          --out-dir       "${OUT_DIR}/eval_test"
      done
    done
  done
done
