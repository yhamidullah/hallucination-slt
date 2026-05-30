#!/usr/bin/env bash
set -euo pipefail

# Degradation experiment: trains on clean data (dev split) and evaluates
# on each disturbance condition (from prepare_distor.sh output).

# ---- knobs ----
TRAIN_ROOT=${TRAIN_ROOT:-"data/calibration_processed"}
DISTURB_ROOT=${DISTURB_ROOT:-"data/disturb_processed"}
EXP_ROOT=${EXP_ROOT:-"experiments/degradation"}
PY=${PY:-python}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-"reliability/train.py"}
EVAL_SCRIPT=${EVAL_SCRIPT:-"reliability/eval.py"}

usage() {
  cat <<EOF
Usage: TRAIN_ROOT=... DISTURB_ROOT=... EXP_ROOT=... $0

Traverses: \${DISTURB_ROOT}/<dataset>/<model>/<disturb_type>/<scalar>/
For each leaf, trains on clean dev data and evaluates on the disturbed test split.
EOF
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }

while IFS= read -r -d '' ds_dir; do
  dataset="$(basename "$ds_dir")"

  while IFS= read -r -d '' md_dir; do
    model="$(basename "$md_dir")"

    while IFS= read -r -d '' dist_dir; do
      disturb="$(basename "$dist_dir")"

      while IFS= read -r -d '' sc_dir; do
        scalar="$(basename "$sc_dir")"

        train_jsonl="${TRAIN_ROOT}/${dataset}/${model}/minimal_components_dev.jsonl"
        val_jsonl="${DISTURB_ROOT}/${dataset}/${model}/${disturb}/${scalar}/minimal_components_test.jsonl"
        out_dir="${EXP_ROOT}/${dataset}/${model}/${disturb}/${scalar}"

        if [[ ! -f "$train_jsonl" ]]; then
          echo "SKIP: missing train-jsonl: $train_jsonl" >&2
          continue
        fi
        if [[ ! -f "$val_jsonl" ]]; then
          echo "SKIP: missing val-jsonl: $val_jsonl" >&2
          continue
        fi

        mkdir -p "$out_dir"
        echo ">>> ${dataset}/${model}/${disturb}/${scalar}"

        "$PY" "$TRAIN_SCRIPT" \
          --train-jsonl "$train_jsonl" \
          --val-jsonl   "$val_jsonl" \
          --out-dir     "$out_dir"

        "$PY" "$EVAL_SCRIPT" \
          --train-out-dir "$out_dir" \
          --jsonl         "$val_jsonl" \
          --out-dir       "${out_dir}/eval_test"

      done < <(find "$dist_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
    done < <(find "$md_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
  done < <(find "$ds_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
done < <(find "$DISTURB_ROOT" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
