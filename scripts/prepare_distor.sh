#!/usr/bin/env bash
set -euo pipefail

# Processes disturbance experiment outputs: for each (dataset, model, disturb_type, scalar),
# calls jsonl_to_fit.py to produce minimal JSONL files for training/evaluation.

# --------- knobs ---------
DATASETS=${DATASETS:-"phoenix csl"}
MODELS=${MODELS:-"spamo two-stream"}
SUB_FOLD=${SUB_FOLD:-"visual_greedy_rel"}
ROOT=${ROOT:-"data/outputs_with_baselines"}
OUT_ROOT=${OUT_ROOT:-"tmp_minjsonl"}
PY=${PY:-python}
SCRIPT=${SCRIPT:-"reliability/jsonl_to_fit.py"}
DRY_RUN=${DRY_RUN:-0}

usage() {
  echo "Usage: ROOT=... OUT_ROOT=... DATASETS='phoenix csl' MODELS='spamo two-stream' $0"
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }

lang_for_dataset() {
  local ds=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$ds" in
    phoenix|phoenix2014t) echo "de" ;;
    csl|csl-daily|csldaily) echo "zh" ;;
    bobsl|how2sign|youtube-asl) echo "en" ;;
    *) echo "en" ;;
  esac
}

for dataset in $DATASETS; do
  for model in $MODELS; do
    base_dir="$ROOT/$dataset/$model/$SUB_FOLD"

    dev_dir="$base_dir/dev"
    test_dir="$base_dir/test"
    if [[ ! -d "$dev_dir" || ! -d "$test_dir" ]]; then
      echo "SKIP: $dataset | $model (missing dev/test under $base_dir)" >&2
      continue
    fi

    DEV_NAMES=()
    while IFS= read -r name; do
      DEV_NAMES+=("$name")
    done < <(find "$dev_dir" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort)

    for name in "${DEV_NAMES[@]}"; do
      dev_jsonl="$dev_dir/$name/reliability_components.jsonl"
      test_jsonl="$test_dir/$name/reliability_components.jsonl"
      [[ -f "$dev_jsonl" && -f "$test_jsonl" ]] || continue

      # Split "disturb_type_scalar" → type + scalar
      scalar="${name##*_}"
      type="${name%_*}"

      out_dir="$OUT_ROOT/$dataset/$model/$type/$scalar"
      mkdir -p "$out_dir"

      lang="$(lang_for_dataset "$dataset")"

      dev_preds="$dev_dir/$name/preds.txt"
      test_preds="$test_dir/$name/preds.txt"
      dev_refs="$dev_dir/$name/refs.txt"
      test_refs="$test_dir/$name/refs.txt"

      CMD=( "$PY" "$SCRIPT"
            "--out-dir" "$out_dir"
            "--dataset" "$dataset"
            "--model" "$model"
            "--dev-jsonl" "$dev_jsonl"
            "--test-jsonl" "$test_jsonl"
            "--lang" "$lang"
          )

      if [[ "$lang" == "zh" ]]; then
        CMD+=( "--zh-tokenizer" "jieba" "--opencc" "t2s" )
      fi

      [[ -f "$dev_preds"  ]] && CMD+=( "--dev-preds" "$dev_preds" )
      [[ -f "$dev_refs"   ]] && CMD+=( "--dev-refs" "$dev_refs" )
      [[ -f "$test_preds" ]] && CMD+=( "--test-preds" "$test_preds" )
      [[ -f "$test_refs"  ]] && CMD+=( "--test-refs"  "$test_refs" )

      echo "[$dataset | $model | $type/$scalar]  -> $out_dir"
      if [[ "$DRY_RUN" -eq 1 ]]; then
        printf 'DRY: '; printf '%q ' "${CMD[@]}"; echo
      else
        "${CMD[@]}"
      fi
    done
  done
done
