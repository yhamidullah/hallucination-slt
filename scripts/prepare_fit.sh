#!/usr/bin/env bash
set -euo pipefail

# --------- knobs (with sane defaults) ---------
DATASETS=${DATASETS:-"phoenix csl"}
MODELS=${MODELS:-"spamo two-stream"}
SUB_FOLD=${SUB_FOLD:-"visual_greedy_rel"}
VARIANT=${VARIANT:-"noise_0.0"}   # optional extra subfolder; script will auto-fallback if absent
ROOT=${ROOT:-"data/outputs_with_baselines"}
OUT_ROOT=${OUT_ROOT:-"tmp_minjsonl"}
PY=${PY:-python}
SCRIPT=${SCRIPT:-"reliability/jsonl_to_fit.py"}
DRY_RUN=${DRY_RUN:-0}

usage() {
  echo "Usage:"
  echo "  DATASETS='phoenix csl' MODELS='spamo two-stream' SUB_FOLD='visual_greedy_rel' \\"
  echo "  VARIANT='noise_0.0' ROOT='data/outputs_with_baselines' OUT_ROOT='tmp_minjsonl' \\"
  echo "  $0"
  echo
  echo "Optional: DRY_RUN=1  # print commands without executing"
}

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && { usage; exit 0; }

lang_for_dataset() {
  local ds
  ds=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  case "$ds" in
    phoenix|phoenix2014t) echo "de" ;;
    csl|csl-daily|csldaily) echo "zh" ;;
    bobsl|how2sign|youtube-asl) echo "en" ;;
    *) echo "en" ;;
  esac
}

resolve_split_dir() {
  local base="$1"
  local variant="$2"
  if [[ -n "$variant" && -d "$base/$variant" ]]; then
    printf '%s' "$base/$variant"
  else
    printf '%s' "$base"
  fi
}

for dataset in $DATASETS; do
  for model in $MODELS; do
    base_dir="$ROOT/$dataset/$model/$SUB_FOLD"
    split_root="$(resolve_split_dir "$base_dir" "$VARIANT")"

    dev_jsonl="$split_root/dev/reliability_components.jsonl"
    test_jsonl="$split_root/test/reliability_components.jsonl"

    dev_preds="$split_root/dev/preds.txt"
    test_preds="$split_root/test/preds.txt"
    dev_refs="$split_root/dev/refs.txt"
    test_refs="$split_root/test/refs.txt"

    out_dir="$OUT_ROOT/$dataset/$model"
    mkdir -p "$out_dir"

    if [[ ! -f "$dev_jsonl" || ! -f "$test_jsonl" ]]; then
      [[ ! -f "$dev_jsonl"  ]] && echo "WARN: missing DEV jsonl:  $dev_jsonl" >&2
      [[ ! -f "$test_jsonl" ]] && echo "WARN: missing TEST jsonl: $test_jsonl" >&2
      echo "SKIP: $dataset | $model"
      continue
    fi

    lang="$(lang_for_dataset "$dataset")"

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
    [[ -f "$dev_refs"   ]] && CMD+=( "--dev-refs"  "$dev_refs"  )
    [[ -f "$test_preds" ]] && CMD+=( "--test-preds" "$test_preds" )
    [[ -f "$test_refs"  ]] && CMD+=( "--test-refs"  "$test_refs"  )

    echo "[$dataset | $model] lang=$lang  base=$split_root  -> $out_dir"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf 'DRY: '; printf '%q ' "${CMD[@]}"; echo
    else
      "${CMD[@]}"
    fi
  done
done
