#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scan runs and write SacreBLEU summaries next to your processed outputs.

Reads from:
  ROOT/<dataset>/<model>/visual_greedy_rel/{dev,test}/<disturbtypename_scalar>/{preds.txt,refs.txt}

Writes to:
  OUT_ROOT/<dataset>/<model>/<disturbtypename>/<scalar>/sacrebleu_summary_{dev,test}.json
"""
import argparse, json, sys
from pathlib import Path

def read_lines(p: Path):
    return [ln.rstrip("\n") for ln in p.read_text(encoding="utf-8").splitlines()]

import sacrebleu as sb

def compute_metrics(sys_lines, ref_lines):
    refs = [ref_lines]

    # BLEU (standard)
    bleu_metric = sb.metrics.BLEU(effective_order=True, smooth_method="exp", force=True)
    bleu = bleu_metric.corpus_score(sys_lines, refs)

    # Extract overall BLEU and per-ngram precisions (BLEU-1..4)
    bleu_all = bleu.score
    bleu_precisions = {f"BLEU-{i+1}": p for i, p in enumerate(bleu.precisions)}

    # chrF2 (chrF++)
    chrf_metric = sb.metrics.CHRF(beta=2, word_order=2)
    chrf = chrf_metric.corpus_score(sys_lines, refs)

    return {
        "BLEU": bleu_all,
        "chrF2": chrf.score,
        "BLEU-1": bleu_precisions["BLEU-1"],
        "BLEU-2": bleu_precisions["BLEU-2"],
        "BLEU-3": bleu_precisions["BLEU-3"],
        "BLEU-4": bleu_precisions["BLEU-4"],
        "nrefs": len(refs),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Input root containing dataset/model/visual_greedy_rel/{dev,test}/...")
    ap.add_argument("--out_root", required=True, help="Output root where processed jsons live")
    ap.add_argument("--datasets", default="phoenix csl", help="Space-separated list")
    ap.add_argument("--models", default="spamo two-stream", help="Space-separated list")
    ap.add_argument("--sub-fold", default="visual_greedy_rel")
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.out_root)
    datasets = args.datasets.split()
    models = args.models.split()

    missing = 0
    total = 0

    for ds in datasets:
        for md in models:
            base = root / ds / md / args.sub_fold
            dev_dir = base / "dev"
            test_dir = base / "test"
            for split_name, split_dir in (("dev", dev_dir), ("test", test_dir)):
                if not split_dir.is_dir():
                    print(f"[skip] {ds}/{md} missing split dir: {split_dir}", file=sys.stderr)
                    continue
                for sub in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
                    total += 1
                    name = sub.name  # disturbtypename_scalar
                    # split into type and scalar (last '_' separates)
                    if "_" not in name:
                        print(f"[warn] {ds}/{md}/{split_name}/{name} doesn't match 'type_scalar'; skipping", file=sys.stderr)
                        missing += 1
                        continue
                    scalar = name.split("_")[-1]
                    dtype = name[:-(len(scalar)+1)]

                    preds = sub / "preds.txt"
                    refs  = sub / "refs.txt"
                    if not preds.exists() or not refs.exists():
                        print(f"[warn] missing preds/refs: {preds if not preds.exists() else ''} {refs if not refs.exists() else ''}", file=sys.stderr)
                        missing += 1
                        continue

                    sys_lines = read_lines(preds)
                    ref_lines = read_lines(refs)
                    if len(sys_lines) != len(ref_lines) or len(sys_lines) == 0:
                        print(f"[warn] length mismatch/empty in {preds} vs {refs}", file=sys.stderr)
                        missing += 1
                        continue

                    try:
                        metrics = compute_metrics(sys_lines, ref_lines)
                    except Exception as e:
                        print(f"[err] sacrebleu failed on {ds}/{md}/{name}/{split_name}: {e}", file=sys.stderr)
                        missing += 1
                        continue

                    out_dir = out_root / ds / md / dtype / scalar
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"sacrebleu_summary_{split_name}.json"
                    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                    print(f"[ok] {ds}/{md}/{dtype}/{scalar} -> {out_path}")

    print(f"Done. processed={total} issues={missing}")

if __name__ == "__main__":
    main()
