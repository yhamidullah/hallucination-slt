#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score reliability from precomputed component arrays.
- Reads a JSONL with per-row component arrays:
    hidden_sensitivity, cross_attn_usage (with/without), r2_counterfactual (prob/log_margin/logit_margin, p_v_y, p0_y, pm_y),
    and optional baselines (token_entropy.per_token, token_perplexity.per_token_self).
- Computes per-token reliability r_t (default + calibrated weights).
- Pools {r_t} to sentence-level R with mean/harm/tail10/ewm/min.
- Writes a pooled CSV and a sidecar JSONL with token arrays for qualitative analyses.

Usage:
  python score_reliability_from_components.py \
      --jsonl /path/to/reliability_components.jsonl \
      --out-dir /path/to/out \
      --split test \
      --weights-calibrated /path/to/weights.json \
      --lin-cal 1.0 0.0
"""

import argparse, json, math, csv, sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ------------------ numeric helpers ------------------
def sanitize_float(x):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except Exception:
        return None

def _flatten(seq):
    if not isinstance(seq, (list, tuple)):
        return []
    out = []
    for x in seq:
        if isinstance(x, (list, tuple)):
            out.extend([sanitize_float(y) for y in x if sanitize_float(y) is not None])
        else:
            sx = sanitize_float(x)
            if sx is not None:
                out.append(sx)
    return out

def pool_vec(vec, tail_q=0.10, alpha=0.9):
    arr = [sanitize_float(v) for v in (vec or []) if sanitize_float(v) is not None]
    if not arr:
        return {"mean": None, "harm": None, "tail10": None, "ewm": None, "min": None}
    import numpy as np
    a = np.asarray(arr, dtype=float)
    T = a.size
    mean = float(a.mean())
    harm = float(T / max(1e-8, (1.0 / a.clip(min=1e-6)).sum()))
    k = max(1, int(math.ceil(tail_q * T)))
    tail10 = float(np.sort(a)[:k].mean())
    w = (alpha ** np.arange(T-1, -1, -1, dtype=float))
    ewm = float((w @ a) / max(1e-8, w.sum()))
    mn = float(a.min())
    return {"mean": mean, "harm": harm, "tail10": tail10, "ewm": ewm, "min": mn}

def _sigmoid(x):
    try:
        return 1.0/(1.0+math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def _align_length(*seqs):
    L = min((len(s) for s in seqs if isinstance(s, list) and len(s)>0), default=0)
    if L <= 0:
        return [list() for _ in seqs], 0
    out = []
    for s in seqs:
        if isinstance(s, list):
            out.append(s[:L])
        else:
            out.append([])
    return out, L

# ------------------ normalizers ------------------
def first_present(d: Dict[str, Any], keys, default=None):
    if not isinstance(d, dict):
        return default
    for k in keys:
        if isinstance(k, (list, tuple)):
            cur = d
            ok = True
            for kk in k:
                if not isinstance(cur, dict) or kk not in cur:
                    ok = False
                    break
                cur = cur[kk]
            if ok:
                return cur
        else:
            if k in d:
                return d[k]
    return default

def normalize_row(row: Dict[str, Any]):
    sid = first_present(row, ["sid", "id", "sample_id", "example_id", "name", ["meta","sid"]], "")
    pred = first_present(row, ["generated_text", "prediction", "pred", "hypothesis", "hyp", ["texts","pred"], ["output","text"]], "")
    ref  = first_present(row, ["reference_text", "reference", "ref", "target", "gold", ["texts","ref"], ["label","text"]], "")
    hs = first_present(row, ["hidden_sensitivity", "hidden", "hs", ["reliability","hidden_sensitivity"]], {})
    hs_dict = {"prob": hs} if isinstance(hs, list) else (hs if isinstance(hs, dict) else {})
    attn = first_present(row, ["cross_attn_usage", "cross_attention", "attn_usage", "attn", ["reliability","cross_attn_usage"]], {})
    attn_dict = {"prob": attn} if isinstance(attn, list) else (attn if isinstance(attn, dict) else {})
    r2 = first_present(row, ["r2_counterfactual", "r2", "counterfactual", "cf", ["reliability","r2_counterfactual"]], {})
    r2 = r2 if isinstance(r2, dict) else {}
    baselines = first_present(row, ["baselines", ["baselines", "reliability"]], {})
    baselines = baselines if isinstance(baselines, dict) else {}
    # optional condition tag (e.g., blur/downsample)
    condition = first_present(row, ["condition", ["meta","condition"]], None)
    dataset = first_present(row, ["dataset"], None)
    model = first_present(row, ["model"], None)
    split = first_present(row, ["split"], None)
    return sid, pred, ref, hs_dict, attn_dict, r2, baselines, condition, dataset, model, split

# ------------------ baselines pooling ------------------
def pools_from_baselines(baselines: Dict[str, Any]):
    out = {}
    if not isinstance(baselines, dict):
        return out
    te = first_present(baselines, ["token_entropy"], {})
    if isinstance(te, dict):
        ent_seq = first_present(te, ["per_token", ["per_token", "values"]], [])
        ent_pools = pool_vec(_flatten(ent_seq))
        out.update({f"ent_{k}": v for k, v in ent_pools.items()})
        log_base = te.get("log_base", None)
        if log_base is not None:
            out["entropy_log_base"] = log_base
    tp = first_present(baselines, ["token_perplexity"], {})
    if isinstance(tp, dict):
        ppl_self = first_present(tp, ["per_token_self", ["per_token_self", "values"]], [])
        ppl_pools = pool_vec(_flatten(ppl_self))
        out.update({f"pplself_{k}": v for k, v in ppl_pools.items()})
    return out

# ------------------ reliability computation ------------------
def compute_token_reliability_arrays(hs_dict, attn_dict, r2_dict, weights):
    hs_prob = (hs_dict or {}).get("prob", [])
    a_with  = (attn_dict or {}).get("scaled_with", []) or (attn_dict or {}).get("with", [])
    a_wo    = (attn_dict or {}).get("scaled_without", []) or (attn_dict or {}).get("without", [])
    attn_diff = []
    M = min(len(a_with), len(a_wo))
    for i in range(M):
        wi = a_with[i] if a_with[i] is not None else 0.0
        wo = a_wo[i]   if a_wo[i]   is not None else 0.0
        attn_diff.append((wi or 0.0) - (wo or 0.0))

    pvy   = (r2_dict or {}).get("p_v_y", [])
    p0y   = (r2_dict or {}).get("p0_y", [])
    pmy   = (r2_dict or {}).get("pm_y", [])
    logm  = (r2_dict or {}).get("log_margin", [])
    logit = (r2_dict or {}).get("logit_margin", [])
    probm = (r2_dict or {}).get("prob", [])

    (hs_prob, attn_diff, pvy, p0y, pmy, logm, logit, probm), T = _align_length(
        hs_prob, attn_diff, pvy, p0y, pmy, logm, logit, probm
    )

    delta_clean = [( (pvy[i] or 0.0) - (p0y[i] or 0.0) ) for i in range(T)]
    delta_mis   = [( (pvy[i] or 0.0) - (pmy[i] or 0.0) ) for i in range(T)]

    def _rt_for(wset):
        w_fb = wset.get("w_fb", [1.0, 1.0])
        w_cf = wset.get("w_cf", [1.0, 1.0, 1.0, 1.0, 1.0])
        b    = wset.get("b", 0.0)
        rts = []
        for i in range(T):
            fb = w_fb[0]*(hs_prob[i] or 0.0) + w_fb[1]*(attn_diff[i] or 0.0)
            cf = (w_cf[0]*(logm[i] or 0.0) +
                  w_cf[1]*(logit[i] or 0.0) +
                  w_cf[2]*(probm[i] or 0.0) +
                  w_cf[3]*(delta_clean[i] or 0.0) +
                  w_cf[4]*(delta_mis[i] or 0.0))
            rts.append(_sigmoid(fb + cf + b))
        return rts

    r_t_default = _rt_for(weights.get("default", {}))
    r_t_calib   = _rt_for(weights.get("calibrated", {}))

    pools_def = pool_vec(r_t_default)
    pools_cal = pool_vec(r_t_calib)

    return {
        "r_t_default": r_t_default,
        "R_default": {f"r_{k}": v for k, v in pools_def.items()},
        "r_t_calib": r_t_calib,
        "R_calib":   {f"r_{k}": v for k, v in pools_cal.items()},
        "components": {
            "hs_prob": hs_prob,
            "attn_diff": attn_diff,
            "log_margin": logm,
            "logit_margin": logit,
            "prob_margin": probm,
            "delta_clean": delta_clean,
            "delta_mis": delta_mis,
        }
    }

# ------------------ main ------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="Input JSONL with reliability components")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights-calibrated", help="Path to JSON with calibrated weights (w_fb, w_cf, b)")
    ap.add_argument("--lin-cal", nargs=2, type=float, default=[1.0, 0.0], help="Linear calibration for pooled R: alpha beta")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # default + (optional) calibrated weights
    RELIABILITY_WEIGHTS = {
        "default": {"w_fb":[1.0, 1.0], "w_cf":[1.0, 1.0, 1.0, 1.0, 1.0], "b": 0.0},
        "calibrated": {"w_fb":[1.0, 1.0], "w_cf":[1.0, 1.0, 1.0, 1.0, 1.0], "b": 0.0}
    }
    if args.weights_calibrated:
        try:
            with open(args.weights_calibrated, "r", encoding="utf-8") as f:
                w = json.load(f)
            # Expect keys: w_fb (len=2), w_cf (len=5), b (float)
            RELIABILITY_WEIGHTS["calibrated"] = {
                "w_fb": w.get("w_fb", [1.0, 1.0]),
                "w_cf": w.get("w_cf", [1.0]*5),
                "b":    w.get("b", 0.0),
            }
        except Exception as e:
            sys.stderr.write(f"[warn] failed to load calibrated weights: {e}\n")

    alpha, beta = args.lin_cal
    def lincal(x):
        return None if x is None else (alpha * x + beta)

    # IO
    in_path = Path(args.jsonl)
    if not in_path.exists():
        sys.stderr.write(f"[err] input not found: {in_path}\n")
        sys.exit(2)

    # outputs
    csv_path = out_dir / f"reliability_pooled_{args.split}.csv"
    sidecar_path = out_dir / f"reliability_scored_{args.split}.jsonl"

    # process
    rows_for_csv = []
    n_in, n_ok = 0, 0

    with in_path.open("r", encoding="utf-8") as rf, sidecar_path.open("w", encoding="utf-8") as sf:
        for line in rf:
            line = line.strip()
            if not line: 
                continue
            n_in += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            sid, pred, ref, hs_dict, attn_dict, r2, baselines, condition, dataset, model, split_row = normalize_row(row)
            rel = compute_token_reliability_arrays(hs_dict, attn_dict, r2, RELIABILITY_WEIGHTS)
            # linear calibration on pooled R
            Rdef_lin = {k: lincal(v) for k, v in rel["R_default"].items()}
            Rcal_lin = {k: lincal(v) for k, v in rel["R_calib"].items()}

            # CSV row (pools only)
            csv_row = {
                "dataset": dataset or row.get("dataset",""),
                "model": model or row.get("model",""),
                "split": split_row or row.get("split", args.split),
                "sid": sid,
                "chair_i_sent": row.get("chair_i_sent"),
                "has_hallu_sent": row.get("has_hallu_sent"),
                "condition": condition or row.get("condition",""),
            }
            csv_row.update(rel["R_default"])
            csv_row.update({f"{k}_lin": v for k, v in Rdef_lin.items()})
            csv_row.update({f"cal_{k}": v for k, v in rel["R_calib"].items()})
            csv_row.update({f"cal_{k}_lin": v for k, v in Rcal_lin.items()})
            csv_row.update(pools_from_baselines(baselines))
            rows_for_csv.append(csv_row)

            # sidecar JSONL (token arrays)
            sf.write(json.dumps({
                "dataset": csv_row["dataset"],
                "model": csv_row["model"],
                "split": csv_row["split"],
                "sid": sid,
                "predicted": pred or row.get("predicted",""),
                "reference": ref or row.get("reference",""),
                "condition": csv_row["condition"],
                "r_t_default": rel["r_t_default"],
                "r_t_calib": rel["r_t_calib"],
                "components": rel["components"],
                "R_default": rel["R_default"],
                "R_calib": rel["R_calib"],
                "R_default_lin": Rdef_lin,
                "R_calib_lin": Rcal_lin,
                "chair_i_sent": row.get("chair_i_sent"),
                "has_hallu_sent": row.get("has_hallu_sent"),
            }, ensure_ascii=False) + "\n")
            n_ok += 1

    if rows_for_csv:
        with csv_path.open("w", newline="", encoding="utf-8") as wf:
            writer = csv.DictWriter(wf, fieldnames=list(rows_for_csv[0].keys()))
            writer.writeheader()
            writer.writerows(rows_for_csv)

    print(f"[done] processed {n_ok}/{n_in} rows")
    print(f"[out] CSV: {csv_path}")
    print(f"[out] JSONL: {sidecar_path}")

if __name__ == "__main__":
    main()
