#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch reliability fusion with EARLY POOLING (no token masking headaches).
Adds explicit Confidence baselines (from p_v_y) and a meta-lite combiner.

Features:
  • Base 7 channels (hs_prob, attn_diff, log_margin, logit_margin, prob_margin, delta_clean, delta_mis)
  • Optional extra channels if present in JSONL:
      - H_delta (entropy(cf) - entropy(vid))     [needs token-level full probs]
      - KL_v_cf, JS_v_cf                         [needs token-level full probs]
      - gap_delta (top2 logit gap vid - cf)      [needs token-level logits]
      - pvid_y, p0_y (chosen-token probs)
  • Pools per channel: mean, tail10, tail25, harmonic  → concatenated
  • Scaling: --scale {none,standard,robust,minmax,robust+standard}
  • NaN-safe per-column median imputation (fit on train)
  • Token-fusion models:
      M1: Logistic on mean-pooled → predict non-hallucination (1 - y_bin)
      M2: Logistic on tail10-pooled → predict non-hallucination
      M3: Linear on mean-pooled → predict reliability ≈ 1 - CHAIR
      M4: Linear on tail10-pooled → predict reliability ≈ 1 - CHAIR
  • Sentence baselines (sklearn):
      M5: Ridge on mean-pooled → CHAIR
      M6: Logistic on mean-pooled → has_hallu
      M7: Ridge(+interactions) on mean-pooled → CHAIR
  • Baseline confidence:
      B-conf-mean / tail10 / tail25 from pooled pvid_y (prob of selected token under clean run)
  • Meta-lite combiner (M8):
      RidgeCV over bases: [M1, M2, sigmoid(M3), sigmoid(M4), CONF_mean, CONF_tail10, CONF_tail25]
  • Calibration:
      - Linear (CHAIR ≈ α·(1 - R) + β) → saved as calib_*.json
      - Isotonic (for reporting corr only), saved stats in summary

Usage:
  python fit_reliability_earlypool_pt.py \
     --train-jsonl data/dev/reliability_components.jsonl \
     --val-jsonl   data/test/reliability_components.jsonl \
     --out-dir out/phoenix/spamo \
     --scale robust+standard --batch-size 128 --log-epochs 800 --lin-epochs 800
"""

import argparse, json, math, warnings
import csv
from pathlib import Path

def _extend_with_aliases(ecdf_payload):
    # Duplicate entries under common CSV header variants to avoid name mismatches.
    aliases = {}
    def add_alias(src, *alts):
        if src in ecdf_payload:
            for a in alts:
                if a not in ecdf_payload:
                    aliases[a] = ecdf_payload[src]
    # Core heads
    add_alias("M1_mean_logistic", "M1_mean", "m1_mean_logistic", "m1_mean")
    add_alias("M2_tail10_logistic", "M2_tail10", "m2_tail10_logistic", "m2_tail10")
    add_alias("M3_mean_linear", "M3_mean", "M3_mean_raw", "m3_mean", "m3_mean_linear", "m3_mean_raw")
    add_alias("M4_tail10_linear", "M4_tail10", "M4_tail10_raw", "m4_tail10", "m4_tail10_linear", "m4_tail10_raw")
    # Meta
    add_alias("M8_meta_lite", "M8", "m8", "m8_meta", "m8_meta_lite")
    # Classical baselines
    add_alias("M5_ridge", "M5", "m5", "ridge_mean")
    add_alias("M6_logreg", "M6", "m6", "logreg_mean")
    add_alias("M7_ridge_interact", "M7", "m7", "ridge_interact_mean")
    # Confidence baselines
    add_alias("B-conf-mean", "CONF_mean", "conf_mean", "b_conf_mean", "confidence_mean")
    add_alias("B-conf-tail10", "CONF_tail10", "conf_tail10", "b_conf_tail10", "confidence_tail10")
    add_alias("B-conf-tail25", "CONF_tail25", "conf_tail25", "b_conf_tail25", "confidence_tail25")
    # Entropy baselines
    add_alias("B-entropy-mean", "entropy_mean", "token_entropy_mean", "H_mean")
    add_alias("B-entropy-tail10", "entropy_tail10", "token_entropy_tail10", "H_tail10")
    add_alias("B-entropy-tail25", "entropy_tail25", "token_entropy_tail25", "H_tail25")
    add_alias("B-entropy-harm", "entropy_harm", "token_entropy_harm", "H_harm")
    # Perplexity baselines
    add_alias("B-ppl-mean", "ppl_mean", "token_perplexity_mean")
    add_alias("B-ppl-tail10", "ppl_tail10", "token_perplexity_tail10")
    add_alias("B-ppl-tail25", "ppl_tail25", "token_perplexity_tail25")
    add_alias("B-ppl-harm", "ppl_harm", "token_perplexity_harm")
    # Hyphen/underscore/case-insensitive variants
    extra = {}
    for k, v in {**ecdf_payload, **aliases}.items():
        k_us = k.replace("-", "_")
        k_hy = k.replace("_", "-")
        for kk in {k_us, k_hy, k_us.lower(), k_hy.lower(), k.lower()}:
            if kk not in ecdf_payload and kk not in aliases and kk not in extra:
                extra[kk] = v
    aliases.update(extra)
    ecdf_payload.update(aliases)


from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import roc_auc_score, average_precision_score, r2_score, accuracy_score
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression

warnings.filterwarnings("ignore", category=UserWarning)


#####

# -------------------------- misc --------------------------

def now_iso(): return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def set_seed(seed: int = 1337):
    np.random.seed(seed);
    torch.manual_seed(seed)


# -------------------------- config --------------------------

BASE_FEATURES = [
    "hs_prob",
    "attn_diff",
    "log_margin", "logit_margin", "prob_margin",
    "delta_clean", "delta_mis",
]

EXTRA_FEATURES = [
    "pvid_y", "p0_y",
]


# -------------------------- helpers --------------------------

def quantile_scale_to_01(v, q_low=0.10, q_high=0.90):
    v = np.asarray(v, dtype=float)
    if v.size == 0: return v
    lo = np.quantile(v, q_low);
    hi = np.quantile(v, q_high)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12:
        return np.zeros_like(v)
    out = (v - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def _safe_arr(x):
    try:
        a = np.asarray(x, dtype=float)
        return a if a.ndim >= 1 else np.zeros(0, dtype=float)
    except Exception:
        return np.zeros(0, dtype=float)


def entropy_from_probs(p, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    s = p.sum(axis=1, keepdims=True)
    s = np.clip(s, eps, None)
    P = p / s
    return -np.sum(P * np.log(P), axis=1)


def dump_meta_inputs_csv(path, sids, chair, has_hallu, bases_dict, meta_pred=None):
    import csv
    cols = ["sid", "chair", "has_hallu"] + list(bases_dict.keys()) + (["M8_meta"] if meta_pred is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        n = len(sids)
        for i in range(n):
            row = [sids[i], chair[i], has_hallu[i]]
            for k in bases_dict.keys():
                v = bases_dict[k][i]
                row.append(v if np.isfinite(v) else "")
            if meta_pred is not None:
                m = meta_pred[i]
                row.append(m if np.isfinite(m) else "")
            w.writerow(row)


def dump_meta_inputs_csv_named(path, sids, chair, has_hallu, bases_dict, meta_pred=None, meta_name="META"):
    import csv
    cols = ["sid", "chair", "has_hallu"] + list(bases_dict.keys()) + ([meta_name] if meta_pred is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        n = len(sids)
        for i in range(n):
            row = [sids[i], chair[i], has_hallu[i]]
            for k in bases_dict.keys():
                v = bases_dict[k][i]
                row.append(v if np.isfinite(v) else "")
            if meta_pred is not None:
                m = meta_pred[i]
                row.append(m if np.isfinite(m) else "")
            w.writerow(row)


def kl_rows(p, q, eps=1e-12):
    p = np.clip(p, eps, 1.0);
    q = np.clip(q, eps, 1.0)
    p /= p.sum(axis=1, keepdims=True);
    q /= q.sum(axis=1, keepdims=True)
    return np.sum(p * np.log(p / q), axis=1)


def js_rows(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_rows(p, m) + 0.5 * kl_rows(q, m)


def top2_gap(logits):
    # logits: [T, V]
    if logits.size == 0: return np.zeros(0, dtype=float)
    top1 = logits.max(axis=1)
    second = np.partition(logits, -2, axis=1)[:, -2]
    return top1 - second


def pool_mean(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()) if v.size else np.nan


def pool_tail(v, frac=0.10):
    v = np.asarray(v, dtype=float)
    if v.size == 0: return np.nan
    k = max(4, int(math.ceil(frac * v.size)))
    return float(np.sort(v)[:k].mean())


def pool_harm(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0: return np.nan
    return float(v.size / max(1e-8, (1.0 / np.clip(v, 1e-6, None)).sum()))


# -------------------------- feature extraction --------------------------

def extract_channels(row):
    """
    Returns dict: name -> per-token array (np.float, shape [T])
    Base channels always attempted; extras only if present.
    """
    rel = row.get("reliability", row)

    # hidden sensitivity
    hs = rel.get("hidden_sensitivity", row.get("hidden_sensitivity", {}))
    if isinstance(hs, list): hs = {"prob": hs}
    # some exporters put angle+prob; both ok. we take "prob" if present, else angle
    hs_prob = _safe_arr(hs.get("prob", hs.get("angle", [])))

    # cross-attention usage with/without, per-seq quantile scaling, diff
    attn = rel.get("cross_attn_usage", row.get("cross_attn_usage", {}))
    if isinstance(attn, list): attn = {"prob": attn}
    with_a = _safe_arr(attn.get("scaled_with") or attn.get("with") or [])
    wo_a = _safe_arr(attn.get("scaled_without") or attn.get("without") or [])
    with_scaled = quantile_scale_to_01(with_a) if with_a.size else with_a
    wo_scaled = quantile_scale_to_01(wo_a) if wo_a.size else wo_a
    attn_diff = (with_scaled - wo_scaled) if with_scaled.size and wo_scaled.size else np.zeros(0, dtype=float)

    # counterfactual scalars
    r2 = rel.get("r2_counterfactual", row.get("r2_counterfactual", {}))
    pvy = _safe_arr(r2.get("p_v_y", []))
    p0y = _safe_arr(r2.get("p0_y", []))
    pmy = _safe_arr(r2.get("pm_y", []))
    logm = _safe_arr(r2.get("log_margin", []))
    logit = _safe_arr(r2.get("logit_margin", []))
    probm = _safe_arr(r2.get("prob", []))
    T = min([x.size for x in [pvy, p0y, pmy, logm, logit, probm] if x.size > 0], default=0)
    if T > 0:
        pvy, p0y, pmy, logm, logit, probm = pvy[:T], p0y[:T], pmy[:T], logm[:T], logit[:T], probm[:T]
        delta_clean = (pvy - p0y)
        delta_mis = (pvy - pmy)
    else:
        delta_clean = np.zeros(0, dtype=float)
        delta_mis = np.zeros(0, dtype=float)

    out = {
        "hs_prob": hs_prob,
        "attn_diff": attn_diff,
        "log_margin": logm,
        "logit_margin": logit,
        "prob_margin": probm,
        "delta_clean": delta_clean,
        "delta_mis": delta_mis,
        # extras (best-effort)
        "pvid_y": pvy,  # <-- confidence baseline comes from here
        "p0_y": p0y,
    }

    # Optional full distributions/logits for extras
    r2 = rel.get("r2_counterfactual", {})
    probs_vid = r2.get("probs_vid") or r2.get("p_vid_full")
    probs_cf = r2.get("probs_cf")
    probs_0 = r2.get("probs_0")
    probs_mis = r2.get("probs_mis")

    z_vid = r2.get("logits_vid")
    z_cf = r2.get("logits_cf")
    z_0 = r2.get("logits_0")
    z_mis = r2.get("logits_mis")

    try:
        if probs_vid is not None and (probs_cf is not None or (probs_0 is not None and probs_mis is not None)):
            Pv = np.array(probs_vid, dtype=float)
            if probs_cf is not None:
                Pc = np.array(probs_cf, dtype=float)
            else:
                P0 = np.array(probs_0, dtype=float)
                Pm = np.array(probs_mis, dtype=float)
                Pc = np.maximum(P0, Pm)
            T2 = min(Pv.shape[0], Pc.shape[0])
            Pv, Pc = Pv[:T2], Pc[:T2]
            out["H_delta"] = entropy_from_probs(Pc) - entropy_from_probs(Pv)
            out["KL_v_cf"] = kl_rows(Pv, Pc)
            out["JS_v_cf"] = js_rows(Pv, Pc)
    except Exception:
        pass

    try:
        if z_vid is not None and (z_cf is not None or (z_0 is not None and z_mis is not None)):
            Zv = np.array(z_vid, dtype=float)
            if z_cf is not None:
                Zc = np.array(z_cf, dtype=float)
            else:
                Z0 = np.array(z_0, dtype=float);
                Zm = np.array(z_mis, dtype=float)
                top0 = Z0.max(axis=1);
                topm = Zm.max(axis=1)
                Zc = np.where((top0 >= topm)[:, None], Z0, Zm)
            T3 = min(Zv.shape[0], Zc.shape[0])
            Zv, Zc = Zv[:T3], Zc[:T3]
            out["gap_delta"] = top2_gap(Zv) - top2_gap(Zc)
    except Exception:
        pass

    return out


def load_rows_earlypool(jsonl_path):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            ln = ln.strip()
            if not ln: continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            chans = extract_channels(row)
            feat_names = [k for k in (BASE_FEATURES + EXTRA_FEATURES) if k in chans and chans[k].size > 0]
            # if len([k for k in BASE_FEATURES if chans.get(k, np.zeros(0)).size > 0]) < 3:
            #    continue
            chair = row.get("chair_i_sent", None)
            y_bin = int(bool(row.get("has_hallu_sent", False)))

            blocks = {}
            blocks["mean"] = np.array([pool_mean(chans.get(k, [])) for k in feat_names], dtype=float)
            blocks["tail10"] = np.array([pool_tail(chans.get(k, []), .10) for k in feat_names], dtype=float)
            blocks["tail25"] = np.array([pool_tail(chans.get(k, []), .25) for k in feat_names], dtype=float)
            blocks["harm"] = np.array([pool_harm(chans.get(k, [])) for k in feat_names], dtype=float)
            # ---- baseline pools (token entropy & self-perplexity) ----
            _bp_entropy = {}
            _bp_perplex = {}
            try:
                baselines = row.get("baselines", {}) or {}
                te = baselines.get("token_entropy", {}) or {}
                tp = baselines.get("token_perplexity", {}) or {}
                te_p = te.get("pools", {}) or {}
                tp_p = tp.get("pools_self", {}) or {}
                for k in ["mean", "tail10", "tail25", "harm"]:
                    if k in te_p:
                        _bp_entropy[k] = float(te_p.get(k, float("nan")))
                    if k in tp_p:
                        _bp_perplex[k] = float(tp_p.get(k, float("nan")))
            except Exception:
                _bp_entropy = {}
                _bp_perplex = {}

            # pvid_y pools stored separately so M8 confidence baseline works
            # without polluting the M1–M4 feature set
            _conf_pools = {}
            if "pvid_y" in chans and chans["pvid_y"].size > 0:
                _conf_pools = {
                    "mean":   pool_mean(chans["pvid_y"]),
                    "tail10": pool_tail(chans["pvid_y"], .10),
                    "tail25": pool_tail(chans["pvid_y"], .25),
                }

            rows.append({
                "sid": row.get("sid", f"row#{i}"),
                "feat_names": feat_names,
                "blocks": blocks,
                "y_bin": float(y_bin),
                "y_cont": float(chair) if chair is not None else np.nan,
                "_channels_present": {k: (k in chans and chans[k].size > 0) for k in feat_names},
                "_baseline_pools": {"entropy": _bp_entropy, "perplexity": _bp_perplex},
                "_conf_pools": _conf_pools,
            })
    return rows


# -------------------------- align & assemble matrices --------------------------

def assemble_matrix(rows, target_feat_names):
    D = len(target_feat_names)
    X_mean = np.full((len(rows), D), np.nan, dtype=float)
    X_t10 = np.full((len(rows), D), np.nan, dtype=float)
    X_t25 = np.full((len(rows), D), np.nan, dtype=float)
    X_harm = np.full((len(rows), D), np.nan, dtype=float)
    yb = np.zeros((len(rows),), dtype=float)
    yc = np.full((len(rows),), np.nan, dtype=float)

    name2idx = {n: i for i, n in enumerate(target_feat_names)}

    for i, ex in enumerate(rows):
        yb[i] = ex["y_bin"];
        yc[i] = ex["y_cont"]
        fn = ex["feat_names"];
        idxs = [name2idx[n] for n in fn]
        blk = ex["blocks"]
        X_mean[i, idxs] = blk["mean"]
        X_t10[i, idxs] = blk["tail10"]
        X_t25[i, idxs] = blk["tail25"]
        X_harm[i, idxs] = blk["harm"]

    return X_mean, X_t10, X_t25, X_harm, yb, yc


# helper to pull a single pooled vector for a named channel (e.g., pvid_y)
def extract_pool_vector(rows, pool: str, feature_name: str):
    vals = []
    for ex in rows:
        if feature_name in ex["feat_names"]:
            j = ex["feat_names"].index(feature_name)
            vals.append(float(ex["blocks"][pool][j]))
        else:
            vals.append(np.nan)
    return np.array(vals, dtype=float)


def extract_baseline_vector(rows, baseline_key: str, pool: str):
    vals = []
    for ex in rows or []:
        bp = ex.get("_baseline_pools", {})
        v = ((bp.get(baseline_key, {}) or {}).get(pool, float("nan")))
        vals.append(float(v) if (v is not None and (v == v)) else float("nan"))
    return np.array(vals, dtype=float)


# -------------------------- scaling + imputation --------------------------

def make_scaler(kind: str):
    k = (kind or "none").lower()
    if k == "none":     return None
    if k == "standard": return StandardScaler(with_mean=True, with_std=True)
    if k == "robust":   return RobustScaler(with_centering=True, with_scaling=True, quantile_range=(10.0, 90.0))
    if k == "minmax":   return MinMaxScaler(feature_range=(0.0, 1.0))
    raise ValueError(f"unknown scaler kind: {kind}")


def _to_jsonable(x):
    try:
        import numpy as _np
        if isinstance(x, _np.ndarray): return x.astype(float).tolist()
    except Exception:
        pass
    return x


def apply_chain_scaler(X_tr, X_va, chain, tag, out_dir: Path):
    meta = {"chain": chain}
    Xtr, Xva = X_tr.copy(), (X_va.copy() if X_va is not None else None)
    scalers = []
    for i, k in enumerate(chain):
        sc = make_scaler(k)
        Xtr = sc.fit_transform(Xtr)
        Xva = (sc.transform(Xva) if X_va is not None else None)
        payload = {"kind": k}
        if hasattr(sc, "mean_"): payload["mean"] = _to_jsonable(sc.mean_)
        if hasattr(sc, "scale_"): payload["scale"] = _to_jsonable(sc.scale_)
        if hasattr(sc, "center_"): payload["center"] = _to_jsonable(sc.center_)
        if hasattr(sc, "quantile_range"): payload["quantile_range"] = list(sc.quantile_range)
        with open(out_dir / f"scaler_{tag}_step{i + 1}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        scalers.append(payload)
    meta["steps"] = scalers
    return Xtr, Xva, meta


def fit_imputer_median(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med


def apply_imputer(X, med):
    X2 = X.copy()
    mask = ~np.isfinite(X2)
    if mask.any():
        X2[mask] = np.take(med, np.where(mask)[1])
    return X2


# -------------------------- torch models --------------------------

class LogisticHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return torch.sigmoid(x @ self.w + self.b)


class LinearHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x @ self.w + self.b


def to_tensor(x): return torch.tensor(x, dtype=torch.float32)


def train_logistic(model, X, y, lr=0.05, epochs=800, l2=1e-4, batch=128, clip=None, verbose=100, seed=1337):
    model.train()
    rng = np.random.RandomState(seed)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    bce = nn.BCELoss()
    N = X.shape[0]
    for ep in range(1, epochs + 1):
        idx = np.arange(N);
        rng.shuffle(idx)
        ep_loss = 0.0;
        steps = 0
        for i in range(0, N, batch):
            sel = idx[i:i + batch]
            xb, yb = to_tensor(X[sel]), to_tensor(y[sel])
            opt.zero_grad()
            p = model(xb)
            loss = bce(p, yb)
            loss.backward()
            if clip and clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += loss.item();
            steps += 1
        if verbose and ep % verbose == 0:
            print(f"[logreg] ep={ep:04d} loss={ep_loss / max(1, steps):.6f}")
    model.eval()
    with torch.no_grad():
        return model(to_tensor(X)).cpu().numpy()


def train_linear(model, X, y, lr=0.03, epochs=800, l2=1e-3, batch=128, clip=None, verbose=100, seed=1337):
    model.train()
    rng = np.random.RandomState(seed)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    mse = nn.MSELoss()
    N = X.shape[0]
    for ep in range(1, epochs + 1):
        idx = np.arange(N);
        rng.shuffle(idx)
        ep_loss = 0.0;
        steps = 0
        for i in range(0, N, batch):
            sel = idx[i:i + batch]
            xb, yb = to_tensor(X[sel]), to_tensor(y[sel])
            opt.zero_grad()
            pred = model(xb)
            loss = mse(pred, yb)
            loss.backward()
            if clip and clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += loss.item();
            steps += 1
        if verbose and ep % verbose == 0:
            print(f"[linreg] ep={ep:04d} loss={ep_loss / max(1, steps):.6f}")
    model.eval()
    with torch.no_grad():
        return model(to_tensor(X)).cpu().numpy()


# -------------------------- metrics --------------------------

def eval_binary(y_true, scores):
    y_true = np.asarray(y_true, dtype=float)
    scores = np.asarray(scores, dtype=float)
    out = {}
    try:
        out["auc"] = float(roc_auc_score(y_true, scores))
    except Exception:
        out["auc"] = float("nan")
    try:
        out["ap"] = float(average_precision_score(y_true, scores))
    except Exception:
        out["ap"] = float("nan")
    out["acc@0.5"] = float(((scores >= 0.5).astype(float) == y_true).mean())
    return out


def pearson_corr(a, b):
    a = np.asarray(a, dtype=float);
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2: return float("nan")
    aa = (a[m] - a[m].mean()) / (a[m].std() + 1e-12)
    bb = (b[m] - b[m].mean()) / (b[m].std() + 1e-12)
    return float((aa * bb).mean())


def spearman_corr(a, b):
    from scipy.stats import spearmanr
    a = np.asarray(a, dtype=float);
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2: return float("nan")
    return float(spearmanr(a[m], b[m]).correlation)


# -------------------------- main --------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=1337)

    # scaling pipeline
    ap.add_argument("--scale", choices=["none", "standard", "robust", "minmax", "robust+standard"], default="standard")

    # training hparams
    ap.add_argument("--log-lr", type=float, default=0.05)
    ap.add_argument("--log-epochs", type=int, default=800)
    ap.add_argument("--log-l2", type=float, default=1e-4)

    ap.add_argument("--lin-lr", type=float, default=0.03)
    ap.add_argument("--lin-epochs", type=int, default=800)
    ap.add_argument("--lin-l2", type=float, default=1e-3)

    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--clip-grad", type=float, default=0.0)
    ap.add_argument("--verbose-every", type=int, default=100)

    args = ap.parse_args()
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- load & early pool ----------------
    rows_tr = load_rows_earlypool(args.train_jsonl)
    rows_va = load_rows_earlypool(args.val_jsonl) if args.val_jsonl else None
    if not rows_tr:
        print("[err] no usable train rows")
        return

    # unify feature space across train+val
    feat_union = []
    seen = set()
    for ex in (rows_tr + (rows_va or [])):
        for n in ex["feat_names"]:
            if n not in seen:
                seen.add(n)
                feat_union.append(n)

    Xm_tr, Xt10_tr, Xt25_tr, Xh_tr, yb_tr, yc_tr = assemble_matrix(rows_tr, feat_union)
    if rows_va:
        Xm_va, Xt10_va, Xt25_va, Xh_va, yb_va, yc_va = assemble_matrix(rows_va, feat_union)
    else:
        Xm_va = Xt10_va = Xt25_va = Xh_va = yb_va = yc_va = None

    # Pull confidence pools from the separately stored _conf_pools
    def pull_conf(rows):
        return {
            pool: np.array(
                [float(ex.get("_conf_pools", {}).get(pool, np.nan)) for ex in rows],
                dtype=float
            )
            for pool in ["mean", "tail10", "tail25"]
        }

    CONF_TR = pull_conf(rows_tr)
    CONF_VA = pull_conf(rows_va) if rows_va else None

    # Also pull token-entropy & self-perplexity baseline pools (mean/tail10/tail25)
    def pull_baseline(rows, key):
        return {
            "mean": extract_baseline_vector(rows, key, "mean"),
            "tail10": extract_baseline_vector(rows, key, "tail10"),
            "tail25": extract_baseline_vector(rows, key, "tail25"),
        }

    ENT_TR = pull_baseline(rows_tr, "entropy")
    PPL_TR = pull_baseline(rows_tr, "perplexity")
    ENT_VA = pull_baseline(rows_va, "entropy") if rows_va else None
    PPL_VA = pull_baseline(rows_va, "perplexity") if rows_va else None

    # Concatenate pools (we primarily use MEAN and TAIL10 slices)
    XMEAN_TR = Xm_tr
    XTAIL_TR = Xt10_tr
    XALL_TR = np.concatenate([Xm_tr, Xt10_tr, Xt25_tr, Xh_tr], axis=1)

    if rows_va:
        XMEAN_VA = Xm_va
        XTAIL_VA = Xt10_va
        XALL_VA = np.concatenate([Xm_va, Xt10_va, Xt25_va, Xh_va], axis=1)
    else:
        XMEAN_VA = XTAIL_VA = XALL_VA = None

    # ---------------- scale ----------------
    scale_chain = []
    if args.scale == "robust+standard":
        scale_chain = ["robust", "standard"]
    elif args.scale != "none":
        scale_chain = [args.scale]

    Xm_tr, Xm_va, sc_mean_meta = apply_chain_scaler(XMEAN_TR, XMEAN_VA, scale_chain, "mean", out_dir)
    Xt10_tr, Xt10_va, sc_tail_meta = apply_chain_scaler(XTAIL_TR, XTAIL_VA, scale_chain, "tail10", out_dir)
    Xall_tr, Xall_va, sc_all_meta = apply_chain_scaler(XALL_TR, XALL_VA, scale_chain, "concat", out_dir)

    # ---------------- impute NaNs ----------------
    imputer = {
        "mean": fit_imputer_median(Xm_tr),
        "tail": fit_imputer_median(Xt10_tr),
        "all": fit_imputer_median(Xall_tr),
    }
    with open(out_dir / "imputer.json", "w", encoding="utf-8") as f:
        json.dump({k: v.astype(float).tolist() for k, v in imputer.items()}, f, indent=2)

    Xm_tr = apply_imputer(Xm_tr, imputer["mean"])
    Xt10_tr = apply_imputer(Xt10_tr, imputer["tail"])
    Xall_tr = apply_imputer(Xall_tr, imputer["all"])
    if rows_va:
        Xm_va = apply_imputer(Xm_va, imputer["mean"])
        Xt10_va = apply_imputer(Xt10_va, imputer["tail"])
        Xall_va = apply_imputer(Xall_va, imputer["all"])

    # ---------------- M1/M2 logistic (1 - yb) ----------------
    y_nonhall_tr = 1.0 - yb_tr
    M1 = LogisticHead(dim=Xm_tr.shape[1])
    R1_tr = train_logistic(M1, Xm_tr, y_nonhall_tr,
                           lr=args.log_lr, epochs=args.log_epochs, l2=args.log_l2,
                           batch=args.batch_size, clip=args.clip_grad, verbose=args.verbose_every, seed=args.seed)
    M2 = LogisticHead(dim=Xt10_tr.shape[1])
    R2_tr = train_logistic(M2, Xt10_tr, y_nonhall_tr,
                           lr=args.log_lr, epochs=args.log_epochs, l2=args.log_l2,
                           batch=args.batch_size, clip=args.clip_grad, verbose=args.verbose_every, seed=args.seed)

    # ---------------- M3/M4 linear (reliability ≈ 1 - CHAIR) ----------------
    mask_tr = np.isfinite(yc_tr)
    y_rel_tr = 1.0 - yc_tr[mask_tr]

    M3 = LinearHead(dim=Xm_tr.shape[1])
    R3_tr = np.full_like(yc_tr, np.nan)
    if mask_tr.any():
        R3_tr[mask_tr] = train_linear(M3, Xm_tr[mask_tr], y_rel_tr,
                                      lr=args.lin_lr, epochs=args.lin_epochs, l2=args.lin_l2,
                                      batch=args.batch_size, clip=args.clip_grad, verbose=args.verbose_every,
                                      seed=args.seed)

    M4 = LinearHead(dim=Xt10_tr.shape[1])
    R4_tr = np.full_like(yc_tr, np.nan)
    if mask_tr.any():
        R4_tr[mask_tr] = train_linear(M4, Xt10_tr[mask_tr], y_rel_tr,
                                      lr=args.lin_lr, epochs=args.lin_epochs, l2=args.lin_l2,
                                      batch=args.batch_size, clip=args.clip_grad, verbose=args.verbose_every,
                                      seed=args.seed)

    # ---------------- Save token-fusion weights ----------------
    def save_head(tag, module, pool_tag, D_names):
        w = module.w.detach().cpu().numpy().astype(float).tolist()
        b = float(module.b.detach().cpu().item())
        payload = {
            "w": w, "b": b,
            "meta": {
                "time": now_iso(),
                "pool": pool_tag,
                "scale": args.scale,
                "feature_names": D_names,
                "train_jsonl": str(Path(args.train_jsonl).resolve()),
                "val_jsonl": str(Path(args.val_jsonl).resolve()) if args.val_jsonl else None,
                "seed": args.seed,
                "log_params": {"lr": args.log_lr, "epochs": args.log_epochs, "l2": args.log_l2},
                "lin_params": {"lr": args.lin_lr, "epochs": args.lin_epochs, "l2": args.lin_l2},
                "batch_size": args.batch_size, "clip_grad": args.clip_grad
            }
        }
        with open(out_dir / f"weights_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    save_head("M1_mean_logistic", M1, "mean", feat_union)
    save_head("M2_tail10_logistic", M2, "tail10", feat_union)
    save_head("M3_mean_linear", M3, "mean", feat_union)
    save_head("M4_tail10_linear", M4, "tail10", feat_union)

    # -------------- Choose calibration split (VAL if provided) --------------
    if rows_va:
        with torch.no_grad():
            R1_cal = M1(to_tensor(Xm_va)).numpy()
            R2_cal = M2(to_tensor(Xt10_va)).numpy()
            # Raw linear outputs (unbounded) and sigmoids for comparability
            R3_cal_raw = M3(to_tensor(Xm_va)).numpy()
            R3_cal = 1.0 / (1.0 + np.exp(-R3_cal_raw))
            R4_cal_raw = M4(to_tensor(Xt10_va)).numpy()
            R4_cal = 1.0 / (1.0 + np.exp(-R4_cal_raw))
        yb_cal, yc_cal = yb_va, yc_va
        CONF_CAL = CONF_VA
        split_tag = "(VAL)"
    else:
        R1_cal, R2_cal = R1_tr, R2_tr
        R3_cal = 1.0 / (1.0 + np.exp(-(np.where(np.isfinite(R3_tr), R3_tr, np.nan))))
        R4_cal = 1.0 / (1.0 + np.exp(-(np.where(np.isfinite(R4_tr), R4_tr, np.nan))))
        yb_cal, yc_cal = yb_tr, yc_tr
        CONF_CAL = CONF_TR
        split_tag = "(TRAIN)"

    # Ensure meta-lite output is always defined (prevents NameError)
    R8 = None

    # -------------- Linear calibration (CHAIR ≈ α*(1-R)+β) --------------
    def linear_calib(R, chair):
        R = np.asarray(R, dtype=float);
        chair = np.asarray(chair, dtype=float)
        m = np.isfinite(R) & np.isfinite(chair)
        if m.sum() == 0: return {"alpha": 1.0, "beta": 0.0, "n": 0, "r2": float("nan")}
        X = np.stack([1.0 - R[m], np.ones(m.sum())], axis=1)
        theta, *_ = np.linalg.lstsq(X, chair[m], rcond=None)
        pred = X @ theta
        r2 = float(r2_score(chair[m], pred))
        return {"alpha": float(theta[0]), "beta": float(theta[1]), "n": int(m.sum()), "r2": r2}

    C1 = linear_calib(R1_cal, yc_cal)
    C2 = linear_calib(R2_cal, yc_cal)
    C3 = linear_calib(R3_cal, yc_cal)
    C4 = linear_calib(R4_cal, yc_cal)

    for tag, C in [("M1_mean_logistic", C1), ("M2_tail10_logistic", C2),
                   ("M3_mean_linear", C3), ("M4_tail10_linear", C4)]:
        with open(out_dir / f"calib_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(C, f, indent=2)

    # -------------- Isotonic calibration (reporting only) --------------
    def iso_corr(R, chair):
        R = np.asarray(R, dtype=float);
        chair = np.asarray(chair, dtype=float)
        m = np.isfinite(R) & np.isfinite(chair)
        if m.sum() < 3: return {"corr": float("nan")}
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        # fit on (1 - R) to map reliability deficit → CHAIR
        iso.fit(1.0 - R[m], chair[m])
        yhat = iso.predict(1.0 - R[m])
        return {"corr": pearson_corr(yhat, chair[m])}

    I1 = iso_corr(R1_cal, yc_cal)
    I2 = iso_corr(R2_cal, yc_cal)
    I3 = iso_corr(R3_cal, yc_cal)
    I4 = iso_corr(R4_cal, yc_cal)

    # -------------- Confidence baselines (from pooled pvid_y) --------------
    chair_vec = np.asarray(yc_cal, dtype=float)
    hallu_labels = np.asarray(yb_cal, dtype=float)  # 1 if hallucinated

    def eval_conf(tag, conf):
        m = np.isfinite(conf) & np.isfinite(chair_vec)
        if m.sum() < 3:
            print(f"[B-{tag}] insufficient data")
            return
        try:
            auc = roc_auc_score(hallu_labels[m], conf[m]) if len(np.unique(hallu_labels[m])) > 1 else float("nan")
            ap = average_precision_score(hallu_labels[m], conf[m]) if len(np.unique(hallu_labels[m])) > 1 else float("nan")
        except Exception:
            auc = ap = float("nan")
        pear = pearson_corr(conf[m], chair_vec[m])
        spear = spearman_corr(conf[m], chair_vec[m])
        r2 = r2_score(1.0 - chair_vec[m], conf[m])
        print(f"[B-{tag}] AUC={auc:.4f} AP={ap:.4f}  Pearson={pear:.4f} Spearman={spear:.4f}  linR2={r2:.4f}")
        return tag, auc, ap, pear, spear

    # Run all evaluations
    results = []
    results.append(eval_conf("conf-mean", CONF_CAL["mean"]))
    results.append(eval_conf("conf-tail10", CONF_CAL["tail10"]))
    results.append(eval_conf("conf-tail25", CONF_CAL["tail25"]))

    # Filter out None rows
    results = [r for r in results if r is not None]

    # Save to CSV
    out_csv = out_dir / "b_conf_eval_results.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Variant", "AUC", "AP", "Pearson", "Spearman"])
        writer.writerows(results)

    print(f"Saved results to {out_csv}")


    # ----- Baseline-only: token entropy & self-perplexity -----
    def eval_base(tag, vec):
        m = np.isfinite(vec) & np.isfinite(chair_vec)
        if m.sum() < 3:
            print(f"[B-{tag}] insufficient data"); return
        try:
            auc = roc_auc_score(hallu_labels[m], vec[m]) if len(np.unique(hallu_labels[m])) > 1 else float("nan")
            ap = average_precision_score(hallu_labels[m], vec[m]) if len(np.unique(hallu_labels[m])) > 1 else float("nan")
        except Exception:
            auc = ap = float("nan")
        pear = pearson_corr(vec[m], chair_vec[m])
        spear = spearman_corr(vec[m], chair_vec[m])
        r2 = r2_score(1.0 - chair_vec[m], vec[m])
        print(f"[B-{tag}] AUC={auc:.4f} AP={ap:.4f}  Pearson={pear:.4f} Spearman={spear:.4f}  linR2={r2:.4f}")
        return tag, auc, ap, pear, spear

    ENT_CAL = ENT_VA if rows_va else ENT_TR
    PPL_CAL = PPL_VA if rows_va else PPL_TR
    results_entropy = []
    results_entropy.append(eval_base("entropy-mean", ENT_CAL["mean"]))
    results_entropy.append(eval_base("entropy-tail10", ENT_CAL["tail10"]))
    results_entropy.append(eval_base("entropy-tail25", ENT_CAL["tail25"]))

    # Filter out None rows
    results_entropys = [r for r in results_entropy if r is not None]

    # Save to CSV
    out_csv = out_dir / "b_entropy_eval_results.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Variant", "AUC", "AP", "Pearson", "Spearman"])
        writer.writerows(results_entropys)

    print(f"Saved results to {out_csv}")
    results_ppl =  []
    results_ppl.append(eval_base("perplexity-mean", PPL_CAL["mean"]))
    results_ppl.append(eval_base("perplexity-tail10", PPL_CAL["tail10"]))
    results_ppl.append(eval_base("perplexity-tail25", PPL_CAL["tail25"]))

    # Filter out None rows
    results_ppls = [r for r in results_ppl if r is not None]

    # Save to CSV
    out_csv = out_dir / "b_ppl_eval_results.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Variant", "AUC", "AP", "Pearson", "Spearman"])
        writer.writerows(results_ppls)

    print(f"Saved results to {out_csv}")

    # -------------- Sentence-level baselines on mean-pooled (M5..M7) --------------
    mask_tr_chair = np.isfinite(yc_tr)
    Xm_tr_for_sk = Xm_tr
    m5 = Ridge(alpha=1e-2, max_iter=700).fit(Xm_tr_for_sk[mask_tr_chair], yc_tr[mask_tr_chair])  # → CHAIR
    m6 = LogisticRegression(max_iter=700, solver="lbfgs").fit(Xm_tr_for_sk, yb_tr)  # → has_hallu
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    Xm_poly = poly.fit_transform(Xm_tr_for_sk[mask_tr_chair])
    m7 = Ridge(alpha=1e-1).fit(Xm_poly, yc_tr[mask_tr_chair])

    def dump_sklearn(tag, model, meta_extra=None):
        payload = {"meta": {"type": tag, "features": feat_union, "scale": args.scale}}
        if meta_extra: payload["meta"].update(meta_extra)
        if hasattr(model, "coef_"):
            payload["coef"] = np.asarray(model.coef_).reshape(-1).astype(float).tolist()
        if hasattr(model, "intercept_"):
            payload["bias"] = float(np.asarray(model.intercept_).reshape(()))
        with open(out_dir / f"weights_{tag}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    dump_sklearn("M5_ridge", m5)
    dump_sklearn("M6_logreg", m6)
    dump_sklearn("M7_ridge_interact", m7, meta_extra={"poly_features": int(Xm_poly.shape[1])})

    # -------------- Metrics summary for M1..M4 --------------
    def safe_eval_binary(R):
        return eval_binary(yb_cal, 1.0 - np.asarray(R, float))

    bin_M1 = safe_eval_binary(R1_cal)
    bin_M2 = safe_eval_binary(R2_cal)

    # -------------- Meta-lite (M8): stack the bases + confidence pools --------------
    bases = {
        "M1_mean": np.asarray(R1_cal, float),
        "M2_tail10": np.asarray(R2_cal, float),
        "M3_mean_sig": np.asarray(R3_cal, float),
        "M4_tail10_sig": np.asarray(R4_cal, float),
        "CONF_mean": np.asarray(CONF_CAL["mean"], float),
        "CONF_tail10": np.asarray(CONF_CAL["tail10"], float),
        "CONF_tail25": np.asarray(CONF_CAL["tail25"], float),
        "ENT_mean": np.asarray(ENT_CAL["mean"], float),
        "ENT_tail10": np.asarray(ENT_CAL["tail10"], float),
        "ENT_tail25": np.asarray(ENT_CAL["tail25"], float),
        "PPL_mean": np.asarray(PPL_CAL["mean"], float),
        "PPL_tail10": np.asarray(PPL_CAL["tail10"], float),
        "PPL_tail25": np.asarray(PPL_CAL["tail25"], float),
    }
    results_metas = []
    # Train meta-lite
    Bmat = np.column_stack([bases[k] for k in bases.keys()])
    target = 1.0 - np.asarray(yc_cal, float)
    m_meta = np.isfinite(target) & np.all(np.isfinite(Bmat), axis=1)
    m8_res = []
    if m_meta.sum() >= 5:
        meta = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 3, 20)))
        meta.fit(Bmat[m_meta], target[m_meta])
        R8 = meta.predict(Bmat)
        pear8 = pearson_corr(R8, yc_cal)
        spear8 = spearman_corr(R8, yc_cal)
        iso8  = iso_corr(R8, yc_cal)["corr"]
        lin8  = linear_calib(R8, yc_cal)["r2"]
        print(f"[M8 meta-lite] bases={list(bases.keys())}  Pearson(R,CHAIR)={pear8:.4f} Spearman(R,CHAIR)={spear8:.4f}  iso_corr={iso8:.4f}  linR2={lin8:.4f}")
        m8_res.append("M8")
        m8_res.append(pear8)
        m8_res.append(spear8)
        m8_res.append(iso8)
        meta_out = out_dir / "weights_M8_meta_lite.json"
        w = getattr(meta.named_steps["ridgecv"], "coef_", None)
        b = getattr(meta.named_steps["ridgecv"], "intercept_", None)
        meta_payload = {
            "bases": list(bases.keys()),
            "coef": (w.astype(float).tolist() if w is not None else None),
            "bias": (float(b) if b is not None else 0.0),
            "scale": args.scale,
            "time": now_iso(),
        }
        with open(meta_out, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)
    else:
        print("[M8 meta-lite] skipped (insufficient data).")

    X_det = np.column_stack([bases[k] for k in bases.keys()])
    y_det = np.asarray(yb_cal, dtype=int)  # 1 if hallucinated
    m_det = np.isfinite(y_det) & np.all(np.isfinite(X_det), axis=1)
    if m_det.sum() >= 10 and len(np.unique(y_det[m_det])) > 1:
        det = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"))
        det.fit(X_det[m_det], y_det[m_det])
        prob_det = det.predict_proba(X_det)[:, 1]

        auc_det = roc_auc_score(y_det[m_det], prob_det[m_det])
        ap_det = average_precision_score(y_det[m_det], prob_det[m_det])
        acc05_det = accuracy_score(y_det[m_det], (prob_det[m_det] >= 0.5).astype(int))

        print(
            f"[M8-det logres] bases={list(bases.keys())}  AUC={auc_det:.4f}  AP={ap_det:.4f}  ACC@0.5={acc05_det:.4f}")
        # For detection we store (tag, AUC, AP, ACC@0.5):
        #results_metas.append(("M8", auc_det, ap_det, acc05_det, ))
        m8_res.append(auc_det)
        m8_res.append(ap_det)
        m8_res.append(acc05_det)

        # Save payload (coef/intercept of the logistic stage)
        lr = det.named_steps["logisticregression"]
        w = getattr(lr, "coef_", None)
        b = getattr(lr, "intercept_", None)
        meta_out_det = out_dir / "weights_det_M8_meta_lite.json"
        meta_payload_det = {
            "bases": list(bases.keys()),
            "coef": (w.reshape(-1).astype(float).tolist() if w is not None else None),
            "bias": (float(b.reshape(-1)[0]) if b is not None else 0.0),
            "scale": args.scale,
            "time": now_iso(),
            "task": "detection",
            "model": "LogReg"
        }
        with open(meta_out_det, "w", encoding="utf-8") as f:
            json.dump(meta_payload_det, f, indent=2)
    else:
        print("[M8-det logres] skipped (insufficient data).")
    results_metas.append(m8_res)



    # ----- Additional meta variants with baselines -----
    def train_meta_variant(var_name, base_keys_order, bases_pool):
        Bmat = np.column_stack([bases_pool[k] for k in base_keys_order])
        target = 1.0 - np.asarray(yc_cal, float)
        m_meta = np.isfinite(target) & np.all(np.isfinite(Bmat), axis=1)
        if m_meta.sum() < 5:
            print(f"[{var_name}] skipped (insufficient data)."); return None, None
        meta = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-4, 3, 20)))
        meta.fit(Bmat[m_meta], target[m_meta])
        pred = meta.predict(Bmat)
        pear = pearson_corr(pred, yc_cal)
        spear = spearman_corr(pred, yc_cal)
        iso_c = iso_corr(pred, yc_cal)["corr"]
        lin = linear_calib(pred, yc_cal)["r2"]
        print(f"[{var_name}] bases={base_keys_order}  Pearson(R,CHAIR)={pear:.4f} Spearman(R,CHAIR)={spear:.4f} iso_corr={iso_c:.4f} linR2={lin:.4f}")
        w = getattr(meta.named_steps["ridgecv"], "coef_", None)
        b = getattr(meta.named_steps["ridgecv"], "intercept_", None)
        meta_payload = {"bases": base_keys_order, "coef": (w.astype(float).tolist() if w is not None else None),
                        "bias": (float(b) if b is not None else 0.0), "scale": args.scale, "time": now_iso()}
        with open(out_dir / f"weights_{var_name}.json", "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)
        res = [var_name]
        res.append(pear)
        res.append(spear)
        res.append(iso_c)
        return pred, meta_payload, res

    def train_det_variant(var_name, base_keys_order, bases_pool):
        X = np.column_stack([bases_pool[k] for k in base_keys_order])
        y = np.asarray(yb_cal, dtype=int)  # hallucination labels (1 if hallucinated)
        m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        if m.sum() < 10 or len(np.unique(y[m])) < 2:
            print(f"[DET-{var_name}] skipped (insufficient data).")
            return None, None, None

        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"))
        clf.fit(X[m], y[m])
        prob = clf.predict_proba(X)[:, 1]

        auc = roc_auc_score(y[m], prob[m]) if len(np.unique(y[m])) > 1 else float("nan")
        ap = average_precision_score(y[m], prob[m]) if len(np.unique(y[m])) > 1 else float("nan")
        acc05 = accuracy_score(y[m], (prob[m] >= 0.5).astype(int))

        print(f"[DET-{var_name}] bases={base_keys_order}  AUC={auc:.4f}  AP={ap:.4f}  ACC@0.5={acc05:.4f}")

        # Save weights
        lr = clf.named_steps['logisticregression']
        w = getattr(lr, "coef_", None)
        b = getattr(lr, "intercept_", None)
        payload = {
            "bases": base_keys_order,
            "coef": (w.reshape(-1).astype(float).tolist() if w is not None else None),
            "bias": (float(b.reshape(-1)[0]) if b is not None else 0.0),
            "scale": args.scale,
            "time": now_iso(),
            "task": "detection",
            "model": "LogReg"
        }
        with open(out_dir / f"weights_det_{var_name}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        res = []
        #res.append(var_name)
        res.append(auc)
        res.append(ap)
        res.append(acc05)
        return prob, payload, res

    BASES_CORE = {
        "M1_mean": np.asarray(R1_cal, float),
        "M2_tail10": np.asarray(R2_cal, float),
        "M3_mean_sig": np.asarray(R3_cal, float),
        "M4_tail10_sig": np.asarray(R4_cal, float),
    }
    BASES_CONF = {
        "CONF_mean": np.asarray(CONF_CAL["mean"], float),
        "CONF_tail10": np.asarray(CONF_CAL["tail10"], float),
        "CONF_tail25": np.asarray(CONF_CAL["tail25"], float),
    }
    BASES_ENT = {
        "ENT_mean": np.asarray(ENT_CAL["mean"], float),
        "ENT_tail10": np.asarray(ENT_CAL['tail10'], float),
        "ENT_tail25": np.asarray(ENT_CAL['tail25'], float),
    }
    BASES_PPL = {
        "PPL_mean": np.asarray(PPL_CAL["mean"], float),
        "PPL_tail10": np.asarray(PPL_CAL['tail10'], float),
        "PPL_tail25": np.asarray(PPL_CAL['tail25'], float),
    }

    variants = [
        ("M9_meta_models_plus_entropy", list(BASES_CORE.keys()) + list(BASES_ENT.keys())),
        ("M10_meta_models_plus_perplexity", list(BASES_CORE.keys()) + list(BASES_PPL.keys())),
        ("M11_meta_models_plus_conf_entropy", list(BASES_CORE.keys()) + list(BASES_CONF.keys()) + list(BASES_ENT.keys())),
        ("M12_meta_models_plus_conf_perplexity", list(BASES_CORE.keys()) + list(BASES_CONF.keys()) + list(BASES_PPL.keys())),
        ("M13_meta_models_plus_entropy_perplexity", list(BASES_CORE.keys()) + list(BASES_ENT.keys()) + list(BASES_PPL.keys())),
        ("M14_meta_models_plus_conf_entropy_perplexity", list(BASES_CORE.keys()) + list(BASES_CONF.keys()) + list(BASES_ENT.keys()) + list(BASES_PPL.keys())),
        ("B0_meta_conf_only", list(BASES_CONF.keys())),
        ("B1_meta_entropy_only", list(BASES_ENT.keys())),
        ("B2_meta_perplexity_only", list(BASES_PPL.keys())),
    ]

    VAR_PRED = {}
    """for name, keys in variants:
        pool = {}
        for k in keys:
            if k in BASES_CORE: pool[k] = BASES_CORE[k]
            elif k in BASES_CONF: pool[k] = BASES_CONF[k]
            elif k in BASES_ENT: pool[k] = BASES_ENT[k]
            elif k in BASES_PPL: pool[k] = BASES_PPL[k]
        pred, payload, res1 = train_meta_variant(name, list(pool.keys()), pool)

        if pred is not None:
            VAR_PRED[name] = pred
            sids_cal = [ex["sid"] for ex in (rows_va if rows_va else rows_tr)]
            chair_cal = np.asarray(yc_cal, float)
            hallu_cal = np.asarray(yb_cal, float)
            dump_meta_inputs_csv_named(out_dir / f"meta_inputs_cal_reg_{name}.csv", sids_cal, chair_cal, hallu_cal, pool,
                                       meta_pred=pred, meta_name=name)
        pred, payload, res = train_det_variant(name, list(pool.keys()), pool)
        comb = [i for i in res1+res]
        results_metas.append(comb)
        if pred is not None:
            VAR_PRED[name] = pred
            sids_cal = [ex["sid"] for ex in (rows_va if rows_va else rows_tr)]
            chair_cal = np.asarray(yc_cal, float)
            hallu_cal = np.asarray(yb_cal, float)
            dump_meta_inputs_csv_named(out_dir / f"meta_inputs_cal_logreg{name}.csv", sids_cal, chair_cal, hallu_cal, pool,
                                       meta_pred=pred, meta_name=name)

    # Save to CSV
    out_csv = out_dir / f"meta_eval_results.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Variant","Pearson", "Spearman", "ISO", "AUC", "AP", "ACC@0.5"])
        writer.writerows(results_metas)
"""    #######
    # ---------------- CSV dumps of per-sentence bases ----------------
    # Build SID arrays for each split
    sids_tr = [ex["sid"] for ex in rows_tr]
    chair_tr = np.asarray(yc_tr, float)
    hallu_tr = np.asarray(yb_tr, float)

    # For TRAIN split: recompute bases on train side
    bases_tr = {
        "M1_mean": np.asarray(R1_tr, float),
        "M2_tail10": np.asarray(R2_tr, float),
        "M3_mean_sig":  1.0 / (1.0 + np.exp(-np.asarray(R3_tr, float))) if np.any(np.isfinite(R3_tr)) else np.full_like(chair_tr, np.nan),
        "M4_tail10_sig": 1.0 / (1.0 + np.exp(-np.asarray(R4_tr, float))) if np.any(np.isfinite(R4_tr)) else np.full_like(chair_tr, np.nan),
        "CONF_mean": np.asarray(CONF_TR["mean"], float),
        "CONF_tail10": np.asarray(CONF_TR["tail10"], float),
        "CONF_tail25": np.asarray(CONF_TR["tail25"], float),
    }
    M8_tr = None  # we trained meta on CAL split; leave train M8 blank to avoid leakage
    dump_meta_inputs_csv(out_dir / "meta_inputs_train.csv", sids_tr, chair_tr, hallu_tr, bases_tr, meta_pred=M8_tr)

    if rows_va:
        sids_va = [ex["sid"] for ex in rows_va]
        chair_va = np.asarray(yc_va, float)
        hallu_va = np.asarray(yb_va, float)
        M8_va = R8
        dump_meta_inputs_csv(out_dir / "meta_inputs_val.csv", sids_va, chair_va, hallu_va, bases, meta_pred=M8_va)
        BASES_ALL = {}
        BASES_ALL.update(BASES_CORE)
        BASES_ALL.update(BASES_CONF)
        BASES_ALL.update(BASES_ENT)
        BASES_ALL.update(BASES_PPL)
        dump_meta_inputs_csv_named(out_dir / "meta_bases_cal_full.csv", sids_va, chair_va, hallu_va, BASES_ALL,
                                   meta_pred=None, meta_name="NA")

    if not rows_va:
        sids_tr = [ex["sid"] for ex in rows_tr]
        chair_tr = np.asarray(yc_tr, float)
        hallu_tr = np.asarray(yb_tr, float)
        BASES_CORE = {
            "M1_mean": np.asarray(R1_tr, float),
            "M2_tail10": np.asarray(R2_tr, float),
            "M3_mean_sig": np.clip(np.asarray(R3_tr, float), 0.0, 1.0) if np.any(np.isfinite(R3_tr)) else np.full_like(chair_tr, np.nan),
            "M4_tail10_sig": np.clip(np.asarray(R4_tr, float), 0.0, 1.0) if np.any(np.isfinite(R4_tr)) else np.full_like(chair_tr, np.nan),
        }
        BASES_CONF = {
            "CONF_mean": np.asarray(CONF_TR["mean"], float),
            "CONF_tail10": np.asarray(CONF_TR["tail10"], float),
            "CONF_tail25": np.asarray(CONF_TR["tail25"], float),
        }
        BASES_ENT = {
            "ENT_mean": np.asarray(ENT_TR["mean"], float),
            "ENT_tail10": np.asarray(ENT_TR['tail10'], float),
            "ENT_tail25": np.asarray(ENT_TR['tail25'], float),
        }
        BASES_PPL = {
            "PPL_mean": np.asarray(PPL_TR["mean"], float),
            "PPL_tail10": np.asarray(PPL_TR['tail10'], float),
            "PPL_tail25": np.asarray(PPL_TR['tail25'], float),
        }
        BASES_ALL = {}
        BASES_ALL.update(BASES_CORE)
        BASES_ALL.update(BASES_CONF)
        BASES_ALL.update(BASES_ENT)
        BASES_ALL.update(BASES_PPL)
        dump_meta_inputs_csv_named(out_dir / "meta_bases_train_full.csv", sids_tr, chair_tr, hallu_tr, BASES_ALL,
                                   meta_pred=None, meta_name="NA")

    ####
    # -------------- Write schema + summary --------------
    summary = {
        "time": now_iso(),
        "n_train": len(rows_tr),
        "n_val": len(rows_va) if rows_va else 0,
        "scale": args.scale,
        "scalers": {"mean": sc_mean_meta, "tail10": sc_tail_meta, "concat": sc_all_meta},
        "imputer": "median-per-column (train)",
        "feature_names": feat_union,
        "pools": ["mean", "tail10", "tail25", "harm"],
        "token_models": {
            "M1_mean_logistic": {
                "binary": bin_M1,
                "corr_R_vs_CHAIR": pearson_corr(R1_cal, yc_cal),
                "scorr_R_vs_CHAIR": spearman_corr(R1_cal, yc_cal),
                "linear_calib": C1,
                "isotonic_corr": I1
            },
            "M2_tail10_logistic": {
                "binary": bin_M2,
                "corr_R_vs_CHAIR": pearson_corr(R2_cal, yc_cal),
                "scorr_R_vs_CHAIR": spearman_corr(R2_cal, yc_cal),
                "linear_calib": C2,
                "isotonic_corr": I2
            },
            "M3_mean_linear": {
                "corr_R_vs_CHAIR": pearson_corr(R3_cal_raw, yc_cal),
                "scorr_R_vs_CHAIR": spearman_corr(R3_cal_raw, yc_cal),
                "linear_calib": C3,
                "isotonic_corr": I3
            },
            "M4_tail10_linear": {
                "corr_R_vs_CHAIR": pearson_corr(R4_cal_raw, yc_cal),
                "scorr_R_vs_CHAIR": spearman_corr(R4_cal_raw, yc_cal),
                "linear_calib": C4,
                "isotonic_corr": I4
            }
        },
        "train_params": {
            "seed": args.seed,
            "log": {"lr": args.log_lr, "epochs": args.log_epochs, "l2": args.log_l2},
            "lin": {"lr": args.lin_lr, "epochs": args.lin_epochs, "l2": args.lin_l2},
            "batch_size": args.batch_size, "clip_grad": args.clip_grad
        }
    }
    with open(out_dir / "pools_schema.json", "w", encoding="utf-8") as f:
        json.dump({"feature_names": feat_union, "pools": ["mean", "tail10", "tail25", "harm"], "scale": args.scale}, f,
                  indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -------------- Final prints --------------
    print(f"[M1] {split_tag} AUC={bin_M1['auc']:.4f} AP={bin_M1['ap']:.4f} ACC@0.5={bin_M1['acc@0.5']:.4f}  Pearson(R,CHAIR)={summary['token_models']['M1_mean_logistic']['corr_R_vs_CHAIR']:.4f} iso_corr={I1['corr']:.4f} linR2={C1['r2']:.4f}")
    print(f"[M2] {split_tag} AUC={bin_M2['auc']:.4f} AP={bin_M2['ap']:.4f} ACC@0.5={bin_M2['acc@0.5']:.4f}  Pearson(R,CHAIR)={summary['token_models']['M2_tail10_logistic']['corr_R_vs_CHAIR']:.4f} iso_corr={I2['corr']:.4f} linR2={C2['r2']:.4f}")
    print(f"[M3] {split_tag} Pearson(R,CHAIR)={summary['token_models']['M3_mean_linear']['corr_R_vs_CHAIR']:.4f} Spearman(R,CHAIR)={summary['token_models']['M3_mean_linear']['scorr_R_vs_CHAIR']:.4f}  iso_corr={I3['corr']:.4f}  linR2={C3['r2']:.4f}")
    print(f"[M4] {split_tag} Pearson(R,CHAIR)={summary['token_models']['M4_tail10_linear']['corr_R_vs_CHAIR']:.4f} Spearman(R,CHAIR)={summary['token_models']['M3_mean_linear']['scorr_R_vs_CHAIR']:.4f}  iso_corr={I4['corr']:.4f}  linR2={C4['r2']:.4f}")

    print("[done] wrote weights, calibration, scalers, imputer, schema, summary, and ECDF mappings to:", out_dir)


if __name__ == "__main__":
    main()
