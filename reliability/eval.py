#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation with isotonic-only calibration (no ECDF).
- Loads a trained run directory (weights_, scaler_, imputer_ files)
- Predicts on a jsonl (minimal components)
- Writes predictions CSV with columns for every model:
    raw, normalized_01 (min-max on the *eval split*), and iso_01 (if iso_*.json exists)
- Writes metrics.json (correlations/AP/AUC/etc) covering ALL models, baselines, and meta variants.

Usage:
  python utils/eval_27_iso.py \
    --train-out-dir out_runs/<tag> \
    --jsonl tmp_minjsonl/<dataset>/<model>/test.min.jsonl \
    --out-dir out_runs_eval/<tag>/on_<eval_tag>/test
"""

import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
from sklearn.isotonic import IsotonicRegression

# ---- shared helpers (minimal) ----

BASE_FEATURES=["hs_prob","attn_diff","log_margin","logit_margin","prob_margin","delta_clean","delta_mis"]
EXTRA_FEATURES=["pvid_y","p0_y"]

def _safe_arr(x):
    try:
        a=np.asarray(x,float); return a if a.ndim>=1 else np.zeros(0,float)
    except Exception: return np.zeros(0,float)

def quantile_scale_to_01(v, ql=0.10, qh=0.90):
    v=np.asarray(v,float)
    if v.size==0: return v
    lo,hi=np.quantile(v,ql),np.quantile(v,qh)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi<=lo+1e-12:
        return np.zeros_like(v)
    return np.clip((v-lo)/(hi-lo),0,1)

def entropy_from_probs(p, eps=1e-12):
    p=np.clip(p,eps,1.0); s=np.clip(p.sum(axis=1,keepdims=True),eps,None)
    P=p/s; return -np.sum(P*np.log(P),axis=1)

def kl_rows(p,q,eps=1e-12):
    p=np.clip(p,eps,1.0); q=np.clip(q,eps,1.0)
    p/=p.sum(axis=1,keepdims=True); q/=q.sum(axis=1,keepdims=True)
    return np.sum(p*np.log(p/q),axis=1)

def js_rows(p,q):
    m=0.5*(p+q); return 0.5*kl_rows(p,m)+0.5*kl_rows(q,m)

def top2_gap(z):
    if z.size==0: return np.zeros(0,float)
    top1=z.max(axis=1); second=np.partition(z,-2,axis=1)[:,-2]
    return top1-second

def pool_mean(v):
    v=np.asarray(v,float); return float(v.mean()) if v.size else np.nan
def pool_tail(v, frac=0.10):
    v=np.asarray(v,float)
    if v.size==0: return np.nan
    k=max(4,int(np.ceil(frac*v.size)))
    return float(np.sort(v)[:k].mean())
def pool_harm(v):
    v=np.asarray(v,float)
    if v.size==0: return np.nan
    return float(v.size/max(1e-8,(1.0/np.clip(v,1e-6,None)).sum()))

def extract_channels(row):
    rel=row.get("reliability",row)
    hs=rel.get("hidden_sensitivity",row.get("hidden_sensitivity",{}))
    if isinstance(hs,list): hs={"prob":hs}
    hs_prob=_safe_arr(hs.get("prob", hs.get("angle", [])))
    attn=rel.get("cross_attn_usage",row.get("cross_attn_usage",{}))
    if isinstance(attn,list): attn={"prob":attn}
    with_a=_safe_arr(attn.get("scaled_with") or attn.get("with") or [])
    wo_a  =_safe_arr(attn.get("scaled_without") or attn.get("without") or [])
    with_s=quantile_scale_to_01(with_a) if with_a.size else with_a
    wo_s  =quantile_scale_to_01(wo_a)  if wo_a.size  else wo_a
    attn_diff=(with_s-wo_s) if (with_s.size and wo_s.size) else np.zeros(0,float)
    r2=rel.get("r2_counterfactual",row.get("r2_counterfactual",{}))
    pvy=_safe_arr(r2.get("p_v_y",[])); p0y=_safe_arr(r2.get("p0_y",[])); pmy=_safe_arr(r2.get("pm_y",[]))
    logm=_safe_arr(r2.get("log_margin",[])); logit=_safe_arr(r2.get("logit_margin",[])); probm=_safe_arr(r2.get("prob",[]))
    T=min([x.size for x in [pvy,p0y,pmy,logm,logit,probm] if x.size>0], default=0)
    if T>0:
        pvy,p0y,pmy,logm,logit,probm = pvy[:T],p0y[:T],pmy[:T],logm[:T],logit[:T],probm[:T]
        delta_clean=(pvy-p0y); delta_mis=(pvy-pmy)
    else:
        delta_clean=np.zeros(0,float); delta_mis=np.zeros(0,float)
    out={"hs_prob":hs_prob,"attn_diff":attn_diff,
         "log_margin":logm,"logit_margin":logit,"prob_margin":probm,
         "delta_clean":delta_clean,"delta_mis":delta_mis,
         "pvid_y":pvy,"p0_y":p0y}
    # extras
    probs_vid=r2.get("probs_vid") or r2.get("p_vid_full")
    probs_cf=r2.get("probs_cf"); probs_0=r2.get("probs_0"); probs_mis=r2.get("probs_mis")
    z_vid=r2.get("logits_vid"); z_cf=r2.get("logits_cf"); z_0=r2.get("logits_0"); z_mis=r2.get("logits_mis")
    try:
        if probs_vid is not None and (probs_cf is not None or (probs_0 is not None and probs_mis is not None)):
            Pv=np.array(probs_vid,float)
            if probs_cf is not None: Pc=np.array(probs_cf,float)
            else:
                P0=np.array(probs_0,float); Pm=np.array(probs_mis,float); Pc=np.maximum(P0,Pm)
            T2=min(Pv.shape[0],Pc.shape[0]); Pv=Pv[:T2]; Pc=Pc[:T2]
            out["H_delta"]=entropy_from_probs(Pc)-entropy_from_probs(Pv)
            out["KL_v_cf"]=kl_rows(Pv,Pc); out["JS_v_cf"]=js_rows(Pv,Pc)
    except Exception: pass
    try:
        if z_vid is not None and (z_cf is not None or (z_0 is not None and z_mis is not None)):
            Zv=np.array(z_vid,float)
            if z_cf is not None: Zc=np.array(z_cf,float)
            else:
                Z0=np.array(z_0,float); Zm=np.array(z_mis,float)
                top0=Z0.max(axis=1); topm=Zm.max(axis=1)
                Zc=np.where((top0>=topm)[:,None],Z0,Zm)
            T3=min(Zv.shape[0],Zc.shape[0]); Zv=Zv[:T3]; Zc=Zc[:T3]
            out["gap_delta"]=top2_gap(Zv)-top2_gap(Zc)
    except Exception: pass
    return out

def load_rows_earlypool(jsonl_path):
    rows=[]
    with open(jsonl_path,"r",encoding="utf-8") as f:
        for i,ln in enumerate(f):
            ln=ln.strip()
            if not ln: continue
            try: row=json.loads(ln)
            except json.JSONDecodeError: continue
            chans=extract_channels(row)
            feat_names=[k for k in (BASE_FEATURES+EXTRA_FEATURES) if k in chans and chans[k].size>0]
            chair=row.get("chair_i_sent",None)
            y_bin=int(bool(row.get("has_hallu_sent",False)))
            blocks={
                "mean":np.array([pool_mean(chans.get(k,[])) for k in feat_names],float),
                "tail10":np.array([pool_tail(chans.get(k,[]),.10) for k in feat_names],float),
                "tail25":np.array([pool_tail(chans.get(k,[]),.25) for k in feat_names],float),
                "harm":np.array([pool_harm(chans.get(k,[])) for k in feat_names],float)
            }
            _bp_entropy={}; _bp_perplex={}
            try:
                baselines=row.get("baselines",{}) or {}
                te=baselines.get("token_entropy",{}) or {}
                tp=baselines.get("token_perplexity",{}) or {}
                te_p=te.get("pools",{}) or {}; tp_p=tp.get("pools_self",{}) or {}
                for k in ["mean","tail10","tail25","harm"]:
                    if k in te_p: _bp_entropy[k]=float(te_p[k])
                    if k in tp_p: _bp_perplex[k]=float(tp_p[k])
            except Exception: pass
            _conf_pools = {}
            if "pvid_y" in chans and chans["pvid_y"].size > 0:
                _conf_pools = {
                    "mean":   pool_mean(chans["pvid_y"]),
                    "tail10": pool_tail(chans["pvid_y"], .10),
                    "tail25": pool_tail(chans["pvid_y"], .25),
                }
            rows.append({
                "sid":row.get("sid",f"row#{i}"),
                "feat_names":feat_names,"blocks":blocks,
                "y_bin":float(y_bin),"y_cont":float(chair) if chair is not None else np.nan,
                "_baseline_pools":{"entropy":_bp_entropy,"perplexity":_bp_perplex},
                "_conf_pools": _conf_pools,
            })
    return rows

def assemble_matrix(rows, feat_names):
    D=len(feat_names)
    Xm=np.full((len(rows),D),np.nan,float)
    Xt10=np.full((len(rows),D),np.nan,float)
    idx={n:i for i,n in enumerate(feat_names)}
    yb=np.zeros((len(rows),),float); yc=np.full((len(rows),),np.nan,float)
    for i,ex in enumerate(rows):
        yb[i]=ex["y_bin"]; yc[i]=ex["y_cont"]
        # only use features that were present during training
        ids=[idx[n] for n in ex["feat_names"] if n in idx]
        src=[j for j,n in enumerate(ex["feat_names"]) if n in idx]
        Xm[i,ids]=ex["blocks"]["mean"][src]
        Xt10[i,ids]=ex["blocks"]["tail10"][src]
    return Xm,Xt10,yb,yc

def extract_baseline_vector(rows,key,pool):
    vals=[]
    for ex in rows:
        bp=ex.get("_baseline_pools",{})
        v=((bp.get(key,{}) or {}).get(pool,np.nan))
        vals.append(float(v) if (v==v) else np.nan)
    return np.array(vals,float)

def minmax_01(x):
    x=np.asarray(x,float)
    m=np.isfinite(x)
    if m.sum()<2: return np.full_like(x,np.nan)
    lo,hi=np.nanmin(x[m]),np.nanmax(x[m])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi<=lo: return np.full_like(x,np.nan)
    out=(x-lo)/(hi-lo); out[~m]=np.nan
    return np.clip(out,0,1)

# ---- load train artifacts ----

def load_json(path):
    with open(path,"r",encoding="utf-8") as f: return json.load(f)

def load_head(head_path):
    obj=load_json(head_path)
    w=np.array(obj["w"],float); b=float(obj["b"])
    return w,b

def apply_scalers(X, train_dir:Path, tag):
    # read chain_* by presence
    steps=[]
    i=1
    while (train_dir/f"scaler_{tag}_step{i}.json").exists():
        steps.append(load_json(train_dir/f"scaler_{tag}_step{i}.json")); i+=1
    Xo=X.copy()
    for s in steps:
        kind=s["kind"]
        if kind=="standard":
            mean=np.array(s["mean"],float); scale=np.array(s["scale"],float)
            Xo=(Xo-mean)/np.where(scale==0,1,scale)
        elif kind=="robust":
            center=np.array(s.get("center", np.zeros(Xo.shape[1])),float)
            scale=np.array(s.get("scale",  np.ones (Xo.shape[1])),float)
            Xo=(Xo-center)/np.where(scale==0,1,scale)
        elif kind=="minmax":
            # We didn't persist min/max; minmax was only used optionally in train.
            # Skip to avoid mismatched stats; train didn't save those.
            pass
        else:
            pass
    return Xo

def apply_imputer(X, train_dir:Path, key):
    imp=load_json(train_dir/"imputer.json")[key]
    med=np.array(imp,float)
    X2=X.copy(); mask=~np.isfinite(X2)
    if mask.any(): X2[mask]=np.take(med, np.where(mask)[1])
    return X2

def iso_interp(train_dir:Path, tag:str):
    p=train_dir/f"iso_{tag}.json"
    if not p.exists(): return None
    obj=load_json(p); xs=np.asarray(obj["xs"],float); qs=np.asarray(obj["qs"],float)
    def f(s):
        s=np.asarray(s,float)
        out=np.interp(s, xs, qs, left=qs[0], right=qs[-1])
        return np.clip(out,0,1)
    return f

# ---- main ----

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train-out-dir", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    args=ap.parse_args()

    train_dir=Path(args.train_out_dir); out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    rows=load_rows_earlypool(args.jsonl)
    if not rows:
        print("[warn] no rows to evaluate"); return

    # Load feature names from training schema to ensure exact alignment with scalers/weights
    schema_path = train_dir / "pools_schema.json"
    if schema_path.exists():
        feat_union = load_json(schema_path).get("feature_names", [])
    else:
        feat_union=[]; seen=set()
        for ex in rows:
            for n in ex["feat_names"]:
                if n not in seen: seen.add(n); feat_union.append(n)

    Xm,Xt10,yb,yc = assemble_matrix(rows, feat_union)

    # scalers/imputers
    Xm = apply_scalers(Xm, train_dir, "mean")
    Xt10 = apply_scalers(Xt10, train_dir, "tail10")
    Xm  = apply_imputer(Xm, train_dir, "mean")
    Xt10= apply_imputer(Xt10, train_dir, "tail")

    # load heads
    w1,b1 = load_head(train_dir/"weights_M1_mean_logistic.json")
    w2,b2 = load_head(train_dir/"weights_M2_tail10_logistic.json")
    w3,b3 = load_head(train_dir/"weights_M3_mean_linear.json")
    w4,b4 = load_head(train_dir/"weights_M4_tail10_linear.json")

    # predict
    sig = lambda z: 1./(1.+np.exp(-z))
    R1 = sig(Xm@w1 + b1)
    R2 = sig(Xt10@w2 + b2)
    R3_raw = Xm@w3 + b3         # unbounded
    R4_raw = Xt10@w4 + b4       # unbounded
    R3_sig = sig(R3_raw)
    R4_sig = sig(R4_raw)

    # isotonic (if available)
    iso1=iso_interp(train_dir,"M1_mean_logistic")
    iso2=iso_interp(train_dir,"M2_tail10_logistic")
    iso3=iso_interp(train_dir,"M3_mean_linear")
    iso4=iso_interp(train_dir,"M4_tail10_linear")
    R1_iso = (iso1(R1) if iso1 else np.full_like(R1,np.nan))
    R2_iso = (iso2(R2) if iso2 else np.full_like(R2,np.nan))
    R3_iso = (iso3(R3_raw) if iso3 else np.full_like(R3_raw,np.nan))
    R4_iso = (iso4(R4_raw) if iso4 else np.full_like(R4_raw,np.nan))

    # baselines from JSONL (uses separately stored _conf_pools)
    def pull_conf(rows):
        return {
            pool: np.array(
                [float(ex.get("_conf_pools", {}).get(pool, np.nan)) for ex in rows],
                dtype=float
            )
            for pool in ["mean", "tail10", "tail25"]
        }
    def pull_base(rows,key):
        return {
            "mean":extract_baseline_vector(rows,key,"mean"),
            "tail10":extract_baseline_vector(rows,key,"tail10"),
            "tail25":extract_baseline_vector(rows,key,"tail25"),
        }
    CONF=pull_conf(rows); ENT=pull_base(rows,"entropy"); PPL=pull_base(rows,"perplexity")

    # meta-lite (if available)
    R8=None
    p_meta=train_dir/"weights_M8_meta_lite.json"
    if p_meta.exists():
        meta=load_json(p_meta)
        base_keys=meta["bases"]
        # construct Bmat in same order
        pool={
            "M1_mean":R1,"M2_tail10":R2,"M3_mean_sig":R3_sig,"M4_tail10_sig":R4_sig,
            "CONF_mean":CONF["mean"],"CONF_tail10":CONF["tail10"],"CONF_tail25":CONF["tail25"],
            "ENT_mean":ENT["mean"],"ENT_tail10":ENT["tail10"],"ENT_tail25":ENT["tail25"],
            "PPL_mean":PPL["mean"],"PPL_tail10":PPL["tail10"],"PPL_tail25":PPL["tail25"],
        }
        Bmat=np.column_stack([np.asarray(pool[k],float) for k in base_keys])
        coef=np.asarray(meta.get("coef"),float) if meta.get("coef") is not None else None
        bias=float(meta.get("bias",0.0))
        if coef is not None and coef.ndim==1:
            R8=Bmat@coef + bias
        else:
            R8=None

    # build CSV with raw + normalized_01 + iso_01 per model
    sids=[ex["sid"] for ex in rows]
    chair=np.asarray([ex["y_cont"] for ex in rows],float)
    hallu=np.asarray([ex["y_bin"] for ex in rows],float)

    def add_blocks(name, raw):
        raw=np.asarray(raw,float)
        return {
            name: raw,
            f"{name}_normalized_01": minmax_01(raw),
            f"{name}_iso_01": None  # filled later
        }

    cols={
        "sid":np.array(sids,object),
        "chair":chair,
        "has_hallu":hallu,
        **add_blocks("M1_mean_logistic", R1),
        **add_blocks("M2_tail10_logistic", R2),
        **add_blocks("M3_mean_linear", R3_raw),
        **add_blocks("M4_tail10_linear", R4_raw),
        "M3_mean_sigmoid": R3_sig,
        "M4_tail10_sigmoid": R4_sig,
        # meta
        **({"M8_meta_lite":R8,"M8_meta_lite_normalized_01":(minmax_01(R8) if R8 is not None else np.full_like(chair,np.nan))} if R8 is not None else {}),
        # baselines
        "B-conf-mean":CONF["mean"], "B-conf-tail10":CONF["tail10"], "B-conf-tail25":CONF["tail25"],
        "B-entropy-mean":ENT["mean"], "B-entropy-tail10":ENT["tail10"], "B-entropy-tail25":ENT["tail25"],
        "B-ppl-mean":PPL["mean"], "B-ppl-tail10":PPL["tail10"], "B-ppl-tail25":PPL["tail25"],
    }
    # fill iso columns
    if "M1_mean_logistic_iso_01" in cols:
        pass
    cols["M1_mean_logistic_iso_01"]=R1_iso
    cols["M2_tail10_logistic_iso_01"]=R2_iso
    cols["M3_mean_linear_iso_01"]=R3_iso
    cols["M4_tail10_linear_iso_01"]=R4_iso

    # write CSV
    import csv
    header=list(cols.keys())
    with open(out_dir/"predictions_minimal_components.csv","w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(header)
        N=len(sids)
        for i in range(N):
            row=[]
            for k in header:
                v=cols[k][i] if isinstance(cols[k],np.ndarray) else cols[k]
                if isinstance(v,float):
                    row.append("" if not np.isfinite(v) else f"{v:.6f}")
                else:
                    row.append(v)
            w.writerow(row)

    # metrics for ALL
    def pearson(a,b):
        a=np.asarray(a,float); b=np.asarray(b,float)
        m=np.isfinite(a)&np.isfinite(b)
        if m.sum()<2: return float("nan")
        aa=(a[m]-a[m].mean())/(a[m].std()+1e-12)
        bb=(b[m]-b[m].mean())/(b[m].std()+1e-12)
        return float((aa*bb).mean())
    def bin_metrics(y_true, score):
        y=np.asarray(y_true,float); s=np.asarray(score,float)
        try: auc=float(roc_auc_score(y,s))
        except Exception: auc=float("nan")
        try: ap=float(average_precision_score(y,s))
        except Exception: ap=float("nan")
        acc=float(((s>=0.5).astype(float)==y).mean())
        return {"auc":auc,"ap":ap,"acc@0.5":acc}

    M={}
    # token heads
    M["M1_mean_logistic"] = {
        "pearson_R_chair": pearson(cols["M1_mean_logistic"], chair),
        "pearson_iso_R_chair": pearson(cols["M1_mean_logistic_iso_01"], chair),
        "binary_on_1minusR": bin_metrics(hallu, 1.0-cols["M1_mean_logistic"])
    }
    M["M2_tail10_logistic"] = {
        "pearson_R_chair": pearson(cols["M2_tail10_logistic"], chair),
        "pearson_iso_R_chair": pearson(cols["M2_tail10_logistic_iso_01"], chair),
        "binary_on_1minusR": bin_metrics(hallu, 1.0-cols["M2_tail10_logistic"])
    }
    M["M3_mean_linear"] = {
        "pearson_raw_R_chair": pearson(cols["M3_mean_linear"], chair),
        "pearson_sig_R_chair": pearson(cols["M3_mean_sigmoid"], chair),
        "pearson_iso_R_chair": pearson(cols["M3_mean_linear_iso_01"], chair)
    }
    M["M4_tail10_linear"] = {
        "pearson_raw_R_chair": pearson(cols["M4_tail10_linear"], chair),
        "pearson_sig_R_chair": pearson(cols["M4_tail10_sigmoid"], chair),
        "pearson_iso_R_chair": pearson(cols["M4_tail10_linear_iso_01"], chair)
    }
    # meta
    if "M8_meta_lite" in cols:
        M["M8_meta_lite"] = {
            "pearson_R_chair": pearson(cols["M8_meta_lite"], chair)
        }
    # baselines
    M["B_conf"] = {
        "mean": pearson(cols["B-conf-mean"], chair),
        "tail10": pearson(cols["B-conf-tail10"], chair),
        "tail25": pearson(cols["B-conf-tail25"], chair),
    }
    M["B_entropy"] = {
        "mean": pearson(cols["B-entropy-mean"], chair),
        "tail10": pearson(cols["B-entropy-tail10"], chair),
        "tail25": pearson(cols["B-entropy-tail25"], chair),
    }
    M["B_ppl"] = {
        "mean": pearson(cols["B-ppl-mean"], chair),
        "tail10": pearson(cols["B-ppl-tail10"], chair),
        "tail25": pearson(cols["B-ppl-tail25"], chair),
    }

    with open(out_dir/"metrics.json","w",encoding="utf-8") as f:
        json.dump(M, f, indent=2)

    print(f"[done] wrote: {out_dir/'metrics.json'} and CSV: {out_dir/'predictions_minimal_components.csv'}")

if __name__=="__main__":
    main()
