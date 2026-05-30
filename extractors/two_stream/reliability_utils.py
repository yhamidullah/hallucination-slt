#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Two-stream reliability exporter (schema-aligned with SpaMo/T5).

- Runs three teacher-forced passes on the same decoder prefix:
  (1) with the true video embeddings,
  (2) with a *true* no-video counterfactual: zero embeddings + zero mask,
  (3) with a batch-rolled mismatched video ("x'").

- Exports the SAME JSONL schema as the SpaMo exporter:
  { sid, split, generated_text, reference_text, generated_ids, teacher_prefix_ids,
    hidden_sensitivity: {angle, prob, pools{mean,harm,tail10,ewm,min}},
    cross_attn_usage: {
       scaled_with, scaled_without, diff_scaled, prob,
       pools: {with:{...}, without:{...}, diff:{...}}
    },
    r2_counterfactual: {
       yhat_ids, p_v_y, p0_y, pm_y, delta_clean, delta_mis,
       log_margin, logit_margin, prob,
       H_delta, KL_v_cf, JS_v_cf, gap_delta,
       pools{...}
    }
  }
"""

import os, math, json
import torch
import torch.nn.functional as F

# ----------------------- numerics & helpers -----------------------
EPS = 1e-6
ATTN_FLOAT = torch.float16
TAIL_Q = 0.27
USE_SIGMOID = False
ATTN_K = 5.0
def _to_cpu_list(x: torch.Tensor):
    return x.detach().to("cpu").tolist()

def _sanitize(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

def _angle_from_cos(cosv: torch.Tensor):
    return torch.arccos(cosv.clamp(-1.0, 1.0)) / math.pi  # [0,1]

def _cos(h1: torch.Tensor, h0: torch.Tensor):
    h1n = F.normalize(h1, p=2, dim=-1)
    h0n = F.normalize(h0, p=2, dim=-1)
    return (h1n * h0n).sum(dim=-1).clamp(-1.0, 1.0)

def _quantile_scale_vec(x: torch.Tensor, qlow=0.10, qhigh=0.90):
    lo = torch.quantile(x, qlow)
    hi = torch.quantile(x, qhigh)
    denom = (hi - lo).clamp_min(1e-6)
    return ((x - lo) / denom).clamp(0.0, 1.0)

def _sentence_pools(v: torch.Tensor, tail_q=TAIL_Q, alpha=0.9):
    v = v.float()
    T = v.numel()
    mean = v.mean()
    harm = T / (v.clamp_min(1e-6).reciprocal().sum())
    k = max(1, int(math.ceil(tail_q * T)))
    tail = v.topk(k, largest=False).values.mean()
    w = torch.pow(torch.full((T,), alpha, device=v.device), torch.arange(T - 1, -1, -1, device=v.device))
    ewm = (w * v).sum() / w.sum().clamp_min(1e-6)
    vmin = v.min()
    return {
        "mean": float(mean), "harm": float(harm),
        "tail10": float(tail), "ewm": float(ewm), "min": float(vmin),
    }

def _safe_softmax(logits: torch.Tensor, dim=-1):
    log = logits.float()
    log = log - log.amax(dim=dim, keepdim=True)
    p = F.softmax(log, dim=dim)
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    z = p.sum(dim=dim, keepdim=True).clamp_min(EPS)
    return p / z

def _attn_mass_tokenwise(xattn_list, b, T, device):
    """Mean-over-heads then sum over sources, average across layers → [T]."""
    if not xattn_list:
        return torch.zeros(T, device=device)
    masses = []
    for att in xattn_list:
        # att: [B, heads, T, S]
        a = att[b].to(dtype=ATTN_FLOAT)  # [heads,T,S]
        masses.append(a.mean(0).sum(-1).to(torch.float32))  # [T]
    return torch.stack(masses, 0).mean(0)  # [T]
#---------
def _attn_conc_peak(xattn_list, b, T, device):
    if not xattn_list:
        return torch.zeros(T, device=device)
    peaks = []
    for att in xattn_list:                               # att: [B, H, T, S]
        a = att[b].to(dtype=ATTN_FLOAT)                  # [H, T, S]
        # mean over heads, then take the maximal position mass per token
        peak = a.mean(0).amax(dim=-1).to(torch.float32)  # [T]
        peaks.append(peak)
    return torch.stack(peaks, 0).mean(0)                 # [T]

# ------------- Baselines (confidence & entropy/perplexity) -------------
def _token_entropy_from_probs(p_step: torch.Tensor) -> torch.Tensor:
    p = _sanitize(p_step).clamp_min(EPS)
    return (-(p * p.log()).sum(dim=-1)).to(torch.float32)

def _perplexity_from_token_probs(p_token: torch.Tensor) -> torch.Tensor:
    p = _sanitize(p_token).clamp_min(EPS)
    return (1.0 / p).to(torch.float32)

# ------------- Distribution deltas (H/JS/KL) + logit gap ---------------
def _entropy_rows(P: torch.Tensor, eps=1e-12) -> torch.Tensor:
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Z = P.sum(dim=-1, keepdim=True).clamp_min(eps)
    Pn = (P / Z).clamp_min(eps)
    return (-(Pn * Pn.log()).sum(dim=-1)).to(torch.float32)

def _kl_rows(P: torch.Tensor, Q: torch.Tensor, eps=1e-12) -> torch.Tensor:
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Q = torch.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
    P /= P.sum(dim=-1, keepdim=True).clamp_min(eps)
    Q /= Q.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (P * (P.clamp_min(eps).log() - Q.clamp_min(eps).log())).sum(dim=-1).to(torch.float32)

def _js_rows(P: torch.Tensor, Q: torch.Tensor, eps=1e-12) -> torch.Tensor:
    M = 0.5 * (P + Q)
    return 0.5 * _kl_rows(P, M, eps=eps) + 0.5 * _kl_rows(Q, M, eps=eps)

def _top2_gap(Z: torch.Tensor) -> torch.Tensor:
    if Z.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=Z.device)
    top2 = torch.topk(Z.to(torch.float32), k=2, dim=-1).values  # [T,2]
    return (top2[:, 0] - top2[:, 1]).to(torch.float32)

# ----------------------- main exporter -----------------------
@torch.no_grad()
def export_reliability_components_mbart(
    model,                                  # HF encoder-decoder (e.g., MBART/T5-like)
    input_embeds: torch.Tensor,             # [B,S,H]
    input_masks: torch.Tensor,              # [B,S]
    generated_ids: torch.Tensor,            # [B,T_gen]
    split: str,
    batch_idx: int,
    out_dir: str,
    out_name: str = "reliability_components",
    gen_texts=None,
    ref_texts=None,
):
    """
    Three passes (video / no-video / mismatched), hidden-sensitivity,
    cross-attention (with/without/diff scaled), counterfactual probability margins
    (log/logit/deltas) + extras (H_delta, KL, JS, gap_delta). Dump SpaMo-aligned JSONL.
    """
    B, S, _ = input_embeds.shape
    device = input_embeds.device
    out_dir = os.getenv("RELOUT", out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{out_name}.{split}.jsonl")

    # teacher IDs: shift generated sequences to exclude the final EOS
    teacher_ids = generated_ids.clone()[:, :-1]  # [B, T]
    if teacher_ids.size(1) == 0:
        return out_path
    T = teacher_ids.size(1)

    def _forward(embeds, masks, decoder_input_ids,
                 output_attentions=True, output_hidden_states=True):
        #model.config.attn_implementation = "eager"
        out = model(
            inputs_embeds=embeds,
            attention_mask=masks,
            decoder_input_ids=decoder_input_ids,
            use_cache=False,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        return out.logits, out.decoder_hidden_states, out.cross_attentions

    # (1) video-enabled
    logits_v, dec_hid_v, xattn_v = _forward(input_embeds, input_masks, teacher_ids,
                                            output_attentions=True, output_hidden_states=True)

    # (2) true "no-video" → ZERO embeddings + ZERO mask (cut encoder entirely)
    zero_embeds = torch.zeros_like(input_embeds)
    zero_masks  = torch.zeros_like(input_masks)
    logits_0, dec_hid_0, xattn_0 = _forward(zero_embeds, zero_masks, teacher_ids,
                                            output_attentions=True, output_hidden_states=True)

    # (3) mismatched video: batch-roll
    mismatched_embeds = torch.roll(input_embeds, shifts=1, dims=0)
    mismatched_masks  = torch.roll(input_masks,  shifts=1, dims=0)
    logits_m, _, _    = _forward(mismatched_embeds, mismatched_masks, teacher_ids,
                                 output_attentions=False, output_hidden_states=False)

    # probabilities
    with torch.cuda.amp.autocast(False):
        p_v = _safe_softmax(logits_v)  # [B,T,V]
        p_0 = _safe_softmax(logits_0)
        p_m = _safe_softmax(logits_m)

    # choose counterfactual per token (probabilities & logits)
    P_cf = torch.maximum(p_0[:, :T, :], p_m[:, :T, :])  # [B,T,V]
    Z_v = logits_v[:, :T, :]
    Z_0 = logits_0[:, :T, :]
    Z_m = logits_m[:, :T, :]

    def _choose_cf_logits(Z0, Zm):
        top0 = Z0.max(dim=-1).values  # [B,T]
        topm = Zm.max(dim=-1).values  # [B,T]
        use0 = (top0 >= topm).unsqueeze(-1)  # [B,T,1]
        return torch.where(use0, Z0, Zm)

    Z_cf = _choose_cf_logits(Z_0, Z_m)

    export_rows = []
    for b in range(B):
        # ---------- hidden sensitivity ----------
        last_h_v = dec_hid_v[-1][b, :T, :]  # [T,H]
        last_h_0 = dec_hid_0[-1][b, :T, :]
        cos = _cos(last_h_v, last_h_0)
        ang = _angle_from_cos(cos)             # [T] in [0,1]
        s_hid = _sanitize(ang)
        pools_hid = _sentence_pools(s_hid)
        # ---------- cross attention usage ----------
        att_with = _attn_conc_peak(xattn_v, b, T, device)  # or _attn_conc_peak(...)
        att_wo = _attn_conc_peak(xattn_0, b, T, device)

        att_with_s = _quantile_scale_vec(att_with)  # [0,1], continuous
        att_wo_s = _quantile_scale_vec(att_wo)
        att_diff_s = (att_with - att_wo)  # optional diff view

        pools_att_with = _sentence_pools(att_with_s)
        pools_att_wo   = _sentence_pools(att_wo_s)
        att_prob = torch.sigmoid(ATTN_K * att_diff_s) if USE_SIGMOID else att_diff_s
        pools_att_diff = _sentence_pools(att_prob)

        # ---------- counterfactual probability reliability ----------
        pv_b = p_v[b, :T, :]
        p0_b = p_0[b, :T, :]
        pm_b = p_m[b, :T, :]
        Pc_b = P_cf[b, :T, :]
        Zv_b = Z_v[b, :T, :]
        Zc_b = Z_cf[b, :T, :]

        yhat_ids = pv_b.argmax(-1)  # [T]
        gather = yhat_ids.unsqueeze(-1)

        def _gather_prob(p):
            vals = p.gather(-1, gather).squeeze(-1)
            return vals.clamp(EPS, 1.0 - EPS)

        p_v_y = _gather_prob(pv_b)
        p0_y  = _gather_prob(p0_b)
        pm_y  = _gather_prob(pm_b)
        p_cf_y = torch.maximum(p0_y, pm_y).clamp(EPS, 1.0 - EPS)

        log_margin    = torch.log(p_v_y) - torch.log(p_cf_y)
        logit = lambda p: torch.log(p) - torch.log1p(-p)
        logit_margin  = logit(p_v_y) - logit(p_cf_y)

        if USE_SIGMOID:
            prob_sigmoid = torch.sigmoid(log_margin) # [T] in (0,1)
        else:
            prob_sigmoid = log_margin

        delta_clean = p_v_y - p0_y
        delta_mis   = p_v_y - pm_y
        pools_r2 = _sentence_pools(_sanitize(logit_margin))

        # ---------- extras (per-token) ----------
        H_delta_b = (_entropy_rows(Pc_b) - _entropy_rows(pv_b))   # cf - video
        KL_v_cf_b = _kl_rows(pv_b, Pc_b)
        JS_v_cf_b = _js_rows(pv_b, Pc_b)
        gap_delta_b = (_top2_gap(Zv_b) - _top2_gap(Zc_b))         # video - cf

        # ---------- baselines ----------
        tok_entropy = _token_entropy_from_probs(pv_b)
        ppl_self    = _perplexity_from_token_probs(p_v_y)
        pools_entropy = _sentence_pools(tok_entropy)
        pools_ppl_self = _sentence_pools(ppl_self)

        # ---------- assemble row ----------
        row = {
            "sid": f"{split}-{batch_idx}-{b}",
            "split": split,
            "generated_text": (gen_texts[b] if isinstance(gen_texts, list) and b < len(gen_texts) else ""),
            "reference_text": (ref_texts[b]  if isinstance(ref_texts,  list) and b < len(ref_texts)  else ""),

            "generated_ids": (generated_ids[b].tolist() if generated_ids is not None else []),
            "teacher_prefix_ids": teacher_ids[b].tolist(),

            "hidden_sensitivity": {
                "angle": _to_cpu_list(s_hid),
                "prob":  _to_cpu_list(s_hid),
                "pools": pools_hid,
            },
            "cross_attn_usage": {
                "scaled_with":    _to_cpu_list(att_with_s),
                "scaled_without": _to_cpu_list(att_wo_s),
                "diff_scaled":    _to_cpu_list(att_diff_s),
                "prob":           _to_cpu_list(att_diff_s),  # legacy alias
                "pools": {
                    "with":    pools_att_with,
                    "without": pools_att_wo,
                    "diff":    pools_att_diff,
                }
            },
            "r2_counterfactual": {
                "yhat_ids":     yhat_ids.detach().cpu().tolist(),
                "p_v_y":        _to_cpu_list(p_v_y),
                "p0_y":         _to_cpu_list(p0_y),
                "pm_y":         _to_cpu_list(pm_y),
                "delta_clean":  _to_cpu_list(delta_clean),
                "delta_mis":    _to_cpu_list(delta_mis),
                "log_margin":   _to_cpu_list(_sanitize(log_margin)),
                "logit_margin": _to_cpu_list(_sanitize(logit_margin)),
                "prob":         _to_cpu_list(_sanitize(prob_sigmoid)),
                "H_delta":      _to_cpu_list(_sanitize(H_delta_b)),
                "KL_v_cf":      _to_cpu_list(_sanitize(KL_v_cf_b)),
                "JS_v_cf":      _to_cpu_list(_sanitize(JS_v_cf_b)),
                "gap_delta":    _to_cpu_list(_sanitize(gap_delta_b)),
                "pools":        pools_r2,
            },
            "baselines": {
                "token_entropy": {
                    "per_token": _to_cpu_list(_sanitize(tok_entropy)),
                    "pools": pools_entropy,
                    "log_base": "e"
                },
                "token_perplexity": {
                    "per_token_self": _to_cpu_list(_sanitize(ppl_self)),
                    "pools_self": pools_ppl_self
                }
            },
        }
        export_rows.append(row)

    with open(out_path, "a", encoding="utf-8") as f:
        for r in export_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[reliability-two-stream] Appended {len(export_rows)} rows to {out_path}")
    return out_path
