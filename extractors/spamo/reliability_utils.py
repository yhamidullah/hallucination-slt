#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, math, json
import torch
import torch.nn.functional as F

# ========================= Reliability Components Export =========================
# Configuration knobs
EPS = 1e-6
ATTN_FLOAT = torch.float16     # cross-attn storage dtype
HID_CENTER, HID_K = 0.50, 5.0  # hidden->prob mapping: sigmoid(HID_K*(angle - HID_CENTER))
ATTN_K = 5.0                   # attn diff -> prob: sigmoid(ATTN_K * diff)
TAIL_Q = 0.10                  # tail-10% pooling
USE_SIGMOID = bool(int(os.getenv("USE_SIGMOID", "0")))  # default False

# -------- Mechanistic (selective-head) mode switches --------
USE_MECHANISTIC = bool(int(os.getenv("USE_MECHANISTIC", "0")))  # default False
MECH_TOP_N = int(os.getenv("MECH_TOP_N", "300"))                # default 300
MECH_MASK_FACTOR = float(os.getenv("MECH_MASK_FACTOR", "0.0"))  # default 0.0
IMPROVEMENTS_PKL = os.getenv("IMPROVEMENTS_PKL", "causal_head_importance_res.pkl")

# cache for improvements list so we only load once
_MECH_IMPROVEMENTS = None

########## BASELINE
def _token_entropy_from_probs(p_step: torch.Tensor) -> torch.Tensor:
    """
    p_step: [T, V] probabilities for each decoding step (already softmaxed).
    Returns per-token entropy H_t (natural log).
    """
    p = _sanitize(p_step).clamp_min(EPS)
    return (-(p * p.log()).sum(dim=-1)).to(torch.float32)  # [T]

def _perplexity_from_token_probs(p_token: torch.Tensor) -> torch.Tensor:
    """
    p_token: [T] probabilities of the chosen token at each step.
    Returns per-token self-perplexity: 1 / p(yhat).
    """
    p = _sanitize(p_token).clamp_min(EPS)
    return (1.0 / p).to(torch.float32)  # [T]

#########
def _entropy_rows(P: torch.Tensor, eps=1e-12) -> torch.Tensor:
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Z = P.sum(dim=-1, keepdim=True).clamp_min(eps)
    Pn = (P / Z).clamp_min(eps)
    return (-(Pn * Pn.log()).sum(dim=-1)).to(torch.float32)  # [T]

def _kl_rows(P: torch.Tensor, Q: torch.Tensor, eps=1e-12) -> torch.Tensor:
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Q = torch.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
    P /= P.sum(dim=-1, keepdim=True).clamp_min(eps)
    Q /= Q.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (P * (P.clamp_min(eps).log() - Q.clamp_min(eps).log())).sum(dim=-1).to(torch.float32)

def _js_rows(P: torch.Tensor, Q: torch.Tensor, eps=1e-12) -> torch.Tensor:
    P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    Q = torch.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
    M = 0.5 * (P + Q)
    return 0.5 * _kl_rows(P, M, eps=eps) + 0.5 * _kl_rows(Q, M, eps=eps)

def _top2_gap(Z: torch.Tensor) -> torch.Tensor:
    if Z.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32, device=Z.device)
    top2 = torch.topk(Z.to(torch.float32), k=2, dim=-1).values  # [T, 2]
    return (top2[:, 0] - top2[:, 1]).to(torch.float32)          # [T]


# =============================== Core helpers ===================================
def _sanitize(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

def _safe_softmax_from_logits(logits: torch.Tensor) -> torch.Tensor:
    log = logits.to(torch.float32)
    row_max = torch.amax(log, dim=-1, keepdim=True)
    finite_row = torch.isfinite(row_max)
    log = log - torch.where(finite_row, row_max, torch.zeros_like(row_max))
    p = torch.softmax(log, dim=-1)
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    row_sum = p.sum(dim=-1, keepdim=True).clamp_min(EPS)
    p = p / row_sum
    return p

def _cosine(x, y, dim=-1, eps=1e-6):
    x = F.normalize(x, p=2, dim=dim, eps=eps)
    y = F.normalize(y, p=2, dim=dim, eps=eps)
    return (x * y).sum(dim=dim).clamp(-1.0 + 1e-6, 1.0 - 1e-6)

def _angle_from_cos(cosv):
    return torch.arccos(cosv).to(torch.float32) / math.pi  # [0,1]

def _quantile_scale_vec(x: torch.Tensor, qlow=0.10, qhigh=0.90):
    x = _sanitize(x)
    if x.numel() == 0:
        return x
    lo = torch.quantile(x, qlow)
    hi = torch.quantile(x, qhigh)
    denom = (hi - lo).clamp_min(1e-6)
    z = ((x - lo) / denom).clamp(0.0, 1.0)
    return _sanitize(z)

def _sentence_pools(r_t: torch.Tensor, tail_q=TAIL_Q, alpha=0.9):
    r_t = r_t.to(torch.float32)
    T = r_t.numel()
    if T == 0:
        return {"mean": 0.0, "harm": 0.0, "tail10": 0.0, "ewm": 0.0, "min": 0.0}
    mean = r_t.mean().item()
    harm = (T / (1.0 / r_t.clamp_min(1e-6)).sum()).item()
    k = max(1, int(math.ceil(tail_q * T)))
    tail10 = torch.topk(r_t, k, largest=False).values.mean().item()
    weights = torch.pow(torch.full((T,), alpha, device=r_t.device), torch.arange(T - 1, -1, -1, device=r_t.device))
    ewm = ((weights * r_t).sum() / weights.sum().clamp_min(1e-6)).item()
    rmin = r_t.min().item()
    return {"mean": mean, "harm": harm, "tail10": tail10, "ewm": ewm, "min": rmin}

def _teacher_forced_pass_t5(model, inputs_embeds, enc_attn_mask, decoder_input_ids,
                            use_encoder=True, output_attn=True, output_hid=True):
    out = model(
        inputs_embeds=(inputs_embeds if use_encoder else torch.zeros_like(inputs_embeds)),
        attention_mask=(enc_attn_mask if use_encoder else torch.zeros_like(enc_attn_mask)),
        decoder_input_ids=decoder_input_ids,
        use_cache=False,
        output_attentions=output_attn,
        output_hidden_states=output_hid,
        return_dict=True,
    )
    return out.logits, out.decoder_hidden_states, out.cross_attentions  # logits [B,T,V], lists


# =========================== Mechanistic utilities ===============================
def _load_head_improvements(path=IMPROVEMENTS_PKL):
    global _MECH_IMPROVEMENTS
    if _MECH_IMPROVEMENTS is not None:
        return _MECH_IMPROVEMENTS
    try:
        import pickle
        with open(path, "rb") as f:
            _MECH_IMPROVEMENTS = pickle.load(f)
    except Exception as e:
        print(f"[mechanistic] Warning: failed to load '{path}': {e}. Falling back to averaging.")
        _MECH_IMPROVEMENTS = []
    return _MECH_IMPROVEMENTS

def _build_cross_attn_head_mask(t5_model, suppress_pairs, factor=0.0, device=None):
    L = t5_model.config.num_layers
    H = t5_model.config.num_heads
    device = device or torch.device("cpu")
    mask = torch.ones(L, H, device=device, dtype=torch.float32)
    for (l, h) in suppress_pairs or []:
        if 0 <= l < L and 0 <= h < H:
            mask[l, h] = factor
    return mask

def _mechanistic_attn_token_scores(t5_model, xattn_layers, *,
                                   topN=MECH_TOP_N,
                                   mask_factor=MECH_MASK_FACTOR,
                                   device=None):
    if not xattn_layers:
        return None
    device = device or (xattn_layers[0].device if torch.is_tensor(xattn_layers[0]) else torch.device("cpu"))
    try:
        L_stack = torch.stack([_sanitize(x).to(ATTN_FLOAT) for x in xattn_layers], dim=0)  # [L,H,T,S]
    except Exception as e:
        print(f"[mechanistic] stacking cross-attn failed: {e}.")
        return None
    t = L_stack.unsqueeze(0)  # [1, L, H, T, S]

    improvements = _load_head_improvements()
    if len(improvements) >= 1:
        suppress_pairs = [(l, h) for (l, h), _delta in improvements[:max(1, int(topN))]]
        mask_LH = _build_cross_attn_head_mask(t5_model, suppress_pairs, factor=mask_factor, device=device)  # [L,H]
        mask_expanded = mask_LH.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # [1,L,H,1,1]
        t = t * mask_expanded

    raw = t.mean(dim=1).mean(dim=1).mean(dim=-1).to(torch.float32)  # [1,T]
    probs = _quantile_scale_vec(raw.squeeze(0)).unsqueeze(0)  # [1,T]
    if USE_SIGMOID:
        probs = torch.sigmoid(ATTN_K * (probs - 0.5))

    return {"prob": _sanitize(probs), "raw": _sanitize(raw)}


# ================================ Main API ======================================
@torch.no_grad()
def export_reliability_components(
    t5_model,
    input_embeds: torch.Tensor,        # [B,S_e,H_e]
    input_masks: torch.Tensor,         # [B,S_e]
    generated: torch.Tensor,           # [B,Tg]
    split: str,
    batch_idx: int,
    generated_strings,                 # List[str] len=B
    reference_strings,                 # List[str] len=B
    output_dir_env: str = "OUTPUT_DIR",
):
    """
    Runs teacher-forced passes (video / no-video / mismatched), computes reliability
    components (logit margin, hidden-state sensitivity, cross-attn usage),
    and appends JSONL rows to {OUTPUT_DIR}/reliability_components.jsonl.

    Shapes expected from T5:
      - cross_attentions: list length L of tensors [B, H, T, S]
      - decoder_hidden_states: list length (num_dec_layers+1); we use [-1] (last) as [B,T,D]
    """
    device = input_embeds.device
    B = input_embeds.size(0)

    # ---------- Build teacher-forced prefixes from generated (shifted) ----------
    teacher_ids = generated.clone()[:, :-1]  # [B, T]
    T = teacher_ids.size(1)

    # ---------- Construct no-video & mismatched encoder inputs ----------
    no_video_embeds = torch.zeros_like(input_embeds)
    no_video_masks = torch.zeros_like(input_masks)
    mismatched_embeds = torch.roll(input_embeds, shifts=1, dims=0)  # batch roll
    mismatched_masks = torch.roll(input_masks, shifts=1, dims=0)

    # ---------- Forward passes (video / no-video / mismatched) ----------
    logits_v, dec_hid_v, xattn_v = _teacher_forced_pass_t5(
        t5_model, input_embeds, input_masks, teacher_ids,
        use_encoder=True, output_attn=True, output_hid=True
    )
    logits_0, dec_hid_0, xattn_0 = _teacher_forced_pass_t5(
        t5_model, no_video_embeds, no_video_masks, teacher_ids,
        use_encoder=True, output_attn=True, output_hid=True
    )
    logits_m, dec_hid_m, xattn_m = _teacher_forced_pass_t5(
        t5_model, mismatched_embeds, mismatched_masks, teacher_ids,
        use_encoder=True, output_attn=True, output_hid=True
    )

    # ---------- Probabilities ----------
    with torch.cuda.amp.autocast(False):
        p_v = _safe_softmax_from_logits(logits_v)  # [B,T,V]
        p_0 = _safe_softmax_from_logits(logits_0)
        p_m = _safe_softmax_from_logits(logits_m)

    P_cf = torch.maximum(p_0[:, :T, :], p_m[:, :T, :])  # [B, T, V]
    Z_v = logits_v[:, :T, :]
    Z_0 = logits_0[:, :T, :]
    Z_m = logits_m[:, :T, :]

    def _choose_cf_logits(Z0, Zm):
        top0 = Z0.max(dim=-1).values  # [B,T]
        topm = Zm.max(dim=-1).values  # [B,T]
        use0 = (top0 >= topm).unsqueeze(-1)  # [B,T,1]
        return torch.where(use0, Z0, Zm)

    Z_cf = _choose_cf_logits(Z_0, Z_m)  # [B,T,V]

    # ---------- Helper: R2 token components (yhat margins) ----------
    def _r2_token_components(pv_b, p0_b, pm_b):
        yhat_ids = pv_b.argmax(dim=-1)  # [T]
        idx = yhat_ids.unsqueeze(-1)    # [T,1]
        p_v_y = pv_b.gather(-1, idx).squeeze(-1).clamp(EPS, 1 - EPS)  # [T]
        p0_y = p0_b.gather(-1, idx).squeeze(-1).clamp(EPS, 1 - EPS)
        pm_y = pm_b.gather(-1, idx).squeeze(-1).clamp(EPS, 1 - EPS)
        log_margin = torch.log(p_v_y) - torch.log(torch.maximum(p0_y, pm_y))
        logit = lambda p: torch.log(p) - torch.log1p(-p)
        logit_margin = logit(p_v_y) - logit(torch.maximum(p0_y, pm_y))
        return {
            "yhat_ids": yhat_ids,
            "p_v_y": p_v_y, "p0_y": p0_y, "pm_y": pm_y,
            "log_margin": log_margin, "logit_margin": logit_margin
        }

    # ---------- Gather last-layer decoder hidden ----------
    h_v_last = dec_hid_v[-1]  # [B,T,H]
    h_0_last = dec_hid_0[-1]  # [B,T,H]

    # ---------- Prepare output ----------
    out_dir = os.environ.get(output_dir_env, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "reliability_components.jsonl")
    export_rows = []

    for b in range(B):
        # --- R2 (prob-based) ---
        r2 = _r2_token_components(p_v[b, :T, :], p_0[b, :T, :], p_m[b, :T, :])
        if USE_SIGMOID:
            r2_logit_prob = torch.sigmoid(r2["logit_margin"])
        else:
            r2_logit_prob = r2["logit_margin"]

        # --- Baseline: token entropy & self-perplexity ---
        tok_entropy = _token_entropy_from_probs(p_v[b, :T, :])
        pools_entropy = _sentence_pools(tok_entropy)
        ppl_self = _perplexity_from_token_probs(r2["p_v_y"])
        pools_ppl_self = _sentence_pools(ppl_self)

        # --- Hidden-state sensitivity ---
        cos_last = _cosine(h_v_last[b, :T, :], h_0_last[b, :T, :], dim=-1)
        angle_last = _angle_from_cos(cos_last)  # [T] in [0,1]
        if USE_SIGMOID:
            hid_prob = torch.sigmoid(HID_K * (angle_last - HID_CENTER))
        else:
            hid_prob = angle_last

        # --- Cross-attention usage ---
        s_attn_v = torch.zeros(T, device=device)
        s_attn_0 = torch.zeros(T, device=device)
        attn_prob = torch.zeros(T, device=device)

        # --- Extra distribution-shift features ---
        Pv_b = p_v[b, :T, :]
        Pc_b = P_cf[b, :T, :]
        Zv_b = Z_v[b, :T, :]
        Zc_b = Z_cf[b, :T, :]

        H_delta_b = (_entropy_rows(Pc_b) - _entropy_rows(Pv_b))
        KL_v_cf_b = _kl_rows(Pv_b, Pc_b)
        JS_v_cf_b = _js_rows(Pv_b, Pc_b)
        gap_delta_b = (_top2_gap(Zv_b) - _top2_gap(Zc_b))

        if xattn_v is not None and len(xattn_v) > 0:
            MECH_FALLBACK = True
            if USE_MECHANISTIC:
                mech = _mechanistic_attn_token_scores(
                    t5_model,
                    xattn_layers=[x[b] for x in xattn_v],
                    topN=MECH_TOP_N,
                    mask_factor=MECH_MASK_FACTOR,
                    device=device,
                )
                if mech is not None:
                    attn_prob = mech["prob"][0, :T].to(device)
                    s_attn_v = mech["raw"][0, :T].to(device)
                    s_attn_0 = torch.zeros_like(s_attn_v)
                    MECH_FALLBACK = False

            if MECH_FALLBACK:
                if xattn_0 is not None and len(xattn_0) == len(xattn_v):
                    mass_v_layers, mass_0_layers = [], []
                    for li in range(len(xattn_v)):
                        v_li = _sanitize(xattn_v[li][b]).to(ATTN_FLOAT)
                        z_li = _sanitize(xattn_0[li][b]).to(ATTN_FLOAT)
                        mass_v_layers.append(v_li.mean(dim=0).sum(dim=-1).to(torch.float32))
                        mass_0_layers.append(z_li.mean(dim=0).sum(dim=-1).to(torch.float32))
                    mass_v_mean = torch.stack(mass_v_layers, dim=0).mean(0)
                    mass_0_mean = torch.stack(mass_0_layers, dim=0).mean(0)
                    s_attn_v = _quantile_scale_vec(mass_v_mean)
                    s_attn_0 = _quantile_scale_vec(mass_0_mean)
                    attn_diff = (s_attn_v - s_attn_0)
                    attn_prob = torch.sigmoid(ATTN_K * attn_diff) if USE_SIGMOID else attn_diff

        # --- Sentence-level pools ---
        pools_r2 = _sentence_pools(r2_logit_prob)
        pools_hid = _sentence_pools(hid_prob)
        pools_attn = _sentence_pools(attn_prob)

        row = {
            "sid": f"{split}-{batch_idx}-{b}",
            "split": split,
            "generated_text": generated_strings[b],
            "reference_text": reference_strings[b],

            "hidden_sensitivity": {
                "angle": _sanitize(angle_last).tolist(),
                "prob": _sanitize(hid_prob).tolist(),
                "pools": pools_hid
            },

            "cross_attn_usage": {
                "scaled_with": _sanitize(s_attn_v).tolist(),
                "scaled_without": _sanitize(s_attn_0).tolist(),
                "prob": _sanitize(attn_prob).tolist(),
                "pools": pools_attn
            },

            "r2_counterfactual": {
                "yhat_ids": r2["yhat_ids"].tolist(),
                "p_v_y": _sanitize(r2["p_v_y"]).tolist(),
                "p0_y": _sanitize(r2["p0_y"]).tolist(),
                "pm_y": _sanitize(r2["pm_y"]).tolist(),
                "log_margin": _sanitize(r2["log_margin"]).tolist(),
                "logit_margin": _sanitize(r2["logit_margin"]).tolist(),
                "prob": _sanitize(r2_logit_prob).tolist(),
                "H_delta": _sanitize(H_delta_b).tolist(),
                "KL_v_cf": _sanitize(KL_v_cf_b).tolist(),
                "JS_v_cf": _sanitize(JS_v_cf_b).tolist(),
                "gap_delta": _sanitize(gap_delta_b).tolist(),
                "pools": pools_r2
            },

            "baselines": {
                "token_entropy": {
                    "per_token": _sanitize(tok_entropy).tolist(),
                    "pools": pools_entropy,
                    "log_base": "e"
                },
                "token_perplexity": {
                    "per_token_self": _sanitize(ppl_self).tolist(),
                    "pools_self": pools_ppl_self
                }
            },
        }
        export_rows.append(row)

    with open(out_path, "a", encoding="utf-8") as f:
        for r in export_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[reliability] Appended {len(export_rows)} rows to {out_path}")
    return out_path
