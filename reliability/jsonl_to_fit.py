#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal exporter for training reliability fusion weights.

What it DOES:
  • Reads your inputs (pred/ref) and computes CHAIR per sentence:
      - chair_i_sent  (instance-level; fraction of predicted content hallucinated)
      - has_hallu_sent (boolean)
  • Passes through token-level reliability components WITHOUT any early pooling:
      - reliability.hidden_sensitivity (list or {"prob":[...]})
      - reliability.cross_attn_usage   (expects "scaled_with"/"scaled_without" OR "with"/"without")
      - reliability.r2_counterfactual  (expects p_v_y, p0_y, pm_y, log_margin, logit_margin, prob)
  • Writes a minimal JSONL that `fit_reliability_weights.py` expects.

What it REMOVES (on purpose):
  × Any per-sentence pooled features (mean/harm/tail/ewm/min)
  × Baseline pools (entropy/perplexity)
  × CSV with pooled features

Outputs per split:
  - minimal_components_<split>.jsonl  (fields: sid, predicted, reference, chair_i_sent, has_hallu_sent, reliability{...})
  - chair_summary_<split>.json        (for convenience: CHAIR_S/CHAIR_I)

Usage example:
  python export_minimal_components_jsonl.py \
      --dev-jsonl dev_input.jsonl \
      --test-jsonl test_input.jsonl \
      --out-dir out_min \
      --lang de
"""

import argparse, json, math, sys, re, unicodedata, logging
from pathlib import Path
from collections import Counter, defaultdict

# ---------------------- POS & stopwords (content-token mode) ----------------------
ALLOWED_POS = {"NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "NUM"}

ZH_STOP = set([
    "的","了","著","着","呢","啊","嗎","吗","吧","呀","在","和","與","与","及","或","而","但",
    "就","也","都","還","还","很","更","最","又","被","把","给","給","對","对","從","从",
    "到","於","于","以","之","其","他","這","这","那","哪","什麼","什么","各","每","們","们",
    "是","有","無","无","并","並","且","若","則","则","而是"
])

DE_EN_STOP = set([
    # German
    'und','oder','aber','die','der','das','ein','eine','ist','im','in','am','zu','für','mit','auf','von',
    'den','dem','des','als','auch','nicht','noch','wie','wir','sie','er','es','ich','du','ihr',
    # English
    'the','a','an','and','or','but','of','to','for','on','in','at','by','with','is','are','was','were','be'
])

# ---------------------- helpers ----------------------
def contains_han(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))

def lang_defaults(lang: str):
    lang = (lang or "de").lower()
    if lang == "zh":
        return "zh_core_web_sm", "zh"
    if lang == "en":
        return "en_core_web_sm", "en"
    return "de_core_news_sm", "de"

def load_spacy(model_name: str):
    if not model_name:
        return None
    try:
        import spacy
    except Exception as e:
        sys.stderr.write(f"[warn] spaCy import failed: {e}\n")
        return None
    try:
        return spacy.load(model_name, disable=[])
    except Exception as e:
        sys.stderr.write(f"[warn] spaCy load failed for '{model_name}': {e}\n")
        return None

def build_stemmer(lang_pref: str = "de"):
    try:
        from nltk.stem.snowball import SnowballStemmer
        lp = (lang_pref or "").lower()
        if lp == "de":
            return SnowballStemmer("german").stem
        if lp == "en":
            return SnowballStemmer("english").stem
        return lambda s: s
    except Exception:
        return lambda s: s

def maybe_opencc(text: str, mode: str|None, strict: bool=True):
    if not (text and mode):
        return text
    try:
        from opencc import OpenCC
        return OpenCC(mode).convert(text)
    except Exception as e:
        if strict:
            sys.stderr.write(f"[err] OpenCC '{mode}' requested but unavailable: {e}\n")
            sys.exit(3)
        sys.stderr.write(f"[warn] OpenCC '{mode}' unavailable: {e}\n")
        return text

_CH_PUNC = "，。,！？；：、“”‘’（）《》〈〉【】—…"
def normalize_zh_spacing(s: str) -> str:
    if not s: return s
    s = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', s)
    s = re.sub(r'(?<=\d)\s+(?=\d)', '', s)
    s = re.sub(r'\s+([%s])' % _CH_PUNC, r'\1', s)
    s = re.sub(r'([%s])\s+' % _CH_PUNC, r'\1', s)
    return s

def extract_content_stems(text: str, nlp, stem_func, lang: str, opencc_mode: str|None, zh_tokenizer: str):
    if not isinstance(text, str) or not text.strip():
        return []
    lang = (lang or "de").lower()

    if lang == "zh":
        text = maybe_opencc(text, opencc_mode)
        text = normalize_zh_spacing(text)

    if lang == "zh":
        zt = (zh_tokenizer or "jieba").lower()
        if zt == "spacy":
            if nlp is None:
                try:
                    import jieba
                    return [w for w in jieba.lcut(text) if w and w not in ZH_STOP]
                except Exception:
                    return []
            out = []
            for tok in nlp(text):
                if tok.is_space or tok.is_punct: continue
                if tok.pos_ not in ALLOWED_POS: continue
                base = (tok.lemma_ or tok.text).strip()
                if base and base not in ZH_STOP:
                    out.append(base)
            if len(out) <= 1 and contains_han(text):
                try:
                    import jieba
                    toks = [w for w in jieba.lcut(text) if w and w not in ZH_STOP]
                    if toks: return toks
                except Exception:
                    pass
            return out

        # default: jieba
        try:
            import jieba
            return [w for w in jieba.lcut(text) if w and w not in ZH_STOP]
        except Exception:
            return []

    # Non-zh path
    if nlp is not None:
        out = []
        for tok in nlp(text):
            if tok.is_space or tok.is_punct: continue
            if tok.pos_ not in ALLOWED_POS: continue
            base = (tok.lemma_ if tok.lemma_ else tok.text).lower()
            if base in DE_EN_STOP: continue
            out.append(stem_func(base))
        return out

    toks = re.findall(r"[\w\-]+", (text or "").lower())
    kept = [t for t in toks if t not in DE_EN_STOP and len(t) > 2]
    return [stem_func(t) for t in kept]

def chair_counts_from_tokens(pred_tokens, ref_tokens):
    cnt_pred = Counter(pred_tokens)
    cnt_ref  = Counter(ref_tokens)
    hal_counter = Counter()
    for tok, c_pred in cnt_pred.items():
        over = c_pred - cnt_ref.get(tok, 0)
        if over > 0:
            hal_counter[tok] = over
    num_hallu = sum(hal_counter.values())
    denom_pred = max(sum(cnt_pred.values()), 1)
    denom_ref  = max(sum(cnt_ref.values()), 1)
    hallu_types = sorted(list(set(cnt_pred.keys()) - set(cnt_ref.keys())))
    return num_hallu, denom_pred, denom_ref, list(pred_tokens), list(ref_tokens), hallu_types

def aggregate_chair_split(per_rows):
    captions_total = 0
    captions_with_hallu = 0
    mentioned_total = 0
    hallucinated_total = 0
    for row in per_rows:
        captions_total += 1
        if row["has_hallu_sent"]:
            captions_with_hallu += 1
        mentioned_total += row["mentioned_total"]
        hallucinated_total += row["hallucinated_total"]
    chair_s = (captions_with_hallu / captions_total) if captions_total else 0.0
    chair_i = (hallucinated_total / mentioned_total) if mentioned_total else 0.0
    return {
        "captions_total": captions_total,
        "captions_with_halluc": captions_with_hallu,
        "mentioned_total": mentioned_total,
        "hallucinated_total": hallucinated_total,
        "chair_s": chair_s,
        "chair_i": chair_i,
    }

def safe_get(d, keys, default=None):
    cur = d
    for k in keys:
        if isinstance(k, (list, tuple)):
            v = cur.get(k[0], {}) if isinstance(cur, dict) else None
            if isinstance(v, dict):
                cur = v.get(k[1], default)
            else:
                cur = default
        else:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if cur is None:
            return default
    return cur

def first_present(d, keys, default=None):
    for k in keys:
        if isinstance(k, (list, tuple)):
            v = safe_get(d, k, default=None)
        else:
            v = d.get(k) if isinstance(d, dict) else None
        if v is not None:
            return v
    return default

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return rows

# ---------------------- minimal export (no early pooling) ----------------------
def normalize_row(row):
    sid = first_present(row, ["sid","id","sample_id","example_id","name",["meta","sid"]], default="")
    pred = first_present(row, ["generated_text","prediction","pred","hypothesis","hyp",["texts","pred"],["output","text"]], default="")
    ref  = first_present(row, ["reference_text","reference","ref","target","gold",["texts","ref"],["label","text"]], default="")
    # reliability blocks (pass through)
    rel = row.get("reliability", {})
    hs = rel.get("hidden_sensitivity", row.get("hidden_sensitivity", {}))
    if isinstance(hs, list): hs = {"prob": hs}
    attn = rel.get("cross_attn_usage", row.get("cross_attn_usage", {}))
    if isinstance(attn, list): attn = {"prob": attn}
    r2 = rel.get("r2_counterfactual", row.get("r2_counterfactual", {}))
    if not isinstance(r2, dict): r2 = {}

    return sid, pred, ref, hs, attn, r2

def process_split(split, jsonl_path: Path, preds_path: Path, refs_path: Path,
                  out_jsonl: Path, out_summary_json: Path,
                  mode: str, lang: str, nlp, stem_func, opencc_mode: str|None,
                  dataset: str, model: str,
                  inventory_matcher=None,
                  count_repeats: bool=False,
                  fill_missing_from_files: bool=True,
                  zh_tokenizer: str="jieba"):
    json_rows = read_jsonl(jsonl_path)
    preds_lines = None
    refs_lines  = None
    if fill_missing_from_files:
        preds_lines = preds_path.read_text(encoding="utf-8").splitlines() if preds_path and preds_path.exists() else None
        refs_lines  = refs_path.read_text(encoding="utf-8").splitlines() if refs_path  and refs_path.exists()  else None

    per_rows_for_agg = []
    with out_jsonl.open("w", encoding="utf-8") as wf:
        for i, row in enumerate(json_rows):
            sid, pred, ref, hs_dict, attn_dict, r2 = normalize_row(row)

            if fill_missing_from_files:
                if (not pred) and preds_lines is not None and i < len(preds_lines):
                    pred = preds_lines[i]
                if (not ref) and refs_lines is not None and i < len(refs_lines):
                    ref = refs_lines[i]

            # ---- compute CHAIR per sentence (content-token mode by default) ----
            pred_tok = extract_content_stems(pred or "", nlp, stem_func, lang, opencc_mode, zh_tokenizer)
            ref_tok  = extract_content_stems(ref  or "", nlp, stem_func, lang, opencc_mode, zh_tokenizer)
            num_hallu, denom_pred, denom_ref, pred_list, ref_list, hallu_types = chair_counts_from_tokens(pred_tok, ref_tok)
            chair_pred = num_hallu / denom_pred
            chair_i_sent = chair_pred
            has_hallu = bool(hallu_types)
            mentioned_total = denom_pred
            hallucinated_total = num_hallu
            per_rows_for_agg.append({
                "chair_i_sent": chair_i_sent,
                "has_hallu_sent": has_hallu,
                "mentioned_total": mentioned_total,
                "hallucinated_total": hallucinated_total,
            })

            # ---- build minimal record for trainer ----
            minimal = {
                "dataset": dataset,
                "model": model,
                "split": split,
                "sid": sid,
                "predicted": pred or "",
                "reference": ref or "",
                "chair_i_sent": chair_i_sent,
                "has_hallu_sent": has_hallu,
                "reliability": {
                    "hidden_sensitivity": hs_dict,     # expected: {"prob":[...]} or list
                    "cross_attn_usage": attn_dict,     # expected: has "scaled_with"/"scaled_without" or "with"/"without"
                    "r2_counterfactual": r2            # expected: p_v_y, p0_y, pm_y, log_margin, logit_margin, prob
                }
            }
            wf.write(json.dumps(minimal, ensure_ascii=False) + "\n")

    # summary (optional, handy for sanity checks)
    summary = aggregate_chair_split(per_rows_for_agg)
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    with out_summary_json.open("w", encoding="utf-8") as jf:
        json.dump(summary, jf, ensure_ascii=False, indent=2)
    print(f"[ok] {split}: wrote {out_jsonl} ; CHAIR_S={summary['chair_s']:.4f}, CHAIR_I={summary['chair_i']:.4f}")

def main():
    ap = argparse.ArgumentParser(description="Export minimal JSONL for reliability weight fitting (no early pooling).")
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default="unknown_ds")
    ap.add_argument("--model",   default="unknown_model")

    # content-token mode config (for CHAIR computation)
    ap.add_argument("--lang", choices=["de","en","zh"], default="de")
    ap.add_argument("--content-spacy-model", default=None)
    ap.add_argument("--stem-lang", default=None)
    ap.add_argument("--opencc", default="t2s")
    ap.add_argument("--zh-tokenizer", choices=["auto","spacy","jieba","bigrams"], default="jieba")
    ap.add_argument("--jieba-quiet", action="store_true")

    # optionally fill missing pred/ref from files
    ap.add_argument("--dev-preds"); ap.add_argument("--dev-refs")
    ap.add_argument("--test-preds"); ap.add_argument("--test-refs")
    ap.add_argument("--no-fill-missing", dest="fill_missing", action="store_false")
    ap.set_defaults(fill_missing=True)

    args = ap.parse_args()

    if args.jieba_quiet:
        try:
            import jieba
            jieba.setLogLevel(logging.ERROR)
        except Exception:
            pass

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # resources for CHAIR tokenization
    if args.lang == "zh":
        nlp = load_spacy(args.content_spacy_model)
        stem_func = (lambda s: s)
        opencc_mode = args.opencc
    else:
        default_spacy, default_stem = lang_defaults(args.lang)
        spacy_model = args.content_spacy_model or default_spacy
        stem_lang   = args.stem_lang or default_stem
        nlp = load_spacy(spacy_model)
        stem_func = build_stemmer(stem_lang)
        opencc_mode = None

    # DEV
    process_split(
        split="dev",
        jsonl_path=Path(args.dev_jsonl),
        preds_path=Path(args.dev_preds) if args.dev_preds else None,
        refs_path=Path(args.dev_refs) if args.dev_refs else None,
        out_jsonl=out_dir / "minimal_components_dev.jsonl",
        out_summary_json=out_dir / "chair_summary_dev.json",
        mode="content", lang=args.lang, nlp=nlp, stem_func=stem_func, opencc_mode=opencc_mode,
        dataset=args.dataset, model=args.model,
        inventory_matcher=None, count_repeats=False,
        fill_missing_from_files=args.fill_missing, zh_tokenizer=args.zh_tokenizer
    )

    # TEST
    process_split(
        split="test",
        jsonl_path=Path(args.test_jsonl),
        preds_path=Path(args.test_preds) if args.test_preds else None,
        refs_path=Path(args.test_refs) if args.test_refs else None,
        out_jsonl=out_dir / "minimal_components_test.jsonl",
        out_summary_json=out_dir / "chair_summary_test.json",
        mode="content", lang=args.lang, nlp=nlp, stem_func=stem_func, opencc_mode=opencc_mode,
        dataset=args.dataset, model=args.model,
        inventory_matcher=None, count_repeats=False,
        fill_missing_from_files=args.fill_missing, zh_tokenizer=args.zh_tokenizer
    )

    print("[done]")

if __name__ == "__main__":
    main()
