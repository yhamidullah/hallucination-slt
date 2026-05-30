#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direct CHAIR extractor with safe tokenizer (esp. Chinese), optional OpenCC,
and optional gloss-inventory mode. Writes per-row CSV (dev/test) plus
per-split CHAIR_S/CHAIR_I summaries.

Outputs per split:
  - csv_chair_feature_<split>.csv  (includes: chair_pred, chair_ref, chair_i_sent, has_hallu_sent, pred_cw/ref_cw/hal_cw, hs/attn/r2 pools)
  - chair_summary_<split>.json     (includes: chair_s, chair_i, counts)

New in this patch:
  - --zh-tokenizer {auto,spacy,jieba,bigrams} to control Chinese tokenization
  - normalize_zh_spacing(): removes spurious spaces between Han chars and inside numbers
  - Correct instance-level denominators (sum of counts, not just token list length)
  - Optional --jieba-quiet to silence jieba's banner
  - Simple tokenizer-usage counters for zh to audit which path ran
"""

import argparse, json, math, csv, sys, re, unicodedata, logging
from pathlib import Path
import numpy as np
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

def contains_han(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s or ""))

def lang_defaults(lang: str):
    lang = (lang or "de").lower()
    if lang == "zh":
        return "zh_core_web_sm", "zh"
    if lang == "en":
        return "en_core_web_sm", "en"
    return "de_core_news_sm", "de"

# ---------------------- numeric helpers ----------------------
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

def safe_get(d, keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

# ---------------------- spaCy / jieba / OpenCC ----------------------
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
    """Snowball for de/en; identity for zh/others."""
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

# change maybe_opencc to accept 'strict' and call it with args.strict_opencc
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

# ---------------------- zh spacing normalization ----------------------
_CH_PUNC = "，。,！？；：、“”‘’（）《》〈〉【】—…"
def normalize_zh_spacing(s: str) -> str:
    """Remove spaces between Han chars and inside numbers, trim around CJK punctuation."""
    if not s:
        return s
    # Remove spaces between Han chars: 他 今 年 -> 他今年
    s = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', s)
    # Remove spaces within numbers: 5 0 -> 50
    s = re.sub(r'(?<=\d)\s+(?=\d)', '', s)
    # Trim spaces around Chinese punctuation
    s = re.sub(r'\s+([%s])' % _CH_PUNC, r'\1', s)
    s = re.sub(r'([%s])\s+' % _CH_PUNC, r'\1', s)
    return s

# ---------------------- content-token mode (with zh options) ----------------------
TOK_COUNTS = {"zh_spacy": 0, "zh_jieba": 0, "zh_bigrams": 0}

def tokens_charbigram_zh(s: str):
    s = s or ""
    han = [ch for ch in s if re.match(r"[\u4e00-\u9fff]", ch)]
    bigrams = [han[i]+han[i+1] for i in range(len(han)-1)] if len(han) >= 2 else (["<SHORT>"] if len(han)==1 else [])
    ascii_words = re.findall(r"[A-Za-z0-9]+", s)
    return bigrams + ascii_words

def tokens_jieba_plain(text: str):
    try:
        import jieba
        return [w for w in jieba.lcut(text) if w and w not in ZH_STOP]
    except Exception:
        return tokens_charbigram_zh(text)

def extract_content_tokens_zh_auto(text: str):
    """auto: spaCy zh -> jieba -> bigrams (with stopword filtering)."""
    if not contains_han(text):
        return []
    # Try spaCy zh
    try:
        import spacy
    except Exception:
        spacy = None
    nlp = None
    if spacy is not None:
        try:
            # Use a preloaded model if caller passed one; otherwise try default
            nlp = None  # we will rely on caller-provided nlp in extract_content_stems; here just fallback path
        except Exception:
            nlp = None
    # This auto helper is used only as a fallback; real spaCy path handled in extract_content_stems
    # so go straight to jieba here.
    try:
        import jieba.posseg as pseg
        toks = list(pseg.cut(text))
        KEEP = {"N", "NR", "NS", "NT", "NZ", "V", "VD", "VN", "A", "AD", "M"}
        kept = [x.word for x in toks if x and x.flag and x.flag.upper() in KEEP and x.word not in ZH_STOP]
        if kept:
            TOK_COUNTS["zh_jieba"] += 1
            return kept
    except Exception:
        pass
    # jieba plain
    kept = tokens_jieba_plain(text)
    if kept:
        TOK_COUNTS["zh_jieba"] += 1
        return kept
    # fallback
    TOK_COUNTS["zh_bigrams"] += 1
    return tokens_charbigram_zh(text)

def extract_content_stems(text: str, nlp, stem_func, lang: str, opencc_mode: str|None, zh_tokenizer: str):
    """Language-aware content tokens with options for zh tokenization."""
    if not isinstance(text, str) or not text.strip():
        return []
    lang = (lang or "de").lower()

    if lang == "zh":
        # optional OpenCC normalization first
        text = maybe_opencc(text, opencc_mode)
        # normalize spacing peculiarities (e.g., "他 今 年", "5 0")
        text = normalize_zh_spacing(text)

    if lang == "zh":
        zt = (zh_tokenizer or "auto").lower()
        if zt == "spacy":
            if nlp is None:
                # fallback to jieba if spaCy not available
                toks = tokens_jieba_plain(text)
                TOK_COUNTS["zh_jieba"] += 1
                return toks if toks else tokens_charbigram_zh(text)
            out = []
            for tok in nlp(text):
                if tok.is_space or tok.is_punct:
                    continue
                if tok.pos_ not in ALLOWED_POS:
                    continue
                base = (tok.lemma_ or tok.text).strip()
                if base and base not in ZH_STOP:
                    out.append(base)
            if len(out) <= 1 and contains_han(text):
                # safety net even if spacy chosen
                toks = tokens_jieba_plain(text)
                if toks:
                    TOK_COUNTS["zh_jieba"] += 1
                    return toks
                TOK_COUNTS["zh_bigrams"] += 1
                return tokens_charbigram_zh(text)
            TOK_COUNTS["zh_spacy"] += 1
            return out

        if zt == "jieba":
            toks = tokens_jieba_plain(text)
            TOK_COUNTS["zh_jieba"] += 1
            return toks if toks else tokens_charbigram_zh(text)

        if zt == "bigrams":
            TOK_COUNTS["zh_bigrams"] += 1
            return tokens_charbigram_zh(text)

        # auto
        # If we have spaCy nlp, try it first; else go to jieba auto helper.
        if nlp is not None:
            out = []
            for tok in nlp(text):
                if tok.is_space or tok.is_punct:
                    continue
                if tok.pos_ not in ALLOWED_POS:
                    continue
                base = (tok.lemma_ or tok.text).strip()
                if base and base not in ZH_STOP:
                    out.append(base)
            if len(out) > 1:
                TOK_COUNTS["zh_spacy"] += 1
                return out
        # fallback to jieba → bigrams
        return extract_content_tokens_zh_auto(text)

    # Non-zh path
    if nlp is not None:
        out = []
        for tok in nlp(text):
            if tok.is_space or tok.is_punct:
                continue
            if tok.pos_ not in ALLOWED_POS:
                continue
            base = (tok.lemma_ if tok.lemma_ else tok.text).lower()
            if base in DE_EN_STOP:
                continue
            out.append(stem_func(base))
        return out

    toks = re.findall(r"[\w\-]+", (text or "").lower())
    kept = [t for t in toks if t not in DE_EN_STOP and len(t) > 2]
    return [stem_func(t) for t in kept]

def chair_counts_from_tokens(pred_tokens, ref_tokens):
    """
    Return (num_hallu, denom_pred, denom_ref, pred_list, ref_list, hallu_types_sorted).

    Instance-level CHAIR uses multiplicity: denominator should be total predicted token instances.
    """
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
    # For output columns we keep the token lists in order-of-appearance (not multiset)
    return num_hallu, denom_pred, denom_ref, list(pred_tokens), list(ref_tokens), hallu_types

# ---------------------- inventory mode ----------------------
def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.upper()
    s = re.sub(r"[^\w\-\+\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

class InventoryMatcher:
    def __init__(self, inventory_path: str|None, synonyms_path: str|None, spacy_model: str|None, allow_ambiguous: bool, refs_lines=None):
        self.nlp = load_spacy(spacy_model) if spacy_model else None
        self.allow_ambiguous = allow_ambiguous
        self._lemma_cache = {}
        self.inventory: set[str] = self._load_inventory(inventory_path, refs_lines=refs_lines)
        self.alias2canon: dict[str,str] = self._load_synonyms(synonyms_path, self.inventory)
        self.inv_by_lemma: dict[str,set[str]] = {}
        self.alias2canon_expanded: dict[str,str] = {}
        if self.nlp is not None:
            self.inv_by_lemma, self.alias2canon_expanded = self._build_lemma_indexes()

    def _load_inventory(self, path: str|None, refs_lines=None) -> set[str]:
        if path:
            with open(path, "r", encoding="utf-8") as f:
                return {norm_text(line) for line in f if line.strip()}
        inv = set()
        if refs_lines:
            for line in refs_lines:
                for ref in line.split("||"):
                    inv.update(norm_text(ref).split())
        return inv

    def _load_synonyms(self, path: str|None, inventory: set[str]) -> dict:
        if not path:
            return {}
        alias2canon = {}
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.rstrip("\n")
                if not raw.strip() or "\t" not in raw:
                    continue
                alias, canon = raw.split("\t", 1)
                alias = norm_text(alias); canon = norm_text(canon)
                if canon in inventory:
                    alias2canon[alias] = canon
        return alias2canon

    def _spacy_lemma_upper(self, t: str) -> str|None:
        if self.nlp is None:
            return None
        core = t.replace("-", "").replace("_", "")
        if not core.isalpha() or len(core) < 4:
            return None
        doc = self.nlp(t.lower())
        if not doc or not doc[0].lemma_:
            return None
        return norm_text(doc[0].lemma_.upper())

    def _build_lemma_indexes(self):
        inv_map = defaultdict(set)
        for g in self.inventory:
            lem = self._spacy_lemma_upper(g)
            if lem:
                inv_map[lem].add(g)
        inv_by_lemma = dict(inv_map)
        exp = dict(self.alias2canon)
        for alias, canon in self.alias2canon.items():
            lem = self._spacy_lemma_upper(alias)
            if lem:
                exp[lem] = canon
        return inv_by_lemma, exp

    def _tok(self, s: str) -> list[str]:
        return norm_text(s).split()

    def extract_objects(self, text: str, count_repeats: bool):
        mapped = []
        for t in self._tok(text):
            if t in self.alias2canon:
                mapped.append(self.alias2canon[t])
            elif t in self.inventory:
                mapped.append(t)
            else:
                lem = self._spacy_lemma_upper(t)
                if lem:
                    if lem in self.alias2canon_expanded:
                        mapped.append(self.alias2canon_expanded[lem])
                    elif lem in self.alias2canon:
                        mapped.append(self.alias2canon[lem])
                    elif lem in self.inv_by_lemma:
                        cand = sorted(self.inv_by_lemma[lem])[0] if not self.allow_ambiguous else next(iter(self.inv_by_lemma[lem]))
                        mapped.append(cand)
                    elif lem in self.inventory:
                        mapped.append(lem)
        return Counter(mapped) if count_repeats else set(mapped)

    def union_of_refs(self, refs_joined: str, count_repeats: bool):
        if count_repeats:
            seen = Counter()
            for part in refs_joined.split("||"):
                r = self.extract_objects(part, count_repeats=True)
                for k in r.keys():
                    seen[k] = 1
            return seen
        out = set()
        for part in refs_joined.split("||"):
            out |= self.extract_objects(part, count_repeats=False)
        return out

# ---------------------- CHAIR aggregators ----------------------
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

# ---------------------- schema normalization & pools ----------------------
def first_present(d, keys, default=None):
    for k in keys:
        if isinstance(k, (list, tuple)):
            v = safe_get(d, k, default=None)
        else:
            v = d.get(k) if isinstance(d, dict) else None
        if v is not None:
            return v
    return default

def normalize_row(row):
    sid = first_present(row, ["sid", "id", "sample_id", "example_id", "name", ["meta","sid"]], default="")
    pred = first_present(row, ["generated_text", "prediction", "pred", "hypothesis", "hyp", ["texts","pred"], ["output","text"]], default="")
    ref  = first_present(row, ["reference_text", "reference", "ref", "target", "gold", ["texts","ref"], ["label","text"]], default="")
    hs = first_present(row, ["hidden_sensitivity", "hidden", "hs", ["reliability","hidden_sensitivity"]], default={})
    hs_dict = {"prob": hs} if isinstance(hs, list) else (hs if isinstance(hs, dict) else {})
    attn = first_present(row, ["cross_attn_usage", "cross_attention", "attn_usage", "attn", ["reliability","cross_attn_usage"]], default={})
    attn_dict = {"prob": attn} if isinstance(attn, list) else (attn if isinstance(attn, dict) else {})
    r2 = first_present(row, ["r2_counterfactual", "r2", "counterfactual", "cf", ["reliability","r2_counterfactual"]], default={})
    r2 = r2 if isinstance(r2, dict) else {}
    return sid, pred, ref, hs_dict, attn_dict, r2

def pools_from_hs(hs_dict):
    seq = first_present(hs_dict, ["prob", "angle"], default=[])
    if isinstance(seq, dict):
        seq = first_present(seq, ["values", "data"], default=[])
    return {f"hs_{k}": v for k, v in pool_vec(_flatten(seq)).items()}

def pools_from_attn(attn_dict):
    prob = first_present(attn_dict, ["prob"], default=[])
    with_seq = first_present(attn_dict, ["scaled_with", "with"], default=[])
    without_seq = first_present(attn_dict, ["scaled_without", "without"], default=[])
    pools = {f"attn_{k}": v for k, v in pool_vec(_flatten(prob)).items()}
    diff = []
    with_f = _flatten(with_seq); without_f = _flatten(without_seq)
    T = min(len(with_f), len(without_f))
    for i in range(T):
        if with_f[i] is not None and without_f[i] is not None:
            diff.append(with_f[i] - without_f[i])
    pools.update({f"attn_diff_{k}": v for k, v in pool_vec(diff).items()})
    return pools

def pools_from_r2(r2):
    out = {}
    for key, prefix in [("prob","r2prob"), ("log_margin","r2logm"), ("logit_margin","r2logitm")]:
        seq = first_present(r2, [key, [key,"values"]], default=[])
        out.update({f"{prefix}_{k}": v for k, v in pool_vec(_flatten(seq)).items()})
    pvy = first_present(r2, ["p_v_y", ["pvy","values"]], default=[])
    p0y = first_present(r2, ["p0_y",  ["p0y","values"]], default=[])
    pmy = first_present(r2, ["pm_y",  ["pmy","values"]], default=[])
    pvy, p0y, pmy = _flatten(pvy), _flatten(p0y), _flatten(pmy)
    T = min(len(pvy), len(p0y), len(pmy))
    delta_clean = [(pvy[i] if pvy[i] is not None else 0.0) - (p0y[i] if p0y[i] is not None else 0.0) for i in range(T)]
    delta_mis   = [(pvy[i] if pvy[i] is not None else 0.0) - (pmy[i] if pmy[i] is not None else 0.0) for i in range(T)]
    out.update({f"delta_clean_{k}": v for k, v in pool_vec(delta_clean).items()})
    out.update({f"delta_mis_{k}":   v for k, v in pool_vec(delta_mis).items()})
    return out


def pools_from_baselines(baselines):
    """
    Pools for baselines.token_entropy.per_token and
    baselines.token_perplexity.per_token_self

    Output keys:
      - ent_mean, ent_harm, ent_tail10, ent_ewm, ent_min
      - pplself_mean, pplself_harm, pplself_tail10, pplself_ewm, pplself_min
      - (optional) entropy_log_base
    """
    out = {}
    if not isinstance(baselines, dict):
        return out

    # ---- token_entropy ----
    te = first_present(baselines, ["token_entropy"], default={})
    if isinstance(te, dict):
        ent_seq = first_present(te, ["per_token", ["per_token", "values"]], default=[])
        ent_pools = pool_vec(_flatten(ent_seq))
        out.update({f"ent_{k}": v for k, v in ent_pools.items()})
        log_base = te.get("log_base", None)
        if log_base is not None:
            # keep as-is (string like "e" or a number); CSV will hold it verbatim
            out["entropy_log_base"] = log_base

    # ---- token_perplexity ----
    tp = first_present(baselines, ["token_perplexity"], default={})
    if isinstance(tp, dict):
        ppl_self = first_present(tp, ["per_token_self", ["per_token_self", "values"]], default=[])
        ppl_pools = pool_vec(_flatten(ppl_self))
        out.update({f"pplself_{k}": v for k, v in ppl_pools.items()})

    return out
# ---------------------- IO helpers ----------------------
def read_lines_if_exists(path: Path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return [ln.rstrip("\n") for ln in f]
    except FileNotFoundError:
        return None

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

# ---------------------- core processing ----------------------
def process_split(split, jsonl_path: Path, preds_path: Path, refs_path: Path,
                  out_csv: Path, out_summary_json: Path,
                  mode: str, lang: str, nlp, stem_func, opencc_mode: str|None,
                  dataset: str, model: str,
                  inventory_matcher: InventoryMatcher|None,
                  count_repeats: bool,
                  fill_missing_from_files: bool = True,
                  zh_tokenizer: str = "auto"):
    json_rows = read_jsonl(jsonl_path)
    preds_lines = read_lines_if_exists(preds_path) if preds_path else None
    refs_lines  = read_lines_if_exists(refs_path)  if refs_path  else None

    per_rows_for_agg = []
    rows_out = []

    for i, row in enumerate(json_rows):
        sid, pred, ref, hs_dict, attn_dict, r2 = normalize_row(row)
        # NEW: baselines (token entropy/perplexity)
        baselines = first_present(row, ["baselines", ["baselines", "reliability"]], default={})
        if not isinstance(baselines, dict):
            baselines = {}
        # fill missing from files (line-aligned)
        if fill_missing_from_files:
            if (not pred) and preds_lines is not None and i < len(preds_lines):
                pred = preds_lines[i]
            if (not ref) and refs_lines is not None and i < len(refs_lines):
                ref = refs_lines[i]

        # --- CHAIR per sentence ---
        if mode == "inventory" and inventory_matcher is not None:
            pred_objs = inventory_matcher.extract_objects(pred or "", count_repeats=count_repeats)
            ref_objs  = inventory_matcher.union_of_refs(ref or "", count_repeats=count_repeats)
            if count_repeats:
                halluc_types = {k for k, v in pred_objs.items() if ref_objs.get(k, 0) == 0}
                num_hallu = sum(pred_objs[k] for k in halluc_types)
                denom_pred = max(sum(pred_objs.values()), 1)
                denom_ref  = max(sum(ref_objs.values()), 1)
                pred_list = sorted(list(pred_objs.keys()))
                ref_list  = sorted(list(ref_objs.keys()))
            else:
                halluc_types = set(pred_objs) - set(ref_objs)
                num_hallu = len(halluc_types)
                denom_pred = max(len(pred_objs), 1)
                denom_ref  = max(len(ref_objs), 1)
                pred_list = sorted(list(pred_objs))
                ref_list  = sorted(list(ref_objs))
            chair_pred = num_hallu / denom_pred
            chair_ref  = num_hallu / denom_ref
            chair_i_sent = chair_pred
            has_hallu = int(bool(halluc_types))
            hal_list = sorted(list(halluc_types))
            mentioned_total = denom_pred
            hallucinated_total = num_hallu

        else:
            pred_tok = extract_content_stems(pred or "", nlp, stem_func, lang, opencc_mode, zh_tokenizer)
            ref_tok  = extract_content_stems(ref or "",  nlp, stem_func, lang, opencc_mode, zh_tokenizer)
            num_hallu, denom_pred, denom_ref, pred_list, ref_list, hallu_types = chair_counts_from_tokens(pred_tok, ref_tok)
            chair_pred = num_hallu / denom_pred
            chair_ref  = num_hallu / denom_ref
            chair_i_sent = chair_pred
            has_hallu = int(bool(hallu_types))
            hal_list = hallu_types
            mentioned_total = denom_pred
            hallucinated_total = num_hallu

        per_rows_for_agg.append({
            "chair_i_sent": chair_i_sent,
            "has_hallu_sent": bool(has_hallu),
            "mentioned_total": mentioned_total,
            "hallucinated_total": hallucinated_total,
        })

        out_row = {
            "dataset": dataset, "model": model, "split": split,
            "sid": sid, "predicted": pred or "", "reference": ref or "",
            "chair_pred": chair_pred, "chair_ref": chair_ref,
            "chair_i_sent": chair_i_sent, "has_hallu_sent": has_hallu,
            "pred_cw": "|".join(pred_list), "ref_cw": "|".join(ref_list), "hal_cw": "|".join(hal_list),
        }
        out_row.update(pools_from_hs(hs_dict))
        out_row.update(pools_from_attn(attn_dict))
        out_row.update(pools_from_r2(r2))
        # NEW: baselines pools
        out_row.update(pools_from_baselines(baselines))
        rows_out.append(out_row)

    # write CSV
    if rows_out:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as wf:
            writer = csv.DictWriter(wf, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"[ok] {split}: wrote {len(rows_out)} rows -> {out_csv}")

    # write summary
    summary = aggregate_chair_split(per_rows_for_agg)
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    with out_summary_json.open("w", encoding="utf-8") as jf:
        json.dump(summary, jf, ensure_ascii=False, indent=2)
    print(f"[ok] {split}: CHAIR_S={summary['chair_s']:.4f}, CHAIR_I={summary['chair_i']:.4f} -> {out_summary_json}")

    # report zh tokenizer usage (if relevant)
    if (lang or "").lower() == "zh":
        print(f"[info] zh tokenizer usage: {TOK_COUNTS}")

# ---------------------- main ----------------------
def main():
    ap = argparse.ArgumentParser(description="Direct CHAIR with safe tokenizer (zh), OpenCC, and optional inventory mode.")
    ap.add_argument("--dev-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--dataset", default="unknown_ds")
    ap.add_argument("--model",   default="unknown_model")

    # content-token mode
    ap.add_argument("--lang", choices=["de","en","zh"], default="de", help="Used when --inventory is NOT provided.")
    ap.add_argument("--content-spacy-model", default=None, help="Override spaCy model in content mode.")
    ap.add_argument("--stem-lang", default=None, help="Override stemmer language in content mode (de/en/zh).")
    ap.add_argument("--opencc", default="t2s", help="OpenCC mode for zh (e.g., 's2t' or 't2s').")
    ap.add_argument("--zh-tokenizer", choices=["auto","spacy","jieba","bigrams"], default="jieba",
                    help="Chinese tokenization strategy. auto=spacy→jieba→bigrams fallback.")

    ap.add_argument("--jieba-quiet", action="store_true", help="Silence jieba banner/logging.")

    # inventory mode
    ap.add_argument("--inventory", help="Enable inventory mode by providing a glossary file.")
    ap.add_argument("--synonyms",  help="TSV alias<TAB>canonical.")
    ap.add_argument("--count-repeats", action="store_true", help="In inventory mode: use multiset CHAIR-I.")
    ap.add_argument("--spacy-model", default=None, help="spaCy model for lemma expansion in inventory mode.")
    ap.add_argument("--lemma-ambiguous", action="store_true", help="Allow ambiguous lemma→inventory mapping.")

    # fill missing
    ap.add_argument("--dev-preds"); ap.add_argument("--dev-refs")
    ap.add_argument("--test-preds"); ap.add_argument("--test-refs")
    ap.add_argument("--no-fill-missing", dest="fill_missing", action="store_false",
                    help="Disable filling missing predicted/reference from preds.txt/refs.txt (enabled by default).")
    ap.set_defaults(fill_missing=True)

    args = ap.parse_args()

    # Optional: silence jieba logs
    if args.jieba_quiet:
        try:
            import jieba
            jieba.setLogLevel(logging.ERROR)
        except Exception:
            pass

    out_dir = Path(args.out_dir)
    dev_out_csv  = out_dir / "csv_chair_feature_dev.csv"
    test_out_csv = out_dir / "csv_chair_feature_test.csv"
    dev_summary_json  = out_dir / "chair_summary_dev.json"
    test_summary_json = out_dir / "chair_summary_test.json"

    # mode selection
    mode = "inventory" if args.inventory else "content"

    # resources
    if mode == "inventory":
        inventory_matcher = InventoryMatcher(
            inventory_path=args.inventory,
            synonyms_path=args.synonyms,
            spacy_model=args.spacy_model,
            allow_ambiguous=args.lemma_ambiguous,
            refs_lines=None
        )
        nlp = None; stem_func = (lambda s: s); opencc_mode = None
    else:
        default_spacy, default_stem = lang_defaults(args.lang)
        spacy_model = args.content_spacy_model or default_spacy
        stem_lang   = args.stem_lang or default_stem
        nlp = load_spacy(spacy_model)
        stem_func = build_stemmer(stem_lang)
        opencc_mode = args.opencc  # FIX: do not set to True; must be str or None
        inventory_matcher = None

    # run
    process_split(
        split="dev",
        jsonl_path=Path(args.dev_jsonl),
        preds_path=Path(args.dev_preds) if args.dev_preds else None,
        refs_path=Path(args.dev_refs) if args.dev_refs else None,
        out_csv=dev_out_csv, out_summary_json=dev_summary_json,
        mode=mode, lang=args.lang, nlp=nlp, stem_func=stem_func, opencc_mode=opencc_mode,
        dataset=args.dataset, model=args.model,
        inventory_matcher=inventory_matcher,
        count_repeats=args.count_repeats,
        fill_missing_from_files=args.fill_missing,
        zh_tokenizer=args.zh_tokenizer
    )

    process_split(
        split="test",
        jsonl_path=Path(args.test_jsonl),
        preds_path=Path(args.test_preds) if args.test_preds else None,
        refs_path=Path(args.test_refs) if args.test_refs else None,
        out_csv=test_out_csv, out_summary_json=test_summary_json,
        mode=mode, lang=args.lang, nlp=nlp, stem_func=stem_func, opencc_mode=opencc_mode,
        dataset=args.dataset, model=args.model,
        inventory_matcher=inventory_matcher,
        count_repeats=args.count_repeats,
        fill_missing_from_files=args.fill_missing,
        zh_tokenizer=args.zh_tokenizer
    )

    print("[done]")

if __name__ == "__main__":
    main()
