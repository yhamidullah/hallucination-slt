# Grounding or Guessing? Visual Signals for Detecting Hallucinations in Sign Language Translation

**ICLR 2026** · [Paper](https://openreview.net/) · [Authors](#citation)

> Yasser Hamidullah, Koel Dutta Chowdhury, Yusser Al Ghussin, Shakib Yazdani, Cennet Oguz, Josef van Genabith, Cristina España-Bonet  
> German Research Center for Artificial Intelligence (DFKI) · Saarland University · Barcelona Supercomputing Center

---

## Overview

Hallucination in sign language translation (SLT) arises when a model generates fluent text unsupported by the signed video — producing tokens it **guesses** from language priors rather than **grounds** in visual evidence. This is especially critical in gloss-free models, which map continuous video directly to natural language without intermediate gloss supervision.

We propose **reliability**, a token-level measure of *visual grounding usage* that quantifies how much the decoder relies on the video at each generation step. It combines:

1. **Feature-based signals** — how much decoder hidden states and cross-attention shift when the video is masked (internal reliance).
2. **Counterfactual signals** — probability advantage of the correct video over a null or mismatched video (external evidence).

These signals are fused linearly per token and pooled into sentence-level scores. Reliability predicts hallucination rates, generalizes across datasets and architectures, and decreases under visual degradation — without requiring reference translations at inference time.

```
Video ──► SLT model ──►  Token sequence
              │
              ├── Pass 1: true video      → p_vid(y_t)
              ├── Pass 2: no video        → p_0(y_t)
              └── Pass 3: mismatched video → p_mis(y_t)
                             │
                  ┌──────────▼──────────┐
                  │  reliability_utils  │  ← per-model extractor
                  │  (hidden angle,     │
                  │   attn diff,        │
                  │   logit margins)    │
                  └──────────┬──────────┘
                             │ JSONL
                  ┌──────────▼──────────┐
                  │  jsonl_to_fit.py    │  ← CHAIR labeling
                  └──────────┬──────────┘
                             │ minimal JSONL
                  ┌──────────▼──────────┐
                  │     train.py        │  ← fit fusion weights
                  └──────────┬──────────┘
                             │ weights + schema
                  ┌──────────▼──────────┐
                  │      eval.py        │  ← score new data
                  └─────────────────────┘
```

---

## Results (Table 1 — reproduced exactly)

| Setting | Model | Det AUC | Det ACC | Reg Pearson | Reg ISO | META AUC | META Pearson |
|---|---|---|---|---|---|---|---|
| PHOENIX | GF (SpaMo) | 0.918 | 0.938 | −0.623 | 0.650 | 0.940 | −0.650 |
| PHOENIX | GB (TwoStream) | 0.827 | 0.899 | −0.458 | 0.493 | 0.899 | −0.610 |
| CSL-Daily | GF (SpaMo) | 0.951 | 0.970 | −0.682 | 0.704 | 0.963 | −0.736 |
| CSL-Daily | GB (TwoStream) | 0.803 | 0.961 | −0.439 | 0.465 | 0.865 | −0.518 |

**Grounding** = best of M1/M2 (detection) or M3/M4 (regression) on reliability signals only.  
**META** = M8, combining reliability with confidence, entropy, and perplexity baselines.  
Det = detection (AUC, ACC@0.5). Reg Pearson/ISO = correlation between reliability and CHAIR.

---

## Repository Structure

```
refactored/
├── extractors/                        # Model-specific signal extractors
│   ├── spamo/
│   │   └── reliability_utils.py       # SpaMo / T5-based extractor
│   ├── two_stream/
│   │   └── reliability_utils.py       # TwoStream-SLT / mBART extractor
│   └── scripts/
│       ├── spamo/                     # SLURM batch scripts for SpaMo inference
│       └── two_stream/                # SLURM batch scripts for TwoStream inference
│
├── reliability/                       # Offline processing pipeline
│   ├── jsonl_to_fit.py                # Step 1: CHAIR labeling → minimal JSONL
│   ├── train.py                       # Step 2: fit reliability fusion weights
│   ├── eval.py                        # Step 3: score new data with trained weights
│   ├── jsonl_to_csv.py                # (Optional) full CHAIR CSV with pooled features
│   ├── score_reliability_from_json.py # (Optional) qualitative token-level scoring
│   └── sacrebleu_utils.py             # BLEU/chrF for degradation analysis
│
└── scripts/                           # Experiment orchestration
    ├── prepare_fit.sh                 # Convert raw JSONL → minimal JSONL
    ├── prepare_distor.sh              # Same, for disturbance outputs
    ├── run_normal.sh                  # Standard (same dataset, same model)
    ├── run_cross_dataset.sh           # Cross-dataset generalization
    ├── run_cross_model.sh             # Cross-model generalization
    ├── run_cross_both.sh              # Cross-both (dataset + model)
    └── eval_on_distubs.sh             # Visual degradation experiments
```

---

## Requirements

```bash
pip install -r requirements.txt
```

| Group | Packages | Required for |
|---|---|---|
| **Core** | `torch>=2.0`, `numpy>=1.24`, `scikit-learn>=1.3`, `scipy>=1.10` | Extractors, training, evaluation |
| **CHAIR labeling** | `spacy>=3.5`, `nltk>=3.8`, `jieba>=0.42`, `opencc-python-reimplemented>=0.1.7` | `jsonl_to_fit.py`, `jsonl_to_csv.py` |
| **Degradation** | `sacrebleu>=2.3` | `sacrebleu_utils.py` |

The core pipeline (`train.py`, `eval.py`, extractors) works with core packages only. CHAIR labeling and degradation deps are needed only for the corresponding scripts.

**spaCy language models** (run once):
```bash
python -m spacy download de_core_news_sm   # German — PHOENIX-2014T
python -m spacy download zh_core_web_sm    # Chinese — CSL-Daily (optional; jieba fallback used by default)
```

Python ≥ 3.10 required (`str | None` union syntax).

---

## Step-by-Step Pipeline

### Step 0 — Extract reliability components during SLT inference

The extractors hook into the SLT model's inference loop. Call `export_reliability_components` (SpaMo) or `export_reliability_components_mbart` (TwoStream) once per batch after greedy/beam decoding.

**SpaMo (T5-based)**:
```python
from extractors.spamo.reliability_utils import export_reliability_components

# inside your inference loop, after model.generate(...)
export_reliability_components(
    t5_model       = model,
    input_embeds   = video_embeds,   # [B, S, H]  encoder embeddings
    input_masks    = video_masks,    # [B, S]     encoder attention mask
    generated      = generated_ids, # [B, T]     decoded token ids
    split          = "test",
    batch_idx      = batch_idx,
    generated_strings = decoded_texts,
    reference_strings = reference_texts,
    output_dir_env    = "OUTPUT_DIR",  # set env var OUTPUT_DIR=/path/to/out
)
```

**TwoStream (mBART-based)**:
```python
from extractors.two_stream.reliability_utils import export_reliability_components_mbart

export_reliability_components_mbart(
    model          = model,
    input_embeds   = video_embeds,
    input_masks    = video_masks,
    generated_ids  = generated_ids,
    split          = "test",
    batch_idx      = batch_idx,
    out_dir        = "/path/to/outputs",
    gen_texts      = decoded_texts,
    ref_texts      = reference_texts,
)
```

Both write `reliability_components.jsonl` (one JSON object per sentence) containing:
- `hidden_sensitivity` — per-token hidden-state angle (feature-based)
- `cross_attn_usage` — per-token attention mass difference (feature-based)
- `r2_counterfactual` — per-token probability margins (counterfactual)
- `baselines` — token entropy and self-perplexity

> **Note**: The extractor runs **3 forward passes** per batch (clean, no-video, mismatched). This triples inference time relative to standard decoding. Use the SLURM sbatch scripts in `extractors/scripts/` to run on a GPU cluster.

---

### Step 1 — Label with CHAIR and produce minimal JSONL

```bash
python reliability/jsonl_to_fit.py \
    --dev-jsonl  /path/to/dev/reliability_components.jsonl \
    --test-jsonl /path/to/test/reliability_components.jsonl \
    --out-dir    data/processed/phoenix/spamo \
    --lang       de            # de | zh | en
```

For Chinese (CSL-Daily), add:
```bash
    --zh-tokenizer jieba --opencc t2s
```

Outputs per split:
- `minimal_components_{dev,test}.jsonl` — token arrays + `chair_i_sent` + `has_hallu_sent`
- `chair_summary_{dev,test}.json` — corpus-level CHAIR_S and CHAIR_I

Or use the shell script (loops over all dataset/model combinations):
```bash
ROOT=/path/to/raw_outputs OUT_ROOT=data/processed \
  DATASETS="phoenix csl" MODELS="spamo two-stream" \
  bash scripts/prepare_fit.sh
```

---

### Step 2 — Train reliability fusion weights

```bash
python reliability/train.py \
    --train-jsonl data/processed/phoenix/spamo/minimal_components_dev.jsonl \
    --val-jsonl   data/processed/phoenix/spamo/minimal_components_test.jsonl \
    --out-dir     experiments/phoenix/spamo \
    --scale       robust+standard \
    --batch-size  10000
```

This trains **four fusion heads** on 9 features (`hs_prob`, `attn_diff`, `log_margin`, `logit_margin`, `prob_margin`, `delta_clean`, `delta_mis`, `pvid_y`, `p0_y`):

| Head | Pool | Task | Output |
|---|---|---|---|
| M1 | mean | detect hallucination (logistic) | `weights_M1_mean_logistic.json` |
| M2 | tail-10% | detect hallucination (logistic) | `weights_M2_tail10_logistic.json` |
| M3 | mean | regress 1−CHAIR (linear) | `weights_M3_mean_linear.json` |
| M4 | tail-10% | regress 1−CHAIR (linear) | `weights_M4_tail10_linear.json` |

Plus **M8 META**: a RidgeCV combiner stacking M1–M4 with confidence, entropy, and perplexity baselines:
- Outputs `weights_M8_meta_lite.json` (regression) and `weights_det_M8_meta_lite.json` (detection)

Also saves scalers, imputer medians, calibration parameters, and `pools_schema.json` (feature registry for evaluation).

**Key hyperparameter**: `--batch-size 10000` treats the full dataset as one batch (effectively gradient descent), which works well given the small dataset sizes (~500–1200 sentences). This is the setting used in the paper.

---

### Step 3 — Evaluate on new data

```bash
python reliability/eval.py \
    --train-out-dir experiments/phoenix/spamo \
    --jsonl         data/processed/phoenix/spamo/minimal_components_test.jsonl \
    --out-dir       experiments/phoenix/spamo/eval_test
```

Outputs:
- `predictions_minimal_components.csv` — per-sentence scores for M1–M4, M8, and all text baselines (raw, normalized, isotonic-calibrated)
- `metrics.json` — Pearson/AUC/AP/ACC for every model and baseline

The feature names and scaler parameters are automatically loaded from `pools_schema.json` in the training directory, ensuring exact alignment.

---

## Running the Paper Experiments

All four experiment types from the paper can be reproduced with the provided scripts. Set `ROOT` to the directory containing your processed minimal JSONLs.

### Standard (same dataset, same model)
```bash
ROOT=data/processed EXP_ROOT=experiments/separate \
  bash scripts/run_normal.sh
```

### Cross-dataset generalization
```bash
ROOT=data/processed EXP_ROOT=experiments/cross-dataset \
  bash scripts/run_cross_dataset.sh
```

### Cross-model generalization
```bash
ROOT=data/processed EXP_ROOT=experiments/cross-model \
  bash scripts/run_cross_model.sh
```

### Cross-both (dataset + model)
```bash
ROOT=data/processed EXP_ROOT=experiments/cross-both \
  bash scripts/run_cross_both.sh
```

### Visual degradation
```bash
# First process disturbance outputs
ROOT=/path/to/disturbance_raw OUT_ROOT=data/disturb_processed \
  bash scripts/prepare_distor.sh

# Then train and evaluate
TRAIN_ROOT=data/processed DISTURB_ROOT=data/disturb_processed \
  EXP_ROOT=experiments/degradation \
  bash scripts/eval_on_distubs.sh
```

---

## Data Format

Each line in a minimal JSONL file is a JSON object:

```json
{
  "sid": "test-42-0",
  "split": "test",
  "predicted": "ab morgen früh schneeregen in den alpen",
  "reference": "in den alpen schneit es ab morgen früh",
  "chair_i_sent": 0.333,
  "has_hallu_sent": true,
  "reliability": {
    "hidden_sensitivity": {
      "angle": [0.21, 0.43, 0.18, ...],
      "prob":  [0.21, 0.43, 0.18, ...],
      "pools": {"mean": 0.27, "harm": 0.22, "tail10": 0.12, "ewm": 0.25, "min": 0.09}
    },
    "cross_attn_usage": {
      "scaled_with":    [0.61, 0.55, 0.48, ...],
      "scaled_without": [0.31, 0.28, 0.22, ...],
      "prob":           [0.30, 0.27, 0.26, ...],
      "pools": {"mean": 0.28, ...}
    },
    "r2_counterfactual": {
      "p_v_y":        [0.82, 0.91, 0.67, ...],
      "p0_y":         [0.41, 0.38, 0.55, ...],
      "pm_y":         [0.39, 0.44, 0.51, ...],
      "log_margin":   [0.69, 0.87, 0.20, ...],
      "logit_margin": [1.21, 2.30, 0.38, ...],
      "prob":         [0.67, 0.71, 0.55, ...],
      "pools": {"mean": 0.64, ...}
    }
  },
  "baselines": {
    "token_entropy":    {"per_token": [...], "pools": {...}, "log_base": "e"},
    "token_perplexity": {"per_token_self": [...], "pools_self": {...}}
  }
}
```

`chair_i_sent` = fraction of predicted content tokens not in the reference (instance-level CHAIR).  
`has_hallu_sent` = `chair_i_sent > 0`.

---

## Extending to a New SLT Model

To apply reliability to a new encoder–decoder SLT model:

1. **Write an extractor** following the schema of `extractors/spamo/reliability_utils.py` or `extractors/two_stream/reliability_utils.py`. The core requirement is:
   - Run **3 teacher-forced passes**: (i) clean video, (ii) zeroed encoder, (iii) batch-rolled encoder.
   - Export per-token hidden-state angles, cross-attention mass differences, and probability margins.
   - Write output to JSONL matching the schema above.

2. **Use the existing offline pipeline** (`jsonl_to_fit.py` → `train.py` → `eval.py`) unchanged.

The fusion weights trained on one architecture transfer to others (see cross-model results), so you can also skip Step 2 and reuse weights from a related model.

---

## Environment Variables (Extractor)

| Variable | Default | Description |
|---|---|---|
| `OUTPUT_DIR` | `outputs` | Directory for `reliability_components.jsonl` |
| `USE_SIGMOID` | `0` | Apply sigmoid to raw reliability scores |
| `USE_MECHANISTIC` | `0` | Use selective-head attention masking |
| `MECH_TOP_N` | `300` | Number of top heads to suppress in mechanistic mode |
| `MECH_MASK_FACTOR` | `0.0` | Scale factor for suppressed heads |

---

## CHAIR Adaptation for SLT

CHAIR was originally designed for image captioning against object inventories. Our adaptation:

- **Content-token mode** (used in the paper): extracts nouns, verbs, adjectives, numbers via spaCy POS tagging, applies Snowball stemming (German/English) or jieba segmentation (Chinese), and measures token overlap between prediction and reference.
- **Inventory mode** (optional): uses a closed gloss vocabulary list as the object inventory, matching predicted tokens against known sign entries with optional synonym expansion and lemma-based fuzzy matching.

CHAIR_i (instance-level) = hallucinated content tokens / total predicted content tokens.  
CHAIR_s (sentence-level) = fraction of sentences with at least one hallucinated token.

---

## Limitations

- **3× inference cost**: three forward passes per sentence. Suitable for offline analysis; not designed for real-time deployment.
- **Two datasets and two architectures**: PHOENIX-2014T (German) and CSL-Daily (Chinese), using SpaMo and TwoStream-SLT. Generalization to other sign languages or architectures is not guaranteed without re-calibration.
- **Reference-dependent calibration**: fusion weights require CHAIR labels derived from reference translations. Inference is reference-free, but calibration is not.
- **CHAIR scope**: operates at the content-word level. Temporal ordering errors, spatial confusions, and hallucinated function words are not captured.

---

## Citation

```bibtex
@inproceedings{hamidullah2026grounding,
  title     = {Grounding or Guessing? Visual Signals for Detecting Hallucinations in Sign Language Translation},
  author    = {Hamidullah, Yasser and Dutta Chowdhury, Koel and Al Ghussin, Yusser and Yazdani, Shakib
               and Oguz, Cennet and van Genabith, Josef and España-Bonet, Cristina},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
}
```

---

## Acknowledgements

This work was partially funded by the German Ministry for Education and Research (BMBF) through project BIGEKO (grant 16SV9093). KDC is supported by DFG SFB 1102. YG is supported by BMFTR project TRAILS (01IW24005).
