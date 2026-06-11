# Op-Ed Prediction Extractor & Grader
### University of Florida — Journalism & AI Research

A two-stage NLP pipeline that (1) detects verifiable prediction sentences in op-ed articles using a fine-tuned DeBERTa ensemble, then (2) enriches each prediction with deadline estimates, falsifiability conditions, attribution, and retrospective grading via a multi-LLM pipeline.

**Live demo:** [Abhiram9491/NewsPrediction](https://huggingface.co/spaces/Abhiram9491/NewsPrediction)  
**Hosted models:** [Abhiram9491](https://huggingface.co/Abhiram9491) on HF Hub

---

## Table of Contents

1. [Research Motivation](#1-research-motivation)
2. [Dataset](#2-dataset)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Stage 1 — BERT Prediction Detector](#4-stage-1--bert-prediction-detector)
5. [Stage 2 — LLM Enrichment](#5-stage-2--llm-enrichment)
6. [Deployment](#6-deployment)
7. [Results](#7-results)
8. [Issues & Bugs Encountered](#8-issues--bugs-encountered)
9. [Bottlenecks](#9-bottlenecks)
10. [Next Steps](#10-next-steps)
11. [Quickstart](#11-quickstart)
12. [Repo Layout](#12-repo-layout)

---

## 1. Research Motivation

News op-ed articles routinely contain predictions about political, economic, and social outcomes — yet these claims are rarely systematically tracked or graded. This project aims to automate that tracking loop:

1. **Detect** prediction sentences in op-eds at the sentence level using a fine-tuned transformer.
2. **Operationalize** each prediction into a binary falsifiable claim with a concrete deadline.
3. **Attribute** the claim to its source (article author vs. a quoted expert or official).
4. **Grade** past predictions automatically once their deadline has passed.

The long-term research goal is to build an accountability layer for opinion journalism: which publications make the most predictions? Which predictions pan out? Which sources are most accurate?

---

## 2. Dataset

| Property | Value |
|---|---|
| Raw rows | ~3,800 sentence–context pairs |
| After cleaning | ~2,800 rows |
| Positives (predictions) | ~490 (~17.5%) |
| Negatives (non-predictions) | ~2,310 (~82.5%) |
| Class ratio | ~1 : 4.7 |
| Outlets covered | Breitbart, NYT, WSJ, DailyKos, Townhall |
| Label source | Human annotators via Qualtrics majority vote |
| Pending grading | ~492 sentences (deadline not yet reached) |

**Input format:** Each row is a `(text, context)` pair where `text` is a single sentence and `context` is the surrounding paragraph. Labels are binary: `1` = verifiable prediction, `0` = regular text.

**Outlet distribution:** Sentences were drawn from five ideologically diverse outlets to avoid outlet-specific linguistic pattern overfitting.

**Augmented training set:** `data/train_augmented.csv` adds ~1,500 synthetic positives generated via back-translation (EN→DE→EN, EN→FR→EN) and contextual word embedding substitution (BERT, aug_p=0.15 and 0.25), bringing the effective ratio closer to 1:2.5.

---

## 3. Pipeline Architecture

```
Raw CSV (BERT_Master_Training_Data.csv)
  │
  ▼ step1_clean.py
  │  • Drop texts < 25 chars (sentence-splitter garbage)
  │  • Drop boilerplate / bylines (regex: Twitter handles, reporter credits)
  │  • Drop near-empty context (< 20 chars)
  │  • Deduplicate (text, context) pairs
  │  • Clip overlong positives to gold-span boundaries
  │  • Add inferred `source` column (outlet)
  ▼
data/cleaned.csv  (~2,800 rows)
  │
  ▼ step2_split.py
  │  • Split by article_id (whole articles go to one split — no leakage)
  │  • Stratify by outlet so every split has all publication types
  │  • Assert zero sentence-level leakage before saving
  ▼
data/train.csv / val.csv / test.csv
  │
  ▼ step2b_augment.py  (optional)
  │  • 5 augmentation passes per positive: back-translation ×2, BERT contextual ×2, EDA synonym
  ▼
data/train_augmented.csv
  │
  ▼ step3_train.py
  │  • Base model: microsoft/deberta-v3-small
  │  • Input: [CLS] sentence [SEP] context [SEP] (max 128 tokens)
  │  • Loss: weighted CrossEntropy + label smoothing 0.10
  │  • Negative downsampling each epoch: cap negatives at 2× positives
  │  • LR: 8e-6 (backbone) / 2e-5 (classifier head)
  │  • Gradient accumulation: 8 steps (effective batch = 16)
  │  • Gradient clipping: 1.0
  │  • Early stopping: patience=5 on val F1
  │  • Saves two checkpoints: best_val_loss, best_val_f1
  │  • Threshold tuning on val set (β=2, recall-biased)
  ▼
models/best_checkpoint_bestf1/   ←  used in ensemble
models/best_checkpoint_bestloss/
  │
  ▼ step4_inference.py  (batch or interactive)
  ▼
  predictions.csv
  │
  ▼ step5_error_analysis.py
  ▼
error_analysis/errors.csv   (FP/FN breakdown by outlet)
```

**Deployment pipeline** (in `deploy/`):

```
Article text (pasted by user)
  │
  ▼ predictor.py  →  3-model DeBERTa ensemble
  │  • Sentence splitting (regex on .!? boundaries)
  │  • Sentence-pair encoding (sentence + prev+next context)
  │  • Probability averaging across 3 models
  │  • Semantic context via chunker.py (nomic-embed-text-v1.5)
  │  • Threshold = 0.20 (recall-optimised)
  ▼
Prediction sentences + BERT confidence scores
  │
  ▼ llm_pipeline.py  →  GPT-5 / Gemini 2.5 Pro
  │  • deadline_estimate + deadline_confidence (1-5)
  │  • verifiability_score + certainty_score (1-5)
  │  • falsifiable_event  (binary TRUE/FALSE restatement)
  │  • success_condition  (measurable threshold for TRUE)
  │  • failure_condition  (measurable threshold for FALSE)
  │  • attributed_to      (source: author or named third party)
  │  • Retrospective grading if deadline has passed
  │  • Cross-verification: Claude Sonnet + Gemini 2.5 Pro
  ▼
Gradio table + Excel download
```

---

## 4. Stage 1 — BERT Prediction Detector

### Model choice

Started with `bert-base-uncased`. Switched to `microsoft/deberta-v3-small` after observing that DeBERTa's disentangled attention mechanism handled the subtle linguistic cues of prediction language (modal verbs, hedging markers, future tense constructions) significantly better.

### Key training decisions

| Decision | Rationale |
|---|---|
| Sentence-pair input | Context reduces ambiguity — "it will happen" is not a prediction without subject |
| Weighted CrossEntropy | Handles 1:4.7 imbalance without discarding negatives |
| Negative downsampling per epoch | Prevents the model from seeing the full imbalance every epoch; re-samples each epoch for diversity |
| Label smoothing = 0.10 | Reduces overconfidence on training labels that may have annotator disagreement |
| β=2 threshold tuning | Recall-biased: missing a real prediction is worse than including a borderline one |
| Threshold = 0.20 | Val-tuned; much lower than the default 0.50 — reflects the recall bias |
| 3-model ensemble | Three independently checkpointed models vote by probability averaging, reducing variance |
| Gradient checkpointing | Enabled to fit DeBERTa on Windows GPU with limited VRAM |
| pytorch_model.bin (not safetensors) | Safetensors caused `MemoryError` on Windows during save; streaming to .bin avoids the in-memory copy |

### Augmentation strategy (`step2b_augment.py`)

Five synthetic passes per positive example:
1. Back-translation EN→DE→EN via Helsinki-NLP MarianMT
2. Back-translation EN→FR→EN via Helsinki-NLP MarianMT
3. BERT contextual word embedding substitution (aug_p=0.15)
4. EDA synonym replacement via WordNet (aug_p=0.15); random deletion and swap **intentionally excluded** — they break "will / going to" prediction markers
5. BERT contextual substitution, more aggressive (aug_p=0.25)

---

## 5. Stage 2 — LLM Enrichment

Each BERT-confirmed prediction is sent to a single LLM call (GPT-5 primary, Gemini 2.5 Pro alternative) that returns:

| Field | Description |
|---|---|
| `deadline_estimate` | Concrete `YYYY-MM-DD` by which the prediction can be graded |
| `deadline_confidence` | 1–5 scale (5 = explicit date in text) |
| `verifiability_score` | 1–5 (5 = specific measurable outcome) |
| `certainty_score` | 1–5 (5 = "will definitely", 1 = "might") |
| `falsifiable_event` | Binary, time-bound restatement with no hedging |
| `success_condition` | Measurable threshold for TRUE outcome |
| `failure_condition` | Measurable threshold for FALSE outcome |
| `attributed_to` | Named source if quoted third party, otherwise "Article Author" |

If the deadline has already passed, grading runs automatically via GPT-5, then cross-verified in parallel by Claude Sonnet and Gemini 2.5 Pro.

### Semantic context (`deploy/chunker.py`)

To give the LLM useful article context for each prediction (not just adjacent sentences), we embed all sentences using `nomic-embed-text-v1.5` and segment the article into topically coherent chunks using cosine-similarity breakpoints. Each prediction is mapped to its chunk as context.

**Fallback chain:**
1. Nomic embedding-based chunking (primary)
2. Paragraph window ±2 (if API fails)
3. Sliding window of 5 sentences (if no paragraph breaks)

---

## 6. Deployment

**Platform:** Hugging Face Spaces (Gradio, `sdk_version: 5.50.0`, `python_version: 3.11`)  
**Space:** [Abhiram9491/NewsPrediction](https://huggingface.co/spaces/Abhiram9491/NewsPrediction)  
**LLM gateway:** UF AI Gateway (`https://api.ai.it.ufl.edu`) — requires `navigator_api` secret  
**Models hosted on HF Hub:**
- `Abhiram9491/prediction-bert-freeze3-bestloss`
- `Abhiram9491/prediction-bert-freeze3-bestf1`
- `Abhiram9491/prediction-bert-bestf10.76`

**UI flow:**
1. User pastes op-ed text
2. BERT ensemble runs instantly → highlighted article + confidence metrics appear
3. LLM enrichment runs in parallel (up to 8 workers) → predictions table + Excel download

---

## 7. Results

### BERT ensemble — held-out test set

| Metric | Value |
|---|---|
| F1 (positive class) | **0.7222** |
| Recall | **0.857** |
| Precision | 0.532 |
| Decision threshold | 0.20 (β=2 tuned on val) |
| Accuracy | ~88% (misleading — dominated by easy negatives) |

### Validation F1 progression across experiments

| Experiment | Val F1 |
|---|---|
| bert-base-uncased baseline | ~0.65 |
| DeBERTa-v3-small, default | ~0.71 |
| + freeze 3 layers, augmented | 0.7500 |
| + LLRD + focal loss variant | 0.7692 |
| + freeze 3, best checkpoint (ensemble) | **0.7826** |

The ensemble of three independently trained checkpoints (best-loss + best-F1 + the 0.76 F1 variant) achieved the best overall test performance.

### Error analysis (`error_analysis/errors.csv`)

The most common failure modes:

| Error type | Outlet pattern | Root cause |
|---|---|---|
| False negative | Breitbart | Prediction buried in reported speech ("Trump said X will happen") — surface form looks like news, not opinion |
| False negative | All outlets | Soft hedging ("could eventually lead to") — not a strong enough signal |
| False positive | DailyKos, Townhall | Strong rhetorical language that sounds predictive but is editorial opinion |
| False positive | All | First-person future ("we will see" / "I expect") — structural prediction markers without verifiable content |

---

## 8. Issues & Bugs Encountered

### 8.1 Context bug in deployment (fixed)

**Symptom:** The "Context" column in the predictions table showed the same text (the article's first paragraph) for every prediction.

**Root cause:** `chunker.py::_find_breakpoints` used an absolute cosine-similarity threshold of 0.5. For a focused op-ed where all consecutive sentence pairs have similarity > 0.5 (common for single-topic articles), the function returned zero breakpoints. All sentences collapsed into one giant chunk. That chunk was then truncated to `max_context_chars=1500`, always yielding the first 1,500 characters.

**Fix:** Replaced the fixed threshold with an adaptive percentile approach:
```python
sims = np.array([cosine_sim(e[i], e[i+1]) for i in range(n-1)])
adaptive = float(np.percentile(sims, 25))         # always break at bottom 25%
effective_threshold = max(fixed_threshold, adaptive)
```
This guarantees roughly 25% of sentence transitions are treated as chunk boundaries even in topically uniform articles.

### 8.2 Memory error saving model on Windows

**Symptom:** `MemoryError` when saving DeBERTa with `model.save_pretrained()` (default safetensors path).

**Root cause:** The safetensors serialization library creates an in-memory byte copy of the full model before writing to disk. On a GPU machine with limited system RAM this exceeds available memory.

**Fix:** Save as `pytorch_model.bin` using `torch.save(model.state_dict(), path)` which streams directly to disk:
```python
model.to("cpu")
torch.save(model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
model.config.save_pretrained(ckpt_dir)
tokenizer.save_pretrained(ckpt_dir)
```

### 8.3 NaN gradients during training

**Symptom:** `loss.item()` returned `nan` on certain batches after switching to DeBERTa.

**Root cause:** DeBERTa's relative position embeddings can produce unstable activations at very low learning rates combined with certain weight initialization states.

**Fix:** Added explicit NaN checks on logits and loss before `loss.backward()`, and skip-with-zero-grad on affected batches. Gradient clipping at 1.0 prevents recurrence.

### 8.4 Article–outlet leakage in naive split

**Symptom:** Early val F1 was inflated (~0.80+) but test F1 was much lower, suggesting data leakage.

**Root cause:** Random row-level splitting placed sentences from the same article in both train and val.

**Fix:** `step2_split.py` splits by `article_id` (all rows for one article go to one split), then stratifies by outlet. A zero-leakage assertion runs before any CSV is written.

### 8.5 Windows stdout encoding crash

**Symptom:** UnicodeEncodeError on Windows when printing non-ASCII characters (smart quotes, accented names in prediction text).

**Fix:** Added at the top of every script:
```python
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
```

### 8.6 Augmented back-translation quality

**Symptom:** Some back-translated sentences introduced grammatical errors that degraded training signal (e.g., dropped "will", changed tense).

**Mitigation:** EDA synonym-only pass (no random deletion or swap) was used as a safer alternative. Spot-checked augmented CSV; back-translation quality was generally acceptable for op-ed sentences.

---

## 9. Bottlenecks

| Bottleneck | Impact | Mitigation |
|---|---|---|
| Small dataset (~2,800 rows) | Limits model capacity and generalization | Augmentation added ~1,500 synthetic positives; 492 PENDING rows will join once graded |
| Class imbalance (1:4.7) | Model biases toward majority class | Weighted loss + negative downsampling + recall-biased threshold (0.20) |
| Precision only 0.532 | ~half of flagged predictions are false positives | LLM enrichment acts as a second-pass filter; attribution + falsifiability prompts the user to inspect |
| CPU training ~45 min/epoch | Iteration speed for hyperparameter search | GPU strongly recommended; gradient accumulation keeps effective batch size at 16 with small physical batches |
| Semantic chunker API latency | Nomic embedding call adds ~1–2 s per article | Async fallback to paragraph window; ensemble inference runs in <2 s on CPU |
| LLM enrichment cost | GPT-5 / Gemini per-prediction API call | Parallelized with `ThreadPoolExecutor(max_workers=8)`; grading only runs on past-deadline predictions |
| HF Space cold start | First request loads 3 × DeBERTa models from Hub | `lru_cache` warms model cache at import time; startup_duration_timeout=30m set |

---

## 10. Next Steps

1. **Verifiability prediction (second model):** Join `majority_vote` from the Qualtrics survey by `(article_id, prediction_text)` to train a second classifier: given a detected prediction, is it realistically verifiable?

2. **Expand labeled data:** The 492 PENDING records will get real-world outcomes as their deadlines pass. Re-running the pipeline with those labeled rows should push F1 above 0.80.

3. **Try RoBERTa-large:** Swap `MODEL_NAME` in `step3_train.py` to `roberta-large`. Likely gains +2–4 F1 points but requires more GPU memory.

4. **Attribution tracking at scale:** Run the pipeline on a corpus of 5,000+ op-eds and aggregate prediction accuracy by outlet, author, and topic — the original research goal.

5. **Structured grading rubric:** Replace the current open-ended LLM grader with structured evidence retrieval (RAG over news archives) to reduce hallucinated justifications.

6. **Improve precision:** The 0.532 precision means ~half of flagged predictions are false positives. Investigate adding a precision-boosting re-ranking step post-BERT using the LLM's verifiability score.

---

## 11. Quickstart

```bash
# 0. Install
pip install -r requirements.txt

# 1. Clean raw data
python step1_clean.py

# 2. Split by article_id (no leakage)
python step2_split.py

# 2b. Optional: generate synthetic positives
python step2b_augment.py

# 3. Fine-tune DeBERTa (GPU recommended; ~10 min/epoch on T4)
python step3_train.py --augmented --fn_multiplier 1.5 --beta 2

# 4. Inference on new articles
python step4_inference.py --csv new_articles.csv --out predictions.csv

# 5. Error analysis
python step5_error_analysis.py
```

**Deploy locally:**
```bash
cd deploy
pip install -r requirements_space.txt
# Set navigator_api in deploy/.env
python app.py
```

---

## 12. Repo Layout

```
.
├── BERT_Master_Training_Data.csv   ← raw labeled data (not in git)
├── requirements.txt                ← training dependencies
├── step1_clean.py                  ← data cleaning
├── step2_split.py                  ← article-id-aware split
├── step2b_augment.py               ← synthetic data augmentation
├── step3_train.py                  ← DeBERTa fine-tuning + ensemble eval
├── step4_inference.py              ← batch / interactive inference
├── step5_error_analysis.py         ← FP/FN breakdown by outlet
│
├── data/
│   ├── cleaned.csv
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── train_augmented.csv
│
├── error_analysis/
│   └── errors.csv
│
└── deploy/                         ← HF Space source
    ├── app.py                      ← Gradio UI
    ├── predictor.py                ← 3-model ensemble runner
    ├── chunker.py                  ← semantic context via nomic-embed
    ├── llm_pipeline.py             ← deadline/grading/falsifiability LLM calls
    ├── config.py                   ← model IDs, thresholds, LLM names
    ├── upload_models.py            ← push trained checkpoints to HF Hub
    ├── requirements.txt
    ├── requirements_space.txt
    └── Dockerfile
```

---

## Citation / Acknowledgements

University of Florida — College of Journalism and Communications & AI Research Group.  
LLM enrichment powered by the UF AI Gateway (GPT-5, Gemini 2.5 Pro, Claude Sonnet).  
BERT ensemble models hosted on [Hugging Face Hub](https://huggingface.co/Abhiram9491).
