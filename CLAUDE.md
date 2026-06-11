# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

BERT-based binary classifier (University of Florida — Journalism & AI Research) that detects whether a sentence in an op-ed article is a **prediction** (label=1) or regular text (label=0). The dataset has a ~1:5.6 class imbalance.

## Pipeline Commands

The project is a sequential 5-step pipeline — steps must be run in order:

```bash
pip install -r requirements.txt   # one-time setup

python step1_clean.py             # clean raw CSV → data/cleaned.csv
python step2_split.py             # split by article_id → data/train|val|test.csv
python step3_train.py             # fine-tune BERT → models/best_checkpoint/
python step4_inference.py --csv new_articles.csv --out predictions.csv
python step5_error_analysis.py    # → error_analysis/errors.csv
```

GPU is strongly recommended for step3 (CPU is ~45 min/epoch).

## Architecture

### Data flow

```
BERT_Master_Training_Data.csv
  → step1_clean.py  (noise removal, boilerplate filter, dedup, gold-span clipping)
  → data/cleaned.csv (~2,800 rows)
  → step2_split.py  (stratified by outlet, split by article_id — no leakage)
  → data/train.csv / val.csv / test.csv
  → step3_train.py  (fine-tune bert-base-uncased, early stop on val F1)
  → models/best_checkpoint/  (HuggingFace from_pretrained() format)
  → step4_inference.py       (batch CSV or interactive)
  → step5_error_analysis.py  (FP/FN breakdown by outlet)
```

### Key design decisions

- **Input encoding**: Sentence-pair `[CLS] text [SEP] context [SEP]`, max 256 tokens
- **Loss**: Weighted cross-entropy to handle 1:5.6 imbalance (not oversampling)
- **Early stopping**: Monitors val F1 on the positive class — not accuracy (accuracy is misleading here because easy negatives dominate)
- **Split strategy**: By `article_id` (whole articles go to one split) then stratified by `source` (outlet), with a zero-leakage assertion before saving
- **Primary metric**: F1 on positive class (accuracy is inflated by easy negatives)

### Source/outlet mapping

`step1_clean.py::infer_source()` maps `article_id` integer ranges to outlet names. These ranges are estimates. If a proper `article_id → outlet` mapping CSV exists, replace `infer_source()` with a merge on that file.

## Model

- Base model: `bert-base-uncased` (swap `MODEL_NAME` in step3 to try `roberta-base`)
- Checkpoint saved in HuggingFace format under `models/best_checkpoint/`
- Expected val F1 (positive class): 0.65–0.80

## Planned next steps (from README)

1. Join Qualtrics `majority_vote` label to train a second model predicting *verifiability* of detected predictions
2. Re-run pipeline once the 492 PENDING records get labeled
3. Experiment with `roberta-base` / `roberta-large`
