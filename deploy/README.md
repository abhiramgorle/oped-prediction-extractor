---
title: Op-Ed Prediction Extractor
emoji: 📰
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
short_description: Detects verifiable predictions in op-ed articles using BERT
python_version: "3.11"
startup_duration_timeout: 30m
pinned: true
---

# Op-Ed Prediction Extractor & Grader

**University of Florida — Journalism & AI Research**

Two-stage pipeline that identifies and grades verifiable predictions in op-ed articles:

- **Stage 1 — BERT Ensemble**: 3 × DeBERTa-v3-small models identify prediction sentences (recall-optimised, threshold=0.20)
- **Stage 2 — LLM Enrichment**: Estimates deadlines, verifiability scores, and grades past predictions via GPT-5 / Gemini 2.5 Pro

## Usage

1. Paste an op-ed article into the text box
2. Select the article year and confidence threshold
3. Click **Analyze Article** — BERT results appear first, then LLM enrichment follows
4. Download the full results as Excel

## Environment

Requires a `navigator_api` secret set in Space settings — this is the UFL AI Gateway key used for LLM enrichment.
