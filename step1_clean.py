"""
STEP 1 — Data Cleaning
======================
Fixes all issues identified in the audit:
  - Drops degenerate short texts (< 25 chars)
  - Removes boilerplate / byline rows
  - Drops near-empty context fields (< 20 chars)
  - Deduplicates (text, context) pairs
  - Clips overly long positive texts to tighten gold alignment
  - Adds a source/outlet column inferred from article_id ranges
  - Reports before/after stats

Input:  BERT_Master_Training_Data.csv
Output: data/cleaned.csv
"""

import re
import pandas as pd

RAW   = "BERT_Master_Training_Data.csv"
OUT   = "data/cleaned.csv"

import os
os.makedirs("data", exist_ok=True)

# ── Load ────────────────────────────────────────────────────────────────────
df = pd.read_csv(RAW)
print(f"Loaded: {len(df):,} rows  |  positives: {df['label'].sum()}  |  negatives: {(df['label']==0).sum()}")

# ── Fix 1: Drop very short texts (sentence-splitter artifacts) ───────────────
mask_short = df["text"].str.len() < 25
print(f"\n[Fix 1] Short texts (<25 chars): {mask_short.sum()} rows dropped")
df = df[~mask_short].copy()

# ── Fix 2: Drop boilerplate / bylines ───────────────────────────────────────
BOILERPLATE = [
    r"@\w+",                          # Twitter/X handles
    r"\breporter for\b",
    r"\bfollow h(er|im|them)\b",
    r"\breach h(er|im|them)\b",
    r"\bsubscribe\b",
    r"\bread more\b",
    r"\bclick here\b",
    r"\.com/",
]
boiler_re = re.compile("|".join(BOILERPLATE), re.IGNORECASE)
mask_boiler = df["text"].apply(lambda t: bool(boiler_re.search(str(t))))
print(f"[Fix 2] Boilerplate rows: {mask_boiler.sum()} dropped")
df = df[~mask_boiler].copy()

# ── Fix 3: Drop near-empty context fields ────────────────────────────────────
mask_ctx = df["context"].str.len() < 20
print(f"[Fix 3] Near-empty context (<20 chars): {mask_ctx.sum()} rows dropped")
df = df[~mask_ctx].copy()

# ── Fix 4: Deduplicate ───────────────────────────────────────────────────────
before = len(df)
df = df.drop_duplicates(subset=["text", "context"]).copy()
print(f"[Fix 4] Duplicates removed: {before - len(df)}")

# ── Fix 5: Clip long positive texts ─────────────────────────────────────────
# For positives where text is >3x longer than gold, trim text to gold ± one sentence
def clip_to_gold(row):
    if row["label"] != 1 or pd.isna(row["matched_gold_pred"]):
        return row["text"]
    gold = str(row["matched_gold_pred"]).strip()
    text = str(row["text"]).strip()
    if len(text) < 3 * len(gold):
        return text
    # Find gold start position, take sentence before + gold + sentence after
    idx = text.lower().find(gold[:40].lower())
    if idx == -1:
        return text
    start = max(0, text.rfind(".", 0, idx) + 1)
    end_search = idx + len(gold)
    end = text.find(".", end_search)
    end = end + 1 if end != -1 else len(text)
    return text[start:end].strip()

before_clip = (df["label"] == 1).sum()
df["text"] = df.apply(clip_to_gold, axis=1)
# Drop any that became empty after clipping
df = df[df["text"].str.len() >= 10].copy()
print(f"[Fix 5] Clipped {before_clip} positive texts to gold span boundaries")

# ── Fix 6: Add source column (outlet inferred from article_id ranges) ────────
# article_ids 1-85 span: Breitbart (~1-10), NYT (~11-25), WSJ (~26-55),
# DailyKos (~56-75), Townhall (~76-85) — adjust these if you have the real mapping
def infer_source(aid):
    if aid <= 10:   return "breitbart"
    if aid <= 25:   return "nyt"
    if aid <= 55:   return "wsj"
    if aid <= 75:   return "dailykos"
    return "townhall"

df["source"] = df["article_id"].apply(infer_source)
print(f"[Fix 6] Source column added")
print(df["source"].value_counts().to_string())

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\nFinal dataset: {len(df):,} rows")
print(f"  Positives (label=1): {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
print(f"  Negatives (label=0): {(df['label']==0).sum()} ({(df['label']==0).mean()*100:.1f}%)")
print(f"  Imbalance ratio:  1 : {(df['label']==0).sum() / df['label'].sum():.1f}")

df.to_csv(OUT, index=False)
print(f"\nSaved → {OUT}")
