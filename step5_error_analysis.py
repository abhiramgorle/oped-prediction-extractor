"""
STEP 5 — Error Analysis
========================
After training, understand WHERE the model fails:
  - False positives (predicted prediction, actually not)
  - False negatives (missed real predictions)
  - Breakdown by outlet source
  - Samples of hardest errors (lowest confidence on wrong predictions)

Run this after step3 to guide future data collection / label review.

Input:  data/test.csv  +  models/best_checkpoint/
Output: prints to stdout  +  error_analysis/errors.csv
"""

import os
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, f1_score

os.makedirs("error_analysis", exist_ok=True)

MODEL_DIR = "models/best_checkpoint_bestf1"
MAX_LEN   = 256
BATCH     = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

test_df = pd.read_csv("data/test.csv")

# ── Run inference ─────────────────────────────────────────────────────────────
all_preds, all_probs = [], []

for i in range(0, len(test_df), BATCH):
    chunk = test_df.iloc[i:i+BATCH]
    enc = tokenizer(
        chunk["text"].fillna("").tolist(),
        chunk["context"].fillna("").tolist(),
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    with torch.no_grad():
        logits = model(**enc).logits
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()
    all_preds.extend(probs.argmax(axis=1).tolist())
    all_probs.extend(probs[:, 1].tolist())   # prob of being a prediction

test_df["pred_label"]  = all_preds
test_df["prob_pred"]   = all_probs
test_df["correct"]     = test_df["pred_label"] == test_df["label"]

# ── Overall metrics ───────────────────────────────────────────────────────────
print("="*60)
print("OVERALL")
print("="*60)
print(classification_report(
    test_df["label"], test_df["pred_label"],
    target_names=["not prediction", "prediction"],
    digits=4,
))

# ── Breakdown by source ────────────────────────────────────────────────────────
print("="*60)
print("F1 (positive class) BY SOURCE")
print("="*60)
for src, grp in test_df.groupby("source"):
    if len(grp) < 5:
        print(f"  {src:12s}: too few samples ({len(grp)})")
        continue
    f1 = f1_score(grp["label"], grp["pred_label"], pos_label=1, average="binary", zero_division=0)
    n_pos  = grp["label"].sum()
    n_pred = grp["pred_label"].sum()
    print(f"  {src:12s}: F1={f1:.3f}  | actual_pos={n_pos}  predicted_pos={n_pred}  n={len(grp)}")

# ── False positives ────────────────────────────────────────────────────────────
fp = test_df[(test_df["label"] == 0) & (test_df["pred_label"] == 1)].copy()
fp_sorted = fp.sort_values("prob_pred", ascending=False)

print(f"\n{'='*60}")
print(f"FALSE POSITIVES (n={len(fp)}) — model said 'prediction', actually not")
print("="*60)
print("Top 10 most confident false positives:")
for _, row in fp_sorted.head(10).iterrows():
    print(f"  [{row['article_id']}|{row.get('source','')}] conf={row['prob_pred']:.3f}")
    print(f"  TEXT   : {str(row['text'])[:120]}")
    print(f"  CONTEXT: {str(row['context'])[:80]}")
    print()

# ── False negatives ────────────────────────────────────────────────────────────
fn = test_df[(test_df["label"] == 1) & (test_df["pred_label"] == 0)].copy()
fn_sorted = fn.sort_values("prob_pred", ascending=True)

print(f"{'='*60}")
print(f"FALSE NEGATIVES (n={len(fn)}) — model missed real predictions")
print("="*60)
print("Top 10 most confidently missed predictions:")
for _, row in fn_sorted.head(10).iterrows():
    print(f"  [{row['article_id']}|{row.get('source','')}] conf={1-row['prob_pred']:.3f} (toward 0)")
    print(f"  TEXT   : {str(row['text'])[:120]}")
    if "matched_gold_pred" in row and pd.notna(row["matched_gold_pred"]):
        print(f"  GOLD   : {str(row['matched_gold_pred'])[:80]}")
    print()

# ── Save errors ────────────────────────────────────────────────────────────────
errors = test_df[~test_df["correct"]].copy()
errors["error_type"] = errors.apply(
    lambda r: "false_positive" if r["pred_label"] == 1 else "false_negative", axis=1
)
errors.to_csv("error_analysis/errors.csv", index=False)
print(f"All errors saved → error_analysis/errors.csv ({len(errors)} rows)")
