"""
STEP 4 — Inference
==================
Load the saved best checkpoint and run it on new text.
Two modes:
  1. Single prediction (interactive)
  2. Batch CSV — reads a file with 'text' and 'context' columns,
     writes predictions + confidence scores back out.

Usage:
  python step4_inference.py
  python step4_inference.py --csv path/to/new_articles.csv --out results.csv
"""

import argparse
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "models/best_checkpoint"
MAX_LEN   = 256

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model ────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

# ── Predict function ──────────────────────────────────────────────────────────
def predict(texts: list[str], contexts: list[str]) -> list[dict]:
    """
    Returns a list of dicts:
      { "label": 0|1, "is_prediction": bool, "confidence": float }
    """
    enc = tokenizer(
        texts, contexts,
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}

    with torch.no_grad():
        logits = model(**enc).logits
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()

    results = []
    for p in probs:
        label = int(p.argmax())
        results.append({
            "label":         label,
            "is_prediction": label == 1,
            "confidence":    round(float(p[label]), 4),
            "prob_0":        round(float(p[0]), 4),
            "prob_1":        round(float(p[1]), 4),
        })
    return results

# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Input CSV with 'text' and 'context' columns")
    parser.add_argument("--out", default="results.csv", help="Output CSV path")
    args = parser.parse_args()

    if args.csv:
        # ── Batch mode ──────────────────────────────────────────────────────
        df = pd.read_csv(args.csv)
        assert "text" in df.columns and "context" in df.columns, \
            "CSV must have 'text' and 'context' columns"

        BATCH = 64
        all_results = []
        for i in range(0, len(df), BATCH):
            chunk = df.iloc[i:i+BATCH]
            preds = predict(chunk["text"].fillna("").tolist(),
                            chunk["context"].fillna("").tolist())
            all_results.extend(preds)
            print(f"  Processed {min(i+BATCH, len(df))}/{len(df)}")

        out_df = df.copy()
        out_df["pred_label"]      = [r["label"]         for r in all_results]
        out_df["is_prediction"]   = [r["is_prediction"]  for r in all_results]
        out_df["confidence"]      = [r["confidence"]     for r in all_results]
        out_df["prob_not_pred"]   = [r["prob_0"]         for r in all_results]
        out_df["prob_pred"]       = [r["prob_1"]         for r in all_results]
        out_df.to_csv(args.out, index=False)
        print(f"\nSaved predictions → {args.out}")
        print(f"  Predicted as prediction: {out_df['is_prediction'].sum()} / {len(out_df)}")

    else:
        # ── Interactive mode ─────────────────────────────────────────────────
        print("Interactive mode — enter sentence and context (Ctrl+C to quit)\n")
        while True:
            text    = input("Sentence : ").strip()
            context = input("Context  : ").strip()
            result  = predict([text], [context])[0]
            label   = "PREDICTION" if result["is_prediction"] else "not a prediction"
            print(f"\n→ {label}  (confidence: {result['confidence']:.2%})\n")

if __name__ == "__main__":
    main()
