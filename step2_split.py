"""
STEP 2 — Train / Val / Test Split
==================================
Splits by article_id — never within an article — so the model can't
memorise article-specific vocabulary.  Also stratifies by outlet source
so each split gets a representative mix of publication styles.

Input:  data/cleaned.csv
Output: data/train.csv  |  data/val.csv  |  data/test.csv
"""

import numpy as np
import pandas as pd
from collections import defaultdict

CLEANED = "data/cleaned.csv"
SEED    = 42
TRAIN_FRAC, VAL_FRAC = 0.80, 0.10   # test gets the remaining 10%

np.random.seed(SEED)
df = pd.read_csv(CLEANED)

# ── Group articles by source, then assign each article to a split ─────────────
# We do this per-source so every outlet appears in train/val/test.
article_meta = (
    df.groupby("article_id")
      .agg(source=("source", "first"), n_rows=("label", "count"),
           n_pos=("label", "sum"))
      .reset_index()
)

splits = {}   # article_id -> "train" | "val" | "test"

for source, grp in article_meta.groupby("source"):
    ids = grp["article_id"].tolist()
    np.random.shuffle(ids)
    n   = len(ids)
    n_train = max(1, int(n * TRAIN_FRAC))
    n_val   = max(1, int(n * VAL_FRAC))
    # ensure at least 1 article in test
    n_val   = min(n_val, n - n_train - 1)

    for aid in ids[:n_train]:
        splits[aid] = "train"
    for aid in ids[n_train:n_train + n_val]:
        splits[aid] = "val"
    for aid in ids[n_train + n_val:]:
        splits[aid] = "test"

df["split"] = df["article_id"].map(splits)

train = df[df["split"] == "train"].drop(columns="split")
val   = df[df["split"] == "val"].drop(columns="split")
test  = df[df["split"] == "test"].drop(columns="split")

# ── Report ────────────────────────────────────────────────────────────────────
for name, part in [("train", train), ("val", val), ("test", test)]:
    pos = part["label"].sum()
    neg = (part["label"] == 0).sum()
    arts = part["article_id"].nunique()
    print(f"{name:6s}: {len(part):5,} rows | {arts:2d} articles | "
          f"pos={pos} ({pos/len(part)*100:.1f}%) | neg={neg} | "
          f"sources: {part['source'].unique().tolist()}")

# Verify zero leakage
train_ids = set(train["article_id"])
val_ids   = set(val["article_id"])
test_ids  = set(test["article_id"])
assert not (train_ids & val_ids),  "LEAKAGE: article in train and val!"
assert not (train_ids & test_ids), "LEAKAGE: article in train and test!"
assert not (val_ids   & test_ids), "LEAKAGE: article in val and test!"
print("\nLeakage check passed — no article appears in more than one split.")

train.to_csv("data/train.csv", index=False)
val.to_csv("data/val.csv",   index=False)
test.to_csv("data/test.csv",  index=False)
print("Saved → data/train.csv | data/val.csv | data/test.csv")
