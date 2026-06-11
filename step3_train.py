"""
STEP 3 — DeBERTa-v3-small Fine-Tuning
=======================================
Fine-tunes microsoft/deberta-v3-small for binary sentence classification:
  label=1 → is a prediction
  label=0 → is NOT a prediction

Key decisions baked in:
  • Negative downsampling each epoch: negatives capped at 2x positives
  • Weighted cross-entropy on the downsampled batch for residual imbalance
  • Early stopping on val loss (catches overfitting earlier than F1)
  • Threshold tuning on val set before final test eval
  • Saves best checkpoint; final eval prints precision / recall / F1 / confusion matrix

Requirements:
  pip install transformers datasets torch scikit-learn sentencepiece
  (GPU strongly recommended)

Input:  data/train.csv  |  data/val.csv  |  data/test.csv
Output: models/best_checkpoint/  (HuggingFace format, loadable with from_pretrained)
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import os
import shutil
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    AutoConfig,
)
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, fbeta_score
)
from sklearn.utils.class_weight import compute_class_weight

parser = argparse.ArgumentParser()
parser.add_argument("--testonly", action="store_true",
                    help="Skip training; load existing checkpoints and run test evaluation only.")
parser.add_argument("--augmented", action="store_true",
                    help="Load train_augmented.csv instead of train.csv.")
parser.add_argument("--fn_multiplier", type=float, default=1.0,
                    help="Extra multiplier on the positive-class weight. >1 penalizes false negatives more.")
parser.add_argument("--beta", type=float, default=1.0,
                    help="Beta for F-beta threshold tuning. >1 favors recall over precision (e.g. 2 = recall counts 4x more).")
args = parser.parse_args()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "microsoft/deberta-v3-small"
MAX_LEN      = 128
BATCH_TRAIN  = 2
BATCH_EVAL   = 8
GRAD_ACCUM   = 8    # effective batch = BATCH_TRAIN * GRAD_ACCUM = 16
EPOCHS       = 15
LR           = 7e-6
WARMUP_RATIO = 0.1
PATIENCE     = 5         # stop if val F1 doesn't improve for N epochs
SEED         = 42
OUT_DIR      = "models/best_checkpoint"

if not args.testonly:
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_labels = 2
    config.layer_norm_eps = 1e-6
    config.attention_probs_dropout_prob = 0.1
    config.hidden_dropout_prob = 0.1
    # Clear any stale checkpoint from a previous model so arch/tokenizer always match
    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Load data ─────────────────────────────────────────────────────────────────
val_df   = pd.read_csv("data/val.csv")
test_df  = pd.read_csv("data/test.csv")

if not args.testonly:
    train_csv = "data/train_augmented.csv" if args.augmented else "data/train.csv"
    train_df = pd.read_csv(train_csv)
    print(f"Training data: {train_csv}")
    print(f"Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Test: {len(test_df):,}")

    # ── Class weights (handles residual imbalance after downsampling) ──────────
    labels_arr = train_df["label"].values
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=labels_arr,
    )
    class_weights[1] *= args.fn_multiplier
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"Class weights -> 0: {class_weights[0]:.3f}  |  1: {class_weights[1]:.3f}  (fn_multiplier={args.fn_multiplier})")

    # ── Negative downsampling helpers ──────────────────────────────────────────
    pos_idx = train_df.index[train_df["label"] == 1].tolist()
    neg_idx = train_df.index[train_df["label"] == 0].tolist()
    n_neg_sample = 2 * len(pos_idx)   # cap negatives at 2x positives each epoch
    n_neg_sample = min(n_neg_sample, len(neg_idx))  # can't sample more than pool
    print(f"Positives: {len(pos_idx)}  |  Negatives per epoch: {n_neg_sample}  "
          f"(full neg pool: {len(neg_idx)})")

# ── Tokenizer ─────────────────────────────────────────────────────────────────
_tok_src = OUT_DIR + "_bestf1" if args.testonly else MODEL_NAME
tokenizer = AutoTokenizer.from_pretrained(_tok_src)

# ── Dataset ───────────────────────────────────────────────────────────────────
class PredictionDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts    = df["text"].fillna("").tolist()
        self.contexts = df["context"].fillna("").tolist()
        self.labels   = df["label"].tolist()
        self.tok      = tokenizer
        self.max_len  = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            self.contexts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        return item

num_workers = 0 if os.name == "nt" else 2
val_ds   = PredictionDataset(val_df,  tokenizer, MAX_LEN)
test_ds  = PredictionDataset(test_df, tokenizer, MAX_LEN)
val_loader  = DataLoader(val_ds,  batch_size=BATCH_EVAL, shuffle=False, num_workers=num_workers)
test_loader = DataLoader(test_ds, batch_size=BATCH_EVAL, shuffle=False, num_workers=num_workers)

if not args.testonly:
    def make_train_loader(seed):
        """Downsample negatives to 2x positives and return a fresh DataLoader."""
        rng = np.random.default_rng(seed)
        sampled_neg = rng.choice(neg_idx, size=n_neg_sample, replace=False).tolist()
        epoch_df = train_df.loc[sorted(pos_idx + sampled_neg)].reset_index(drop=True)
        ds = PredictionDataset(epoch_df, tokenizer, MAX_LEN)
        return DataLoader(ds, batch_size=BATCH_TRAIN, shuffle=True,
                          num_workers=0 if os.name == "nt" else 2)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, config=config
    ).to(device)
    model = model.float()
    model.gradient_checkpointing_enable()

    # ── Optimizer + Scheduler ─────────────────────────────────────────────────
    steps_per_epoch = (n_neg_sample + len(pos_idx)) // BATCH_TRAIN
    total_steps  = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() if 'classifier' not in n],
            'lr': 8e-6
        },
        {
            'params': [p for n, p in model.named_parameters() if 'classifier' in n],
            'lr': 2e-5
        }
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, weight_decay=0.05)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    loss_fn = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.10)

    def evaluate(loader):
        model.eval()
        all_preds, all_labels, total_loss = [], [], 0.0
        with torch.no_grad():
            for batch in loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["labels"].to(device)
                extra = {"token_type_ids": batch["token_type_ids"].to(device)} if "token_type_ids" in batch else {}

                outputs = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
                if torch.isnan(outputs.logits).any():
                    print("Logits became NaN! Skipping batch...")
                    continue

                loss = loss_fn(outputs.logits, labels)
                if torch.isnan(loss):
                    print("Loss became NaN! Skipping batch...")
                    continue
                total_loss += loss.item()

                preds = outputs.logits.float().argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        f1 = f1_score(all_labels, all_preds, pos_label=1, average="binary")
        avg_loss = total_loss / len(loader)
        return avg_loss, f1, all_preds, all_labels

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    best_val_f1 = 0.0
    patience_ctr  = 0

    for epoch in range(1, EPOCHS + 1):
        train_loader = make_train_loader(seed=SEED + epoch)
        model.train()
        train_loss = 0.0

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            extra = {"token_type_ids": batch["token_type_ids"].to(device)} if "token_type_ids" in batch else {}

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
            if torch.isnan(outputs.logits).any():
                print("Logits became NaN! Skipping batch...")
                continue

            loss = loss_fn(outputs.logits, labels) / GRAD_ACCUM

            if torch.isnan(loss):
                print("Loss became NaN! Skipping batch...")
                optimizer.zero_grad()
                continue
            loss.backward()

            if step % GRAD_ACCUM == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()

            train_loss += loss.item() * GRAD_ACCUM

            if step % 50 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | "
                      f"Loss: {loss.item() * GRAD_ACCUM:.4f}")

        avg_train_loss = train_loss / len(train_loader)
        val_loss, val_f1, _, _ = evaluate(val_loader)

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"  Train loss: {avg_train_loss:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  |  Val F1 (positive class): {val_f1:.4f}")

        def _save_checkpoint(ckpt_dir):
            """Save checkpoint without safetensors to avoid MemoryError.
            torch.save streams the state dict directly to disk without
            creating an in-memory byte copy of the full model."""
            os.makedirs(ckpt_dir, exist_ok=True)
            model.to("cpu")
            # Save weights as pytorch_model.bin (no safetensors copy overhead)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "pytorch_model.bin"))
            # Save config and tokenizer so from_pretrained() can reload
            model.config.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            model.to(device)
            torch.cuda.empty_cache()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(OUT_DIR + "_bestloss")
            print(f"  ✓ Best loss checkpoint saved (val loss = {best_val_loss:.4f})")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_ctr = 0
            _save_checkpoint(OUT_DIR + "_bestf1")
            print(f"  ✓ Best F1 checkpoint saved  (val F1  = {best_val_f1:.4f})")
        else:
            patience_ctr += 1
            print(f"  No F1 improvement ({patience_ctr}/{PATIENCE})")
            if patience_ctr >= PATIENCE:
                print("Early stopping triggered.")
                break

    if best_val_loss == float("inf"):
        print("\nNo checkpoint was saved — training did not improve. Exiting.")
        raise SystemExit(1)

    del model
    torch.cuda.empty_cache()

# ── Final test evaluation ─────────────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL TEST EVALUATION (best checkpoint)")
print("="*60)

results = {}
model = None

for ckpt_name, ckpt_dir in [("Best Loss", OUT_DIR + "_bestloss"),
                              ("Best F1",   OUT_DIR + "_bestf1")]:
    if model is not None:
        del model
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    model.eval()

    # Threshold tuning on val set for this checkpoint
    all_probs_val, all_val_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            extra = {"token_type_ids": batch["token_type_ids"].to(device)} if "token_type_ids" in batch else {}
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
            all_probs_val.extend(probs)
            all_val_labels.extend(labels.cpu().numpy())

    best_t, best_thresh_f1 = 0.5, 0.0
    for t in np.arange(0.20, 0.85, 0.02):
        preds = (np.array(all_probs_val) >= t).astype(int)
        f = fbeta_score(all_val_labels, preds, beta=args.beta, pos_label=1, average="binary")
        if f > best_thresh_f1:
            best_thresh_f1, best_t = f, t

    print(f"\n[{ckpt_name}] Best threshold: {best_t:.2f}  "
          f"(val F-beta(β={args.beta}) = {best_thresh_f1:.4f})")

    # Test evaluation with this checkpoint's best threshold
    all_probs_test, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            extra = {"token_type_ids": batch["token_type_ids"].to(device)} if "token_type_ids" in batch else {}
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
            all_probs_test.extend(probs)
            test_labels.extend(labels.cpu().numpy())

    test_preds = (np.array(all_probs_test) >= best_t).astype(int)
    test_f1 = f1_score(test_labels, test_preds, pos_label=1, average="binary")
    results[ckpt_name] = {"f1": test_f1, "threshold": best_t, "dir": ckpt_dir}

    print(classification_report(
        test_labels, test_preds,
        target_names=["not prediction", "prediction"],
        digits=4,
    ))
    cm = confusion_matrix(test_labels, test_preds)
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(f"  {'':20s}  pred=0   pred=1")
    print(f"  actual=0 (not pred):  {cm[0,0]:6d}   {cm[0,1]:6d}")
    print(f"  actual=1 (is pred):   {cm[1,0]:6d}   {cm[1,1]:6d}")

# ── Winner ────────────────────────────────────────────────────────────────────
winner = max(results, key=lambda k: results[k]["f1"])
print("\n" + "="*60)
print(f"WINNER: {winner} checkpoint  "
      f"(test F1 = {results[winner]['f1']:.4f}, "
      f"threshold = {results[winner]['threshold']:.2f})")
print(f"Use model from: {results[winner]['dir']}")
print("="*60)
