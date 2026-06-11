"""
STEP 2b — Synthetic Data Augmentation
======================================
Generates synthetic positive examples from existing positives in data/train.csv
to address the 1:6.2 class imbalance (303 positives vs 1,879 negatives).

Augmentation methods (5 passes per positive example):
  Pass 1: Back-translation en→de→en  (Helsinki-NLP/opus-mt-en-de + opus-mt-de-en)
  Pass 2: Back-translation en→fr→en  (Helsinki-NLP/opus-mt-en-fr + opus-mt-fr-en)
  Pass 3: ContextualWordEmbsAug — BERT, aug_p=0.15
  Pass 4: EDA synonym replacement only — WordNet, aug_p=0.15
            (random deletion/swap intentionally excluded: they break "will/going to" markers)
  Pass 5: ContextualWordEmbsAug — BERT, aug_p=0.25 (more aggressive)

Input:  data/train.csv          (never modified)
Output: data/train_augmented.csv  (original rows + synthetic positives, shuffled)

One-time NLTK setup (run once before first use):
  python -m nltk.downloader wordnet averaged_perceptron_tagger omw-1.4

Usage:
  python step2b_augment.py
  python step2b_augment.py --skip-backtranslation        # faster, no MarianMT
  python step2b_augment.py --target 1000 --seed 0
  python step2b_augment.py --out data/train_aug_custom.csv

Requirements:
  pip install sacremoses nlpaug nltk
  (transformers + sentencepiece already in requirements.txt)
"""

import argparse
import os
import random
import string
import warnings

import numpy as np
import pandas as pd
import torch
import nltk

warnings.filterwarnings("ignore", category=UserWarning)

# ── Ensure required NLTK corpora are present ──────────────────────────────────
for _corpus in ("wordnet", "stopwords", "averaged_perceptron_tagger", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_corpus}" if _corpus not in ("averaged_perceptron_tagger",) else f"taggers/{_corpus}")
    except LookupError:
        print(f"Downloading NLTK corpus: {_corpus} …")
        nltk.download(_corpus, quiet=True)

# ── Constants ─────────────────────────────────────────────────────────────────
MARIAN_EN_DE    = "Helsinki-NLP/opus-mt-en-de"
MARIAN_DE_EN    = "Helsinki-NLP/opus-mt-de-en"
MARIAN_EN_FR    = "Helsinki-NLP/opus-mt-en-fr"
MARIAN_FR_EN    = "Helsinki-NLP/opus-mt-fr-en"
BERT_AUG_MODEL  = "bert-base-uncased"
SYNTH_ID_OFFSET = 99000   # well above real max article_id (~85)
MARIAN_BATCH    = 16
MARIAN_BEAMS    = 4
MARIAN_MAXLEN   = 512


# ── Argument parsing ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Generate synthetic positives to balance training data.")
    p.add_argument("--target", type=int, default=1515,
                   help="Desired number of synthetic positive rows (default: 1515 = 5 per original).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-backtranslation", action="store_true",
                   help="Skip MarianMT passes (faster; uses only nlpaug + EDA).")
    p.add_argument("--out", default="data/train_augmented.csv",
                   help="Output CSV path (default: data/train_augmented.csv).")
    return p.parse_args()


# ── Back-translation ──────────────────────────────────────────────────────────
class BackTranslator:
    """Translate texts src→pivot→src using MarianMT models."""

    def __init__(self, fwd_model: str, bwd_model: str, device):
        from transformers import MarianTokenizer, MarianMTModel
        print(f"  Loading {fwd_model} …")
        self.fwd_tok   = MarianTokenizer.from_pretrained(fwd_model)
        self.fwd_model = MarianMTModel.from_pretrained(fwd_model).to(device)
        print(f"  Loading {bwd_model} …")
        self.bwd_tok   = MarianTokenizer.from_pretrained(bwd_model)
        self.bwd_model = MarianMTModel.from_pretrained(bwd_model).to(device)
        self.device    = device
        self.fwd_model.eval()
        self.bwd_model.eval()

    def _translate_batch(self, texts, tokenizer, model):
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MARIAN_MAXLEN,
        ).to(self.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=MARIAN_BEAMS,
                max_length=MARIAN_MAXLEN,
                early_stopping=True,
            )
        return [tokenizer.decode(ids, skip_special_tokens=True) for ids in out]

    def translate(self, texts: list) -> list:
        results = []
        for i in range(0, len(texts), MARIAN_BATCH):
            batch = texts[i: i + MARIAN_BATCH]
            pivot = self._translate_batch(batch, self.fwd_tok, self.fwd_model)
            back  = self._translate_batch(pivot, self.bwd_tok, self.bwd_model)
            # Fall back to original if translation produced an empty string
            for orig, aug in zip(batch, back):
                results.append(aug.strip() if aug.strip() else orig)
        return results


# ── EDA synonym replacement ───────────────────────────────────────────────────
def eda_synonym_replace(text: str, aug_pct: float = 0.15, rng=None) -> str:
    """Replace a fraction of content words with WordNet synonyms.

    Deliberately excludes random deletion and swap to preserve temporal
    markers (will, shall, going to) that define prediction sentences.
    """
    from nltk.corpus import wordnet, stopwords

    if rng is None:
        rng = np.random.default_rng(0)

    stop_words = set(stopwords.words("english"))
    words = text.split()
    if not words:
        return text

    # Identify replaceable positions: non-stopword, non-punctuation tokens
    replaceable = [
        i for i, w in enumerate(words)
        if w.lower().strip(string.punctuation) not in stop_words
        and w.strip(string.punctuation).isalpha()
    ]
    if not replaceable:
        return text

    n_replace = max(1, int(len(replaceable) * aug_pct))
    chosen    = rng.choice(replaceable, size=min(n_replace, len(replaceable)), replace=False)

    new_words = words[:]
    for idx in chosen:
        word   = words[idx]
        clean  = word.lower().strip(string.punctuation)
        synsets = wordnet.synsets(clean)
        synonyms = []
        for syn in synsets:
            for lemma in syn.lemmas():
                candidate = lemma.name().replace("_", " ")
                if candidate.lower() != clean and candidate.isalpha():
                    synonyms.append(candidate)
        if synonyms:
            replacement = rng.choice(synonyms)
            # Preserve capitalisation of the original word
            if word[0].isupper():
                replacement = replacement.capitalize()
            new_words[idx] = replacement

    return " ".join(new_words)


# ── BERT MLM contextual substitution ─────────────────────────────────────────
# Words that define prediction sentences — never substitute these
_TEMPORAL_MARKERS = {
    "will", "shall", "would", "going", "expected", "expect",
    "predict", "predicted", "predicts", "forecast", "forecasts",
    "anticipate", "anticipates", "anticipated", "likely", "unlikely",
    "promise", "promises", "pledges", "vow", "vows",
}


class BertMLMAugmenter:
    """Contextual word substitution via BERT masked language model.

    Replaces nlpaug.ContextualWordEmbsAug to avoid the private
    _convert_token_to_id incompatibility with newer transformers versions.
    Temporal markers (will, shall, going to, etc.) are protected from
    substitution to preserve the prediction semantics of positive examples.
    """

    def __init__(self, aug_p: float, device, top_k: int = 10):
        from transformers import BertTokenizer, BertForMaskedLM
        self.aug_p   = aug_p
        self.top_k   = top_k
        self.device  = device
        self.tok     = BertTokenizer.from_pretrained(BERT_AUG_MODEL)
        self.model   = BertForMaskedLM.from_pretrained(BERT_AUG_MODEL).to(device)
        self.model.eval()
        self.mask_id = self.tok.mask_token_id
        self.special = set(self.tok.all_special_ids)
        # Build protected token id set from temporal marker words
        self.protected_ids: set = set()
        for word in _TEMPORAL_MARKERS:
            ids = self.tok.convert_tokens_to_ids(self.tok.tokenize(word))
            self.protected_ids.update(ids)

    def augment(self, texts: list) -> list:
        results = []
        for text in texts:
            enc    = self.tok(text, return_tensors="pt", truncation=True, max_length=512)
            ids    = enc["input_ids"][0].tolist()
            # Positions eligible for masking: exclude special tokens, temporal markers, single-char tokens
            eligible = [
                i for i, tid in enumerate(ids)
                if tid not in self.special
                and tid not in self.protected_ids
                and len(self.tok.convert_ids_to_tokens([tid])[0].lstrip("##")) > 1
            ]
            if not eligible:
                results.append(text)
                continue

            n_mask    = max(1, int(len(eligible) * self.aug_p))
            mask_pos  = random.sample(eligible, min(n_mask, len(eligible)))
            new_ids   = ids[:]
            for pos in mask_pos:
                new_ids[pos] = self.mask_id

            input_tensor = torch.tensor([new_ids]).to(self.device)
            with torch.no_grad():
                logits = self.model(input_tensor).logits[0]  # (seq_len, vocab)

            for pos in mask_pos:
                top_ids = logits[pos].topk(self.top_k + 1).indices.tolist()
                # Pick first candidate that differs from original token
                for tid in top_ids:
                    if tid != ids[pos] and tid not in self.special:
                        new_ids[pos] = tid
                        break

            aug_text = self.tok.decode(new_ids, skip_special_tokens=True).strip()
            results.append(aug_text if aug_text else text)
        return results


# ── Quality filter ────────────────────────────────────────────────────────────
def filter_synthetics(synth_df: pd.DataFrame, original_texts: set) -> pd.DataFrame:
    before = len(synth_df)
    synth_df = synth_df[~synth_df["text"].isin(original_texts)]
    synth_df = synth_df[synth_df["text"].str.strip().str.len() >= 20]
    synth_df = synth_df.drop_duplicates(subset=["text"])
    dropped = before - len(synth_df)
    if dropped:
        print(f"  Quality filter removed {dropped} rows (duplicates / empty).")
    return synth_df.reset_index(drop=True)


# ── Main augmentation ─────────────────────────────────────────────────────────
def generate_synthetic_positives(pos_df: pd.DataFrame, args, device) -> pd.DataFrame:
    rng         = np.random.default_rng(args.seed)
    all_rows    = []
    id_counter  = 0

    def _append_rows(aug_texts, source_df):
        nonlocal id_counter
        for orig_row, aug_text in zip(source_df.itertuples(index=False), aug_texts):
            all_rows.append({
                "article_id":        SYNTH_ID_OFFSET + id_counter,
                "text":              aug_text,
                "context":           orig_row.context,
                "label":             1,
                "matched_gold_pred": orig_row.matched_gold_pred,
                "source":            orig_row.source,
                "is_synthetic":      True,
            })
            id_counter += 1

    texts = pos_df["text"].tolist()

    # ── Pass 1 & 2: Back-translation ──────────────────────────────────────────
    if not args.skip_backtranslation:
        print("[Pass 1] Back-translation en→de→en …")
        bt_de = BackTranslator(MARIAN_EN_DE, MARIAN_DE_EN, device)
        _append_rows(bt_de.translate(texts), pos_df)
        del bt_de  # free GPU memory before loading next model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print("[Pass 2] Back-translation en→fr→en …")
        bt_fr = BackTranslator(MARIAN_EN_FR, MARIAN_FR_EN, device)
        _append_rows(bt_fr.translate(texts), pos_df)
        del bt_fr
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print("[Pass 1 & 2] Back-translation skipped (--skip-backtranslation).")

    # ── Pass 3: BERT MLM substitution (conservative) ─────────────────────────
    print("[Pass 3] BERT MLM substitution (aug_p=0.15) …")
    bert_aug = BertMLMAugmenter(aug_p=0.15, device=device)
    _append_rows(bert_aug.augment(texts), pos_df)

    # ── Pass 4: EDA synonym replacement ───────────────────────────────────────
    print("[Pass 4] EDA synonym replacement (aug_p=0.15) …")
    aug4 = [eda_synonym_replace(t, aug_pct=0.15, rng=rng) for t in texts]
    _append_rows(aug4, pos_df)

    # ── Pass 5: BERT MLM substitution (aggressive) ───────────────────────────
    print("[Pass 5] BERT MLM substitution (aug_p=0.25) …")
    bert_aug_high = BertMLMAugmenter(aug_p=0.25, device=device)
    _append_rows(bert_aug_high.augment(texts), pos_df)

    return pd.DataFrame(all_rows)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load source data (never modify this file)
    train_df = pd.read_csv("data/train.csv")
    train_df["is_synthetic"] = False

    pos_df = train_df[train_df["label"] == 1].reset_index(drop=True)
    neg_count = (train_df["label"] == 0).sum()
    print(f"Source  →  positives: {len(pos_df)}  |  negatives: {neg_count}")
    print(f"Target synthetic positives: {args.target}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Generate
    synth_df = generate_synthetic_positives(pos_df, args, device)

    # Quality filter
    original_texts = set(train_df["text"].tolist())
    synth_df = filter_synthetics(synth_df, original_texts)

    # Trim or warn if we're far from target
    if len(synth_df) > args.target:
        synth_df = synth_df.sample(n=args.target, random_state=args.seed).reset_index(drop=True)
        print(f"  Trimmed to target: {args.target} synthetic rows.")
    elif len(synth_df) < args.target * 0.85:
        print(f"  Warning: generated {len(synth_df)} rows, below 85% of target {args.target}.")

    # Combine and shuffle
    augmented_df = pd.concat([train_df, synth_df], ignore_index=True)
    augmented_df = augmented_df.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    # Report
    total_pos = int(augmented_df["label"].sum())
    total_neg = int((augmented_df["label"] == 0).sum())
    print(f"\n{'─'*55}")
    print(f"Augmented dataset: {len(augmented_df):,} rows")
    print(f"  Positives:  {total_pos:,}  ({total_pos / len(augmented_df) * 100:.1f}%)")
    print(f"  Negatives:  {total_neg:,}  ({total_neg / len(augmented_df) * 100:.1f}%)")
    print(f"  Ratio neg:pos = 1:{total_neg / total_pos:.2f}")
    print(f"  Synthetic rows: {int(augmented_df['is_synthetic'].sum()):,}")
    print(f"{'─'*55}")

    # Leakage check against val/test
    for split_name, split_path in [("val", "data/val.csv"), ("test", "data/test.csv")]:
        if os.path.exists(split_path):
            split_texts = set(pd.read_csv(split_path)["text"].tolist())
            overlap = set(synth_df["text"].tolist()) & split_texts
            if overlap:
                print(f"  WARNING: {len(overlap)} synthetic texts found in {split_name} split!")
            else:
                print(f"  Leakage check ({split_name}): clean.")

    # Save
    out_path = args.out
    augmented_df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
