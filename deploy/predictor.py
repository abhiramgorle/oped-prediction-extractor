"""
BERT ensemble predictor — self-contained, no local imports needed.
Logic mirrors experiments/ensemble/ensemble_predict.py.
"""

import re
import functools
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import HF_MODEL_IDS, MAX_LEN, BATCH_SIZE
from chunker import get_semantic_contexts

_SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"])')


def split_sentences(text: str) -> list[str]:
    text = str(text).strip()
    if not text:
        return []
    parts = _SENT_RE.split(text)
    return [p.strip() for p in parts if len(p.strip()) >= 20]


def build_sentence_pairs(sentences: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for i, sent in enumerate(sentences):
        prev = sentences[i - 1] if i > 0 else ""
        nxt  = sentences[i + 1] if i < len(sentences) - 1 else ""
        context = " ".join(filter(None, [prev, nxt]))
        pairs.append((sent, context))
    return pairs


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
            self.texts[idx], self.contexts[idx],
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


def _get_probs(model, tokenizer, df: pd.DataFrame) -> np.ndarray:
    device = next(model.parameters()).device
    ds = PredictionDataset(df, tokenizer, MAX_LEN)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    all_probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            extra = ({"token_type_ids": batch["token_type_ids"].to(device)}
                     if "token_type_ids" in batch else {})
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, **extra)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)


@functools.lru_cache(maxsize=None)
def load_ensemble():
    """Load all 3 models once per process lifetime."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizers, models = [], []
    for hf_id in HF_MODEL_IDS:
        tok = AutoTokenizer.from_pretrained(hf_id)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            hf_id,
            torch_dtype=torch.float32,
        ).to(device)
        mdl.eval()
        tokenizers.append(tok)
        models.append(mdl)
    return tokenizers, models


# Warm the cache at import time so the first user request skips model download
_ENSEMBLE_CACHE = load_ensemble()


def run_ensemble(article_text: str, threshold: float) -> list[dict]:
    """
    Split article → run 3-model ensemble → return per-sentence results.

    Returns list of dicts:
      sentence, context, ensemble_prob, model_probs (list[3]), is_prediction
    """
    sentences = split_sentences(article_text)
    if not sentences:
        return []

    pairs = build_sentence_pairs(sentences)
    df = pd.DataFrame([
        {"text": s, "context": c, "label": 0}
        for s, c in pairs
    ])

    tokenizers, models = load_ensemble()
    per_model_probs = []
    for tok, mdl in zip(tokenizers, models):
        per_model_probs.append(_get_probs(mdl, tok, df))

    ensemble_probs = np.mean(per_model_probs, axis=0)

    sem_ctx = get_semantic_contexts(article_text, sentences)

    results = []
    for i, (sent, ctx) in enumerate(pairs):
        ep = float(ensemble_probs[i])
        results.append({
            "sentence":         sent,
            "context":          ctx,
            "semantic_context": sem_ctx.get(sent, ctx),
            "ensemble_prob":    ep,
            "model_probs":      [float(pm[i]) for pm in per_model_probs],
            "is_prediction":    ep >= threshold,
        })
    return results
