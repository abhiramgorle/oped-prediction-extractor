"""
Semantic chunking for LLM context enrichment.

Splits article text into topically coherent chunks using sentence embeddings
from the university endpoint, then maps each sentence to its chunk.

Fallback chain:
  1. Embedding-based (primary) — nomic-embed-text-v1.5 via university API
  2. Paragraph-window (±2 paragraphs) — if API call fails
  3. Sliding-window of 5 sentences — if article has no paragraph breaks
"""

import os
import re
import numpy as np
from openai import OpenAI
from config import API_BASE, EMBEDDING_MODEL

# Nomic Embed v1.5 task prefix for clustering / semantic similarity
_CLUSTER_PREFIX = "clustering: "


def _get_client() -> OpenAI:
    api_key = os.getenv("navigator_api", "")
    if not api_key:
        raise RuntimeError("navigator_api key not set.")
    return OpenAI(api_key=api_key, base_url=API_BASE)


def _embed_sentences(sentences: list[str]) -> np.ndarray:
    """Batch-embed sentences. Prefixes each with 'clustering: ' for nomic-embed."""
    prefixed = [_CLUSTER_PREFIX + s for s in sentences]
    resp = _get_client().embeddings.create(model=EMBEDDING_MODEL, input=prefixed)
    # resp.data is ordered to match input order
    vecs = np.array([d.embedding for d in sorted(resp.data, key=lambda x: x.index)])
    return vecs


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def _find_breakpoints(embeddings: np.ndarray, threshold: float) -> list[int]:
    """Return sentence indices where a new chunk should start."""
    n = len(embeddings)
    if n < 3:
        return []
    sims = np.array([_cosine_sim(embeddings[i], embeddings[i + 1]) for i in range(n - 1)])
    # Adaptive: always break at the bottom 25% of similarity transitions so that
    # topically-uniform articles (all high sim) still get segmented into chunks
    # rather than collapsing into one giant chunk that truncates to the first paragraph.
    adaptive = float(np.percentile(sims, 25))
    effective_threshold = max(threshold, adaptive)
    return [i + 1 for i, s in enumerate(sims) if s < effective_threshold]


def _build_chunks(sentences: list[str], breakpoints: list[int]) -> list[list[int]]:
    """Return list of chunks, each chunk is a list of sentence indices."""
    chunks = []
    start = 0
    for bp in breakpoints:
        chunks.append(list(range(start, bp)))
        start = bp
    chunks.append(list(range(start, len(sentences))))
    return chunks


def _sentence_to_chunk(sentences: list[str], chunks: list[list[int]]) -> dict[str, str]:
    """Map each sentence to its chunk text, capped at max_context_chars."""
    mapping = {}
    for chunk_indices in chunks:
        chunk_text = " ".join(sentences[i] for i in chunk_indices)
        for idx in chunk_indices:
            mapping[sentences[idx]] = chunk_text
    return mapping


def _paragraph_fallback(article_text: str, sentences: list[str], window: int = 2) -> dict[str, str]:
    """
    Split by \\n\\n, assign each sentence to a paragraph, then expand context
    ±window paragraphs. Falls back to sliding window if no paragraph breaks found.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\n+", article_text) if p.strip()]

    if len(paragraphs) < 2:
        return _sliding_window_fallback(sentences)

    mapping = {}
    for sent in sentences:
        # Find which paragraph contains this sentence
        para_idx = next(
            (i for i, p in enumerate(paragraphs) if sent in p),
            None,
        )
        if para_idx is None:
            # Substring didn't match (whitespace normalisation); pick closest
            para_idx = max(
                range(len(paragraphs)),
                key=lambda i: sum(1 for w in sent.split() if w in paragraphs[i]),
            )
        lo = max(0, para_idx - window)
        hi = min(len(paragraphs), para_idx + window + 1)
        mapping[sent] = " ".join(paragraphs[lo:hi])
    return mapping


def _sliding_window_fallback(sentences: list[str], window: int = 5) -> dict[str, str]:
    """±window/2 sentences around each sentence."""
    half = window // 2
    mapping = {}
    for i, sent in enumerate(sentences):
        lo = max(0, i - half)
        hi = min(len(sentences), i + half + 1)
        mapping[sent] = " ".join(sentences[lo:hi])
    return mapping


def get_semantic_contexts(
    article_text: str,
    sentences: list[str],
    similarity_threshold: float = 0.5,
    max_context_chars: int = 1500,
) -> dict[str, str]:
    """
    Return {sentence: semantic_context_string} for every sentence in the list.

    Tries embedding-based chunking first; falls back to paragraph window if the
    API call fails, then to a sliding window if the article has no paragraphs.
    """
    if len(sentences) < 3:
        return _paragraph_fallback(article_text, sentences)

    try:
        embeddings = _embed_sentences(sentences)
        breakpoints = _find_breakpoints(embeddings, similarity_threshold)
        chunks = _build_chunks(sentences, breakpoints)
        mapping = _sentence_to_chunk(sentences, chunks)
    except Exception as e:
        print(f"[CHUNKER] Embedding API failed ({e}); using paragraph fallback.")
        mapping = _paragraph_fallback(article_text, sentences)

    # Trim to max_context_chars
    return {s: ctx[:max_context_chars] for s, ctx in mapping.items()}
