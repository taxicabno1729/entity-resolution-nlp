"""Optional sentence-transformer bi-encoder similarity.

Model load is best-effort: if sentence-transformers or the model weights are
unavailable (offline CI), the analysis records `available: false` and skips.
"""
from __future__ import annotations

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_model():
    """Return (model, None) or (None, reason)."""
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # not installed
        return None, f"sentence_transformers not installed ({type(exc).__name__})"
    try:
        return SentenceTransformer(MODEL_NAME), None
    except Exception as exc:  # weights unavailable / offline
        return None, f"model unavailable ({type(exc).__name__}: {str(exc)[:120]})"


def score_pairs(a: list[str], b: list[str], model) -> np.ndarray:
    """Cosine similarity of bi-encoder embeddings for each name pair."""
    names = list(dict.fromkeys(list(a) + list(b)))
    emb = model.encode(names, normalize_embeddings=True, show_progress_bar=False)
    idx = {n: i for i, n in enumerate(names)}
    ia = np.array([idx[x] for x in a])
    ib = np.array([idx[y] for y in b])
    return np.sum(emb[ia] * emb[ib], axis=1).astype(float)
