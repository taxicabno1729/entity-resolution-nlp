"""Evaluation metrics for pair-similarity scores."""
from __future__ import annotations

import numpy as np


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def from_predictions(pred: np.ndarray, labels: np.ndarray) -> dict:
    """Metrics for a boolean match prediction."""
    p = np.asarray(pred, dtype=bool)
    y = np.asarray(labels, dtype=int)
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    fn = int(np.sum(~p & (y == 1)))
    tn = int(np.sum(~p & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sv = values[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U with tie correction)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = _average_ranks(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _candidates(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    return np.unique(np.round(s, 4))


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Threshold maximising F1 on the supplied (training) scores.

    Tie-break: lowest threshold (higher recall). Every candidate is an observed
    score, so the threshold is reproducible.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    best = None
    for t in _candidates(s):
        c = confusion(s, y, float(t))
        if best is None or c["f1"] > best["f1"] or (
            c["f1"] == best["f1"] and t < best["threshold"]
        ):
            best = {"threshold": float(t), **c}
    return best if best is not None else {"threshold": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}


def recall_at_precision(
    scores: np.ndarray, labels: np.ndarray, min_precision: float = 0.95
) -> dict | None:
    """Highest recall among thresholds whose precision >= min_precision.

    Returns the chosen threshold plus its precision/recall, or None if no
    threshold reaches the precision floor on these scores.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    best = None
    for t in _candidates(s):
        c = confusion(s, y, float(t))
        if c["tp"] > 0 and c["precision"] >= min_precision:
            if best is None or c["recall"] > best["recall"] or (
                c["recall"] == best["recall"] and t > best["threshold"]
            ):
                best = {"threshold": float(t), **c}
    return best


def pr_points(scores: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Precision/recall at every observed score (for the PR CSV)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    out = []
    for t in _candidates(s):
        c = confusion(s, y, float(t))
        out.append({"threshold": round(float(t), 4), "precision": c["precision"], "recall": c["recall"]})
    return out
