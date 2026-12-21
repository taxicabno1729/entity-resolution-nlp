"""Metric maths on synthetic scores."""
import numpy as np

from src.metrics import (
    best_threshold,
    confusion,
    from_predictions,
    recall_at_precision,
    roc_auc,
)


def test_confusion_counts_and_rates():
    s = np.array([0.9, 0.8, 0.3, 0.2])
    y = np.array([1, 0, 1, 0])
    c = confusion(s, y, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
    assert c["precision"] == c["recall"] == c["f1"] == 0.5


def test_best_threshold_picks_perfect_separation():
    s = np.array([0.9, 0.8, 0.4, 0.3])
    y = np.array([1, 1, 0, 0])
    b = best_threshold(s, y)
    assert b["threshold"] == 0.8
    assert b["precision"] == b["recall"] == b["f1"] == 1.0


def test_best_threshold_tie_breaks_to_lower_threshold():
    # thresholds 0.9 and 0.3 both hit F1 = 0.6667; the lower one (higher recall) wins
    s = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    y = np.array([1, 0, 0, 1, 0])
    b = best_threshold(s, y)
    assert b["threshold"] == 0.3
    assert b["f1"] == 0.6667


def test_roc_auc_perfect_reversed_and_ties():
    s = np.array([0.9, 0.8, 0.2, 0.1])
    y = np.array([1, 1, 0, 0])
    assert roc_auc(s, y) == 1.0
    assert roc_auc(-s, y) == 0.0
    assert roc_auc(np.zeros(4), y) == 0.5


def test_recall_at_precision_floor():
    s = np.array([0.95, 0.9, 0.85, 0.2])
    y = np.array([1, 1, 0, 0])
    rp = recall_at_precision(s, y, min_precision=0.95)
    assert rp is not None
    assert rp["precision"] == 1.0 and rp["recall"] == 1.0
    assert rp["threshold"] == 0.9


def test_recall_at_precision_returns_none_when_unreachable():
    s = np.array([0.5, 0.5])
    y = np.array([1, 0])
    assert recall_at_precision(s, y, min_precision=0.95) is None


def test_from_predictions_matches_confusion():
    pred = np.array([True, True, False, False])
    y = np.array([1, 0, 1, 0])
    m = from_predictions(pred, y)
    c = confusion(pred.astype(float), y, 0.5)
    for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1"):
        assert m[k] == c[k]
