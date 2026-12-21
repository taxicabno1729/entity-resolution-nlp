#!/usr/bin/env python3
"""Entity-resolution evaluation -> results.json + pr_curves.csv.

Stratified 60/40 train/test split by pair type; thresholds (F1 and the 95%
precision floor) are selected on train only and reported on test.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import (
    best_threshold,
    confusion,
    from_predictions,
    pr_points,
    recall_at_precision,
    roc_auc,
)
from src.normalize import prefix_keys, soundex_keys
from src.semantic import load_model, score_pairs
from src.similarity import CharNgramTfidf, jaro_winkler_similarity, token_sort_similarity

DATA = Path("data/entity_pairs.csv")
OUT = Path("results.json")
PR = Path("pr_curves.csv")
SEED = 21
TEST_FRACTION = 0.4
PRECISION_FLOOR = 0.95


def split_pairs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified by pair_type so every variant/negative type is in both splits."""
    rng = np.random.default_rng(SEED)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for _, grp in df.groupby("pair_type", sort=True):
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = int(round(len(idx) * TEST_FRACTION))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return (
        df.loc[sorted(train_idx)].reset_index(drop=True),
        df.loc[sorted(test_idx)].reset_index(drop=True),
    )


def _scores(name: str, train: pd.DataFrame, test: pd.DataFrame, tfidf: CharNgramTfidf):
    if name == "token_sort_ratio":
        f = token_sort_similarity
    elif name == "jaro_winkler":
        f = jaro_winkler_similarity
    elif name == "tfidf_char_ngram":
        return (
            tfidf.score_pairs(train["name_a"].tolist(), train["name_b"].tolist()),
            tfidf.score_pairs(test["name_a"].tolist(), test["name_b"].tolist()),
        )
    else:
        raise ValueError(name)
    return (
        np.array([f(a, b) for a, b in zip(train["name_a"], train["name_b"])], dtype=float),
        np.array([f(a, b) for a, b in zip(test["name_a"], test["name_b"])], dtype=float),
    )


def evaluate_method(
    name: str,
    train_scores: np.ndarray,
    test_scores: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    chosen = best_threshold(train_scores, y_train)
    test_at = confusion(test_scores, y_test, chosen["threshold"])
    rp = recall_at_precision(train_scores, y_train, PRECISION_FLOOR)
    recall_at = None
    if rp is not None:
        oos = confusion(test_scores, y_test, rp["threshold"])
        recall_at = {
            "threshold": round(rp["threshold"], 4),
            "train_precision": rp["precision"],
            "train_recall": rp["recall"],
            "test_precision": oos["precision"],
            "test_recall": oos["recall"],
        }
    return {
        "threshold": round(chosen["threshold"], 4),
        "train": {"precision": chosen["precision"], "recall": chosen["recall"], "f1": chosen["f1"]},
        "test": {
            "precision": test_at["precision"],
            "recall": test_at["recall"],
            "f1": test_at["f1"],
            "roc_auc": round(roc_auc(test_scores, y_test), 4),
        },
        "recall_at_95pct_precision": recall_at,
        "_test_scores": test_scores,
    }


def blocking_analysis(df: pd.DataFrame, key_fn) -> dict:
    names = sorted(set(df["name_a"]) | set(df["name_b"]))
    buckets: dict[str, list[str]] = defaultdict(list)
    for nm in names:
        for k in key_fn(nm):
            buckets[k].append(nm)
    candidates: set[tuple[str, str]] = set()
    for bucket in buckets.values():
        if len(bucket) > 1:
            for a, b in combinations(sorted(bucket), 2):
                candidates.add((a, b))
    total = len(names) * (len(names) - 1) // 2
    pos = df[df["label"] == 1]
    hit = sum(bool(key_fn(a) & key_fn(b)) for a, b in zip(pos["name_a"], pos["name_b"]))
    return {
        "scheme": key_fn.__name__,
        "unique_names": len(names),
        "all_pairs": total,
        "candidate_pairs": len(candidates),
        "pair_reduction": round(1.0 - len(candidates) / total, 4) if total else 0.0,
        "blocking_recall": round(hit / len(pos), 4) if len(pos) else 0.0,
        "missed_positive_pairs": int(len(pos) - hit),
    }


def error_analysis(test: pd.DataFrame, scores: np.ndarray, threshold: float, method: str) -> dict:
    y = test["label"].to_numpy()
    pred = np.asarray(scores) >= threshold
    fn = test[(y == 1) & (~pred)]
    fp = test[(y == 0) & pred]
    with_score = test.assign(_score=np.round(scores, 4))

    def examples(frame: pd.DataFrame) -> list[dict]:
        out = []
        for _, r in frame.head(5).iterrows():
            out.append(
                {
                    "name_a": r["name_a"], "name_b": r["name_b"],
                    "pair_type": r["pair_type"], "score": float(r["_score"]),
                }
            )
        return out

    fn_frame = with_score.loc[fn.index]
    fp_frame = with_score.loc[fp.index]
    return {
        "method": method,
        "threshold": round(float(threshold), 4),
        "fn_count": int(len(fn)),
        "fp_count": int(len(fp)),
        "fn_by_pair_type": dict(sorted(Counter(fn["pair_type"]).items())),
        "fp_by_pair_type": dict(sorted(Counter(fp["pair_type"]).items())),
        "fn_examples": examples(fn_frame),
        "fp_examples": examples(fp_frame),
    }


def main() -> int:
    df = pd.read_csv(DATA)
    train, test = split_pairs(df)
    y_train = train["label"].to_numpy()
    y_test = test["label"].to_numpy()

    tfidf = CharNgramTfidf(min_n=3, max_n=5).fit(
        train["name_a"].tolist() + train["name_b"].tolist()
    )

    methods: dict[str, dict] = {}
    score_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pr_rows = []

    def recall_by_type(scores: np.ndarray, threshold: float) -> dict:
        pred = np.asarray(scores) >= threshold
        y = test["label"].to_numpy()
        types = test["pair_type"].to_numpy()
        return {
            t: round(float(pred[(types == t) & (y == 1)].mean()), 4)
            for t in sorted(set(types[y == 1]))
        }

    for name in ("token_sort_ratio", "jaro_winkler", "tfidf_char_ngram"):
        tr_s, te_s = _scores(name, train, test, tfidf)
        score_store[name] = (tr_s, te_s)
        methods[name] = evaluate_method(name, tr_s, te_s, y_train, y_test)
        methods[name]["test"]["recall_by_pair_type"] = recall_by_type(te_s, methods[name]["threshold"])
        for pt in pr_points(te_s, y_test):
            pr_rows.append({"method": name, "threshold": pt["threshold"],
                            "precision": pt["precision"], "recall": pt["recall"]})

    st_meta = {"available": False, "reason": None}
    model, reason = load_model()
    if model is None:
        st_meta["reason"] = reason
    else:
        try:
            tr_s = score_pairs(train["name_a"].tolist(), train["name_b"].tolist(), model)
            te_s = score_pairs(test["name_a"].tolist(), test["name_b"].tolist(), model)
            score_store["sentence_transformer"] = (tr_s, te_s)
            methods["sentence_transformer"] = evaluate_method(
                "sentence_transformer", tr_s, te_s, y_train, y_test
            )
            methods["sentence_transformer"]["test"]["recall_by_pair_type"] = recall_by_type(
                te_s, methods["sentence_transformer"]["threshold"]
            )
            st_meta = {"available": True, "reason": None, "model": "all-MiniLM-L6-v2"}
            for pt in pr_points(te_s, y_test):
                pr_rows.append({"method": "sentence_transformer", "threshold": pt["threshold"],
                                "precision": pt["precision"], "recall": pt["recall"]})
        except Exception as exc:
            st_meta["reason"] = f"scoring failed ({type(exc).__name__}: {str(exc)[:120]})"

    # ---- hybrid: lexical precision + semantic recall, both thresholds from train ----
    hybrid = None
    if "sentence_transformer" in methods:
        tr_ts, te_ts = score_store["token_sort_ratio"]
        tr_st, te_st = score_store["sentence_transformer"]
        t_ts = float(methods["token_sort_ratio"]["threshold"])
        rp = recall_at_precision(tr_st, y_train, PRECISION_FLOOR)
        if rp is not None:
            t_st = float(rp["threshold"])
            tr_pred = (tr_ts >= t_ts) | (tr_st >= t_st)
            te_pred = (te_ts >= t_ts) | (te_st >= t_st)
            hybrid = {
                "rule": "token_sort_ratio >= t_ts OR sentence_transformer >= t_st",
                "thresholds": {
                    "token_sort_ratio": round(t_ts, 4),
                    "sentence_transformer": round(t_st, 4),
                },
                "selection": "t_ts is the train F1-optimal token-sort threshold; t_st is the "
                             "train threshold reaching 95% precision for the bi-encoder; "
                             "no test labels used",
                "train": from_predictions(tr_pred, y_train),
                "test": from_predictions(te_pred, y_test),
            }

    best_name = max(methods, key=lambda k: methods[k]["test"]["f1"])
    best_test_scores = methods[best_name].pop("_test_scores")
    for m in methods.values():
        m.pop("_test_scores", None)

    blocking = {
        "token_prefix3": blocking_analysis(df, prefix_keys),
        "soundex_per_token": blocking_analysis(df, soundex_keys),
    }

    results = {
        "config": {
            "seed": SEED,
            "test_fraction": TEST_FRACTION,
            "precision_floor": PRECISION_FLOOR,
            "split": "stratified by pair_type, 60/40; thresholds chosen on train only",
            "normalisation": "accent-fold, lowercase, punctuation->space, drop legal suffixes "
                             "(ltd limited llc gmbh inc plc co corp), & -> and, intl -> international",
            "tfidf": "char 3-5 grams of normalised names, IDF fit on train names only",
        },
        "dataset": {
            "n_pairs": int(len(df)),
            "n_matches": int(df["label"].sum()),
            "n_non_matches": int((1 - df["label"]).sum()),
            "match_rate": round(float(df["label"].mean()), 4),
            "pair_type_counts": dict(sorted(Counter(df["pair_type"]).items())),
        },
        "split": {"train": int(len(train)), "test": int(len(test))},
        "methods": methods,
        "best_method": best_name,
        "hybrid": hybrid,
        "sentence_transformer": st_meta,
        "blocking": blocking,
        "error_analysis": error_analysis(test, best_test_scores, methods[best_name]["threshold"], best_name),
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    with PR.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "threshold", "precision", "recall"])
        w.writeheader()
        w.writerows(pr_rows)

    print(f"wrote {OUT} and {PR}")
    print(f"  pairs {len(df)}  train {len(train)} / test {len(test)}  ({results['dataset']['match_rate']:.1%} matches)")
    for name, m in methods.items():
        t = m["test"]
        rp = m["recall_at_95pct_precision"]
        rp_s = f"{rp['test_recall']:.3f}@{rp['test_precision']:.3f}" if rp else "n/a"
        print(f"  {name:22s} thr={m['threshold']:.3f}  test P={t['precision']:.3f} R={t['recall']:.3f} "
              f"F1={t['f1']:.3f} AUC={t['roc_auc']:.3f}  recall@95P={rp_s}")
    print(f"  best={best_name}")
    if hybrid:
        ht = hybrid["test"]
        print(f"  hybrid OR test P={ht['precision']:.3f} R={ht['recall']:.3f} F1={ht['f1']:.3f} FP={ht['fp']}")
    for k, b in blocking.items():
        print(f"  blocking {k}: reduction {b['pair_reduction']:.1%}  recall {b['blocking_recall']:.3f} "
              f"(missed {b['missed_positive_pairs']})")
    print(f"  sentence_transformer available={st_meta['available']} reason={st_meta['reason']}")
    print(f"  errors: FN {results['error_analysis']['fn_count']} FP {results['error_analysis']['fp_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
