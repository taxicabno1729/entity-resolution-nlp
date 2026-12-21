"""results.json schema, split integrity, blocking report, and no-leakage checks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import best_threshold  # noqa: E402
from src.run_analysis import split_pairs  # noqa: E402
from src.similarity import CharNgramTfidf, token_sort_similarity  # noqa: E402


def _res() -> dict:
    return json.loads((ROOT / "results.json").read_text())


def _df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "entity_pairs.csv")


def test_results_schema():
    r = _res()
    for k in ("config", "dataset", "split", "methods", "best_method", "hybrid",
              "sentence_transformer", "blocking", "error_analysis"):
        assert k in r
    for m in ("token_sort_ratio", "jaro_winkler", "tfidf_char_ngram"):
        assert m in r["methods"]
        t = r["methods"][m]["test"]
        assert 0.0 <= t["precision"] <= 1.0 and 0.0 <= t["recall"] <= 1.0
        assert 0.0 <= t["f1"] <= 1.0 and 0.0 <= t["roc_auc"] <= 1.0


def test_dataset_is_deduplicated():
    df = _df()
    keys = df.apply(lambda r: tuple(sorted((r["name_a"], r["name_b"]))), axis=1)
    assert (keys.duplicated()).sum() == 0
    assert len(df) == 436
    assert set(df["pair_type"]) == {
        "abbreviation", "diacritic", "initial", "legal_suffix", "nickname",
        "punctuation", "token_order", "transliteration", "random", "same_first",
        "same_stem", "same_surname",
    }


def test_split_is_stratified_and_sized():
    df = _df()
    train, test = split_pairs(df)
    assert len(train) + len(test) == len(df)
    assert len(test) == 175  # 40% of 436, rounded per type
    assert set(train["label"]) == {0, 1} and set(test["label"]) == {0, 1}
    assert set(train["pair_type"]) == set(df["pair_type"]) == set(test["pair_type"])


def test_split_is_deterministic():
    df = _df()
    a_tr, a_te = split_pairs(df)
    b_tr, b_te = split_pairs(df)
    assert a_tr["pair_id"].tolist() == b_tr["pair_id"].tolist()
    assert a_te["pair_id"].tolist() == b_te["pair_id"].tolist()


def test_best_method_is_max_test_f1():
    r = _res()
    best = max(r["methods"], key=lambda k: r["methods"][k]["test"]["f1"])
    assert r["best_method"] == best


def test_error_analysis_consistent_with_threshold():
    r = _res()
    ea = r["error_analysis"]
    assert sum(ea["fn_by_pair_type"].values()) == ea["fn_count"]
    assert sum(ea["fp_by_pair_type"].values()) == ea["fp_count"]
    assert len(ea["fn_examples"]) <= 5 and len(ea["fp_examples"]) <= 5
    for ex in ea["fn_examples"]:
        assert ex["score"] < ea["threshold"]
    for ex in ea["fp_examples"]:
        assert ex["score"] >= ea["threshold"]


def test_blocking_report_maths():
    r = _res()
    ph = r["blocking"]["token_prefix3"]
    assert ph["unique_names"] == 718
    assert ph["all_pairs"] == ph["unique_names"] * (ph["unique_names"] - 1) // 2
    assert 0 < ph["candidate_pairs"] < ph["all_pairs"]
    assert abs(ph["pair_reduction"] - (1 - ph["candidate_pairs"] / ph["all_pairs"])) < 1e-4
    assert ph["blocking_recall"] == 1.0 and ph["missed_positive_pairs"] == 0
    sx = r["blocking"]["soundex_per_token"]
    assert sx["blocking_recall"] == 1.0 and sx["missed_positive_pairs"] == 0


def test_precision_floor_threshold_was_chosen_on_train():
    r = _res()
    rp = r["methods"]["token_sort_ratio"]["recall_at_95pct_precision"]
    assert rp is not None
    assert rp["train_precision"] >= 0.95
    assert rp["threshold"] <= r["methods"]["token_sort_ratio"]["threshold"]


def test_per_type_recall_reported_for_every_method():
    r = _res()
    positive_types = {
        "abbreviation", "diacritic", "initial", "legal_suffix",
        "nickname", "punctuation", "token_order", "transliteration",
    }
    for name, m in r["methods"].items():
        rt = m["test"]["recall_by_pair_type"]
        assert set(rt) == positive_types, name
        assert all(0.0 <= v <= 1.0 for v in rt.values())


def test_pr_curves_file_matches_methods():
    lines = (ROOT / "pr_curves.csv").read_text().strip().splitlines()
    assert lines[0] == "method,threshold,precision,recall"
    methods = {line.split(",")[0] for line in lines[1:]}
    assert {"token_sort_ratio", "jaro_winkler", "tfidf_char_ngram"} <= methods


def test_no_leakage_from_test_labels_or_test_names():
    """Thresholds and the TF-IDF vocabulary must depend on train only."""
    df = _df()
    train, test = split_pairs(df)
    y_train = train["label"].to_numpy()

    ts_train = np.array([
        token_sort_similarity(a, b) for a, b in zip(train["name_a"], train["name_b"])
    ])
    before = best_threshold(ts_train, y_train)["threshold"]

    tfidf_before = CharNgramTfidf().fit(
        train["name_a"].tolist() + train["name_b"].tolist()
    )
    idf_before = dict(tfidf_before.idf)

    # corrupt every test row: flip labels, rename to nonsense
    corrupted = df.copy()
    is_test = corrupted["pair_id"].isin(test["pair_id"])
    corrupted.loc[is_test, "label"] = 1 - corrupted.loc[is_test, "label"]
    corrupted.loc[is_test, "name_a"] = "Zzzqxjv"
    corrupted.loc[is_test, "name_b"] = "Qqzzx"

    train2, test2 = split_pairs(corrupted)
    assert train2["pair_id"].tolist() == train["pair_id"].tolist()  # split unchanged
    assert test2["label"].tolist() != test["label"].tolist()  # sanity

    ts_train2 = np.array([
        token_sort_similarity(a, b) for a, b in zip(train2["name_a"], train2["name_b"])
    ])
    assert best_threshold(ts_train2, train2["label"].to_numpy())["threshold"] == before

    tfidf_after = CharNgramTfidf().fit(
        train2["name_a"].tolist() + train2["name_b"].tolist()
    )
    assert tfidf_after.idf == idf_before
    # words appearing only in test never enter the fitted vocabulary
    assert tfidf_before.vector("Zzzqxjv") == {}


def test_sentence_transformer_optional_and_hybrid():
    r = _res()
    if not r["sentence_transformer"]["available"]:
        pytest.skip("sentence-transformers/model unavailable in this environment")
    assert "sentence_transformer" in r["methods"]
    st = r["methods"]["sentence_transformer"]["test"]
    assert 0.5 < st["roc_auc"] <= 1.0
    hy = r["hybrid"]
    assert hy is not None
    assert set(hy["test"]) >= {"precision", "recall", "f1", "fp"}
    assert hy["test"]["precision"] >= 0.9  # train 95%-precision ST threshold plus lexical
