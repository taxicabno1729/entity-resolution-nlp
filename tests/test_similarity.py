"""Similarity baselines on known inputs."""
import numpy as np

from src.similarity import (
    CharNgramTfidf,
    jaro_winkler_similarity,
    token_sort_similarity,
)


def test_token_sort_identical_and_order_invariant():
    assert token_sort_similarity("Acme Ltd", "Acme") == 1.0
    assert token_sort_similarity("Smith, John", "John Smith") == 1.0
    assert token_sort_similarity("José García", "Jose Garcia") == 1.0


def test_token_sort_low_for_different_names():
    assert token_sort_similarity("John Smith", "William Okafor") < 0.5
    assert token_sort_similarity("Northwind Trading", "Globex Logistics") < 0.5


def test_token_sort_handles_nickname_only_partially():
    # different given name -> similar but not 1.0
    s = token_sort_similarity("William Johnson", "Bill Johnson")
    assert 0.5 < s < 1.0


def test_jaro_winkler_reference_values():
    assert abs(jaro_winkler_similarity("MARTHA", "MARHTA") - 0.961) < 0.002
    assert abs(jaro_winkler_similarity("DIXON", "DICKSONX") - 0.813) < 0.002
    assert jaro_winkler_similarity("Acme Ltd", "Acme") == 1.0


def test_tfidf_identical_is_one():
    model = CharNgramTfidf().fit(["Acme Trading Ltd", "Globex Logistics Inc", "John Smith"])
    v = model.vector("Acme Trading Ltd")
    assert abs(model.cosine(v, v) - 1.0) < 1e-9
    assert abs(model.score_pairs(["Acme Trading Ltd"], ["Acme Trading"])[0] - 1.0) < 1e-9


def test_tfidf_disjoint_is_near_zero():
    model = CharNgramTfidf().fit(["Acme Trading", "Zephyr Quantum"])
    assert model.score_pairs(["Acme Trading"], ["Zephyr Quantum"])[0] < 0.3


def test_tfidf_unknown_tokens_score_zero():
    model = CharNgramTfidf().fit(["Acme Trading"])
    assert model.vector("Xylophone Quartet") == {}
    assert model.score_pairs(["Acme Trading"], ["Xylophone Quartet"])[0] == 0.0


def test_tfidf_idf_uses_only_fit_names():
    a = CharNgramTfidf().fit(["Acme Trading", "Globex"])
    b = CharNgramTfidf().fit(["Acme Trading", "Globex"])
    assert a.idf == b.idf
    # a name never seen in fit cannot create vocabulary
    c = CharNgramTfidf().fit(["Acme Trading"])
    assert c.vector("Zephyr Quantum") == {}
