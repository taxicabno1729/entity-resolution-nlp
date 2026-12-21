"""Similarity baselines: token-sort fuzzy, Jaro-Winkler, char-ngram TF-IDF."""
from __future__ import annotations

import math
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

from src.normalize import normalise, sorted_tokens


def token_sort_similarity(a: str, b: str) -> float:
    """Order-insensitive string similarity: sort tokens, then SequenceMatcher."""
    x = " ".join(sorted_tokens(a))
    y = " ".join(sorted_tokens(b))
    if not x and not y:
        return 1.0
    return SequenceMatcher(None, x, y).ratio()


def _jaro(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    window = max(max(l1, l2) // 2 - 1, 0)
    m1 = [False] * l1
    m2 = [False] * l2
    matches = 0
    for i in range(l1):
        lo = max(0, i - window)
        hi = min(i + window + 1, l2)
        for j in range(lo, hi):
            if not m2[j] and s1[i] == s2[j]:
                m1[i] = m2[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t = 0
    k = 0
    for i in range(l1):
        if m1[i]:
            while not m2[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    transpositions = t / 2.0
    return (matches / l1 + matches / l2 + (matches - transpositions) / matches) / 3.0


def jaro_winkler_similarity(a: str, b: str, prefix_scale: float = 0.1) -> float:
    """Jaro-Winkler on normalised strings."""
    s1, s2 = normalise(a), normalise(b)
    j = _jaro(s1, s2)
    prefix = 0
    for x, y in zip(s1, s2):
        if x != y or prefix == 4:
            break
        prefix += 1
    return j + prefix * prefix_scale * (1.0 - j)


def _char_ngrams(norm: str, min_n: int = 3, max_n: int = 5) -> Counter:
    s = "^" + norm + "$"
    grams = Counter()
    for n in range(min_n, max_n + 1):
        for i in range(len(s) - n + 1):
            grams[s[i:i + n]] += 1
    return grams


class CharNgramTfidf:
    """TF-IDF over character 3-5 grams of normalised names. L2-normalised
    vectors; cosine is the dot product. IDF is fitted on training names only."""

    def __init__(self, min_n: int = 3, max_n: int = 5):
        self.min_n = min_n
        self.max_n = max_n
        self.idf: dict[str, float] = {}
        self.dim = 0

    def fit(self, names: list[str]) -> "CharNgramTfidf":
        norms = [normalise(n) for n in names]
        df: Counter = Counter()
        for norm in norms:
            df.update(set(_char_ngrams(norm, self.min_n, self.max_n)))
        n = len(norms)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1.0 for g, c in df.items()}
        self.dim = len(self.idf)
        return self

    def vector(self, name: str) -> dict[str, float]:
        norm = normalise(name)
        grams = _char_ngrams(norm, self.min_n, self.max_n)
        vec = {}
        for g, tf in grams.items():
            if g in self.idf:
                vec[g] = tf * self.idf[g]
        norm_l2 = math.sqrt(sum(v * v for v in vec.values()))
        if norm_l2 == 0.0:
            return {}
        return {g: v / norm_l2 for g, v in vec.items()}

    @staticmethod
    def cosine(v1: dict[str, float], v2: dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        return float(sum(v * v2.get(g, 0.0) for g, v in v1.items()))

    def score_pairs(self, a: list[str], b: list[str]) -> np.ndarray:
        cache: dict[str, dict[str, float]] = {}

        def vec(name: str) -> dict[str, float]:
            if name not in cache:
                cache[name] = self.vector(name)
            return cache[name]

        return np.array([self.cosine(vec(x), vec(y)) for x, y in zip(a, b)], dtype=float)
