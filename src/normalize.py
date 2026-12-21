"""Name normalisation and blocking keys for entity resolution."""
from __future__ import annotations

import unicodedata

LEGAL_SUFFIXES = {"ltd", "limited", "llc", "gmbh", "inc", "plc", "co", "corp"}
ABBREVIATIONS = {"intl": "international"}
STOPWORDS = {"the"}


def strip_accents(text: str) -> str:
    """Fold diacritics to ASCII; handles Ł/ł which NFKD does not decompose."""
    text = text.replace("Ł", "L").replace("ł", "l")
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def normalise(name: str) -> str:
    """Canonical form: accents folded, punctuation -> space, legal suffixes
    and stopwords dropped, common abbreviations expanded, whitespace collapsed."""
    s = strip_accents(name).lower().replace("&", " and ")
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    tokens = []
    for tok in s.split():
        if tok in LEGAL_SUFFIXES or tok in STOPWORDS:
            continue
        tokens.append(ABBREVIATIONS.get(tok, tok))
    return " ".join(tokens)


def tokens(name: str) -> list[str]:
    return normalise(name).split()


def sorted_tokens(name: str) -> list[str]:
    return sorted(tokens(name))


def blocking_key(name: str) -> str:
    """Block on the first 3 chars of the longest token (ties: alphabetical).

    Order-invariant (token order variants still block together) and tolerant of
    initials, since the longest token is usually the surname.
    """
    toks = tokens(name)
    if not toks:
        return ""
    longest = sorted(toks, key=lambda t: (-len(t), t))[0]
    return longest[:3]


def _soundex_token(tok: str) -> str:
    if not tok:
        return "0000"
    mapping = {
        **{c: "1" for c in "bfpv"},
        **{c: "2" for c in "cgjkqsxz"},
        **{c: "3" for c in "dt"},
        "l": "4",
        **{c: "5" for c in "mn"},
        "r": "6",
    }
    first = tok[0].upper()
    if not first.isalpha():
        return "0000"
    digits = []
    prev = mapping.get(first.lower(), "")
    for ch in tok[1:].lower():
        if ch in "aeiouyhw":
            prev = ""
            continue
        code = mapping.get(ch, "")
        if code and code != prev:
            digits.append(code)
        prev = code if code else prev
        if len(digits) == 3:
            break
    return (first + "".join(digits) + "000")[:4]


def soundex_key(name: str) -> str:
    """Phonetic blocking key: Soundex of the longest token."""
    toks = tokens(name)
    if not toks:
        return "0000"
    longest = sorted(toks, key=lambda t: (-len(t), t))[0]
    return _soundex_token(longest)


def prefix_keys(name: str, n: int = 3) -> set[str]:
    """Multi-key blocking: first n chars of every token."""
    return {t[:n] for t in tokens(name)}


def soundex_keys(name: str) -> set[str]:
    """Multi-key phonetic blocking: Soundex of every token."""
    return {_soundex_token(t) for t in tokens(name)}
