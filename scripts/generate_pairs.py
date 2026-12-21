#!/usr/bin/env python3
"""Generate a labelled entity-pair fixture (deterministic, synthetic).

600 pairs: 320 positive matches across 8 variant types, 280 negatives across
4 hard-negative types. Names are synthetic combinations; no real people or
companies are represented.

    python3 scripts/generate_pairs.py
"""
from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

import numpy as np

OUT = Path("data/entity_pairs.csv")
SEED = 21
N_POS_PER_TYPE = 40

STEMS = [
    "Northwind", "Globex", "Initech", "Umbrella", "Stark", "Wayne", "Cyberdyne",
    "Soylent", "Tyrell", "Aperture", "Vandelay", "Hooli", "Oscorp", "Acme",
    "Zenith", "Meridian", "Halcyon", "Evergreen",
]
BIZ = [
    "Trading", "Holdings", "Logistics", "Capital", "Partners", "Systems",
    "International", "Ventures",
]
SUFFIXES = ["Ltd", "Limited", "LLC", "GmbH", "Inc", "PLC", "Co", "Corp"]
FIRSTS = [
    "John", "Jane", "Michael", "Elizabeth", "Robert", "William", "José", "Zoë",
    "François", "Jürgen", "Łukasz", "Aleksandr", "Mohammed", "Sergei",
    "Katherine", "Margaret", "Thomas", "Daniel", "Sofia", "Andrés", "James",
    "Laura", "Peter", "Hannah",
]
LASTS = [
    "Smith", "Johnson", "Müller", "García", "Nowak", "Rossi", "Dubois", "Chen",
    "Kowalski", "Ivanov", "Okafor", "Hernández", "Brennan", "Kaur", "Tanaka",
    "Alvarez",
]
NICK = {
    "William": "Bill", "Robert": "Bob", "Elizabeth": "Liz", "Michael": "Mike",
    "Margaret": "Maggie", "Katherine": "Kate", "Thomas": "Tom", "Daniel": "Dan",
}
TRANSLIT = {
    "Aleksandr": "Alexander", "Mohammed": "Muhammad", "Sergei": "Sergey",
}
POS_TYPES = [
    "legal_suffix", "punctuation", "diacritic", "initial", "nickname",
    "transliteration", "token_order", "abbreviation",
]
NEG_TYPES = ["same_surname", "same_first", "same_stem", "random"]


def strip_accents(s: str) -> str:
    s = s.replace("Ł", "L").replace("ł", "l")
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(ch)
    )


def make_company(rng: np.random.Generator) -> tuple[str, str, str]:
    return (
        str(rng.choice(STEMS)),
        str(rng.choice(BIZ)),
        str(rng.choice(SUFFIXES)),
    )


def make_person(rng: np.random.Generator) -> tuple[str, str]:
    return str(rng.choice(FIRSTS)), str(rng.choice(LASTS))


def main() -> int:
    rng = np.random.default_rng(SEED)
    rows = []
    pid = 0

    def add(a: str, b: str, label: int, ptype: str) -> None:
        nonlocal pid
        pid += 1
        rows.append(
            {"pair_id": f"{pid:04d}", "name_a": a, "name_b": b,
             "label": label, "pair_type": ptype}
        )

    # ---- positives: one variant transform per type ----
    for ptype in POS_TYPES:
        for _ in range(N_POS_PER_TYPE):
            if ptype == "legal_suffix":
                stem, biz, suffix = make_company(rng)
                a = f"{stem} {biz} {suffix}"
                b = f"{stem} {biz}" if rng.random() < 0.5 else f"{stem} {biz} Limited"
                # drop or replace instead of adding a second suffix when already Limited
                if a.endswith("Limited") and b.endswith("Limited"):
                    b = f"{stem} {biz} Ltd"
            elif ptype == "punctuation":
                stem, biz, suffix = make_company(rng)
                a = f"{stem} {biz} {suffix}"
                b = (f"{stem}-{biz} {suffix}." if rng.random() < 0.5
                     else f"{stem}, {biz}, {suffix}")
            elif ptype == "diacritic":
                while True:
                    first, last = make_person(rng)
                    if first != strip_accents(first) or last != strip_accents(last):
                        break
                a = f"{first} {last}"
                b = f"{strip_accents(first)} {strip_accents(last)}"
            elif ptype == "initial":
                first, last = make_person(rng)
                a = f"{first} {last}"
                b = f"{first[0]}. {last}"
            elif ptype == "nickname":
                first = str(rng.choice(list(NICK)))
                last = str(rng.choice(LASTS))
                a = f"{first} {last}"
                b = f"{NICK[first]} {last}"
            elif ptype == "transliteration":
                first = str(rng.choice(list(TRANSLIT)))
                last = str(rng.choice(LASTS))
                a = f"{first} {last}"
                b = f"{TRANSLIT[first]} {last}"
            elif ptype == "token_order":
                first, last = make_person(rng)
                a = f"{first} {last}"
                b = f"{last}, {first}"
            elif ptype == "abbreviation":
                stem = str(rng.choice(STEMS))
                suffix = str(rng.choice(SUFFIXES))
                a = f"{stem} International {suffix}"
                b = f"{stem} Intl {suffix}"
            add(a, b, 1, ptype)

    # ---- negatives ----
    for ptype in NEG_TYPES:
        for _ in range(N_POS_PER_TYPE):
            if ptype == "same_surname":
                last = str(rng.choice(LASTS))
                firsts = rng.choice(FIRSTS, size=2, replace=False)
                a, b = f"{firsts[0]} {last}", f"{firsts[1]} {last}"
            elif ptype == "same_stem":
                stem = str(rng.choice(STEMS))
                b1, b2 = rng.choice(BIZ, size=2, replace=False)
                s1, s2 = rng.choice(SUFFIXES, size=2, replace=False)
                a, b = f"{stem} {b1} {s1}", f"{stem} {b2} {s2}"
            elif ptype == "same_first":
                first = str(rng.choice(FIRSTS))
                lasts = rng.choice(LASTS, size=2, replace=False)
                a, b = f"{first} {lasts[0]}", f"{first} {lasts[1]}"
            else:  # random: unrelated entities
                kind = rng.random()
                if kind < 0.4:
                    st1, bi1, su1 = make_company(rng)
                    f, l = make_person(rng)
                    a, b = f"{st1} {bi1} {su1}", f"{f} {l}"
                else:
                    st1, st2 = rng.choice(STEMS, size=2, replace=False)
                    a = f"{st1} {rng.choice(BIZ)} {rng.choice(SUFFIXES)}"
                    b = f"{st2} {rng.choice(BIZ)} {rng.choice(SUFFIXES)}"
            add(a, b, 0, ptype)

    # remove duplicate unordered pairs (same pair generated from two types)
    seen = set()
    deduped = []
    for r in rows:
        key = tuple(sorted((r["name_a"], r["name_b"])))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    rows = deduped

    # shuffle so file order carries no label signal
    order = rng.permutation(len(rows))
    rows = [rows[int(i)] for i in order]
    for i, r in enumerate(rows, start=1):
        r["pair_id"] = f"{i:04d}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "name_a", "name_b", "label", "pair_type"])
        w.writeheader()
        w.writerows(rows)

    pos = sum(r["label"] for r in rows)
    print(f"wrote {OUT}: {len(rows)} pairs, {pos} matches / {len(rows) - pos} non-matches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
