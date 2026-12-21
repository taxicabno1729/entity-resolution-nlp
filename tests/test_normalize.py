"""Normalisation and blocking-key rules."""
from src.normalize import (
    blocking_key,
    normalise,
    prefix_keys,
    soundex_key,
    soundex_keys,
)


def test_legal_suffixes_dropped():
    assert normalise("Acme Trading Ltd.") == "acme trading"
    assert normalise("Acme Trading Limited") == "acme trading"
    assert normalise("Acme-Trading, LLC") == "acme trading"
    assert normalise("Acme Trading GmbH") == "acme trading"
    assert normalise("Acme Trading Inc") == "acme trading"
    assert normalise("Acme Trading PLC") == "acme trading"


def test_accents_folded_including_lstroke():
    assert normalise("José Müller") == "jose muller"
    assert normalise("Łukasz Nowak") == "lukasz nowak"
    assert normalise("Jürgen") == "jurgen"
    assert normalise("François") == "francois"


def test_ampersand_abbreviation_and_stopwords():
    assert normalise("Smith & Co") == "smith and"
    assert normalise("Acme Intl") == "acme international"
    assert normalise("The Acme Group") == "acme group"


def test_whitespace_collapsed():
    assert normalise("   Acme   \t Ltd  ") == "acme"
    assert normalise("") == ""


def test_nickname_and_transliteration_are_not_merged():
    # deliberately left for similarity methods to handle
    assert normalise("William Johnson") != normalise("Bill Johnson")
    assert normalise("Aleksandr Ivanov") != normalise("Alexander Ivanov")


def test_blocking_key_order_invariant_and_initial_tolerant():
    assert blocking_key("J. Smith") == blocking_key("John Smith") == "smi"
    assert blocking_key("Smith, John") == blocking_key("John Smith")
    assert blocking_key("") == ""


def test_soundex_classic_values():
    assert soundex_key("Smith") == "S530"
    assert soundex_key("Johnson") == "J525"
    assert soundex_key("") == "0000"


def test_soundex_merges_transliteration_and_prefix_keys_intersect():
    assert soundex_key("Aleksandr") == soundex_key("Alexander") == "A425"
    assert prefix_keys("Aleksandr Ivanov") & prefix_keys("Alexander Ivanov")
    assert soundex_keys("Aleksandr Ivanov") & soundex_keys("Alexander Ivanov")
