"""Structural checks for the sealed Spanish text set. No parser or model imports."""

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest

FILE = Path(__file__).with_name("quoted_blind") / "cases.tsv"
SHA256 = "abec0b03b555d398ecac7e734d081101b848bfa6f61c2ccad7f7d54ea1f486d9"
PLAN = {
    ("negated", "silent"): 20,
    ("recalled", "silent"): 20,
    ("quoted", "no_effect"): 7,
    ("withdrawn", "no_effect"): 7,
    ("recipient", "no_effect"): 7,
    ("conditional", "no_effect"): 7,
    ("polite", "on"): 8,
    ("polite", "off"): 8,
    ("clock", "query"): 12,
}
PUNCTUATION_PAIRS = {
    ("qb077", "qb079"),
    ("qb078", "qb080"),
    ("qb081", "qb083"),
    ("qb082", "qb084"),
}


def _records(raw: bytes) -> list[tuple[str, str, str, str]]:
    text = raw.decode("utf-8")
    assert text.endswith("\n") and "\r" not in text
    assert unicodedata.is_normalized("NFC", text)
    rows = []
    for number, line in enumerate(text[:-1].split("\n"), 1):
        cells = line.split("\t")
        assert len(cells) == 4
        key, group, expected, phrase = cells
        assert key == f"qb{number:03d}"
        assert (group, expected) in PLAN
        assert phrase and phrase.isprintable()
        assert phrase == " ".join(phrase.split())
        rows.append((key, group, expected, phrase))
    assert Counter((group, expected) for _, group, expected, _ in rows) == PLAN
    return rows


def _tokens(phrase: str) -> tuple[str, ...]:
    decomposed = unicodedata.normalize("NFD", phrase.casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return tuple(re.findall(r"[a-z]+", plain))


def _check_variants(rows: list[tuple[str, str, str, str]]) -> None:
    assert len({phrase.casefold() for *_, phrase in rows}) == len(rows)
    variants = defaultdict(list)
    for key, group, expected, phrase in rows:
        tokens = _tokens(phrase)
        assert tokens
        variants[tokens].append((key, group, expected))
    assert {
        tuple(k for k, _, _ in v) for v in variants.values() if len(v) > 1
    } == PUNCTUATION_PAIRS
    for copies in variants.values():
        if len(copies) > 1:
            assert {(g, e) for _, g, e in copies} == {("polite", "off")}


def test_frozen_bytes_and_format():
    raw = FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256
    assert len(_records(raw)) == 96


def test_only_declared_punctuation_variants_share_tokens():
    _check_variants(_records(FILE.read_bytes()))


@pytest.mark.parametrize("direction", ("on", "off"))
def test_direct_requests_balance_name_and_courtesy_punctuation(direction):
    # Structural controls on the fixture, not a copy of the intent grammar.
    rows = _records(FILE.read_bytes())
    controls = Counter()
    for _, _, expected, phrase in rows:
        if expected != direction:
            continue
        body, separator, tail = phrase.partition(". ")
        assert separator and body.startswith(("Nexa ", "Nexa, "))
        assert body.endswith(" la luz")
        controls[body.startswith("Nexa, "), tail.removesuffix(".").casefold()] += 1
    assert controls == {
        (comma, suffix): 2
        for comma in (True, False)
        for suffix in ("por favor", "porfa")
    }


@pytest.mark.parametrize(
    ("before", "after"),
    (
        (b"qb001", b"qb002"),
        (b"qb002", b"\xef\xbb\xbfqb002"),
        (b"\n", b"\r\n"),
        (b"\t", b"\t\t"),
        (b"\tsilent\t", b"\tno_effect\t"),
        (b"\tquery\t", b"\tquery\t "),
        (b"\ton\t", b"\ton\t\xe2\x80\x8b"),
    ),
)
def test_malformed_rows_fail_even_without_the_digest(before, after):
    raw = FILE.read_bytes()
    assert before in raw
    with pytest.raises(AssertionError):
        _records(raw.replace(before, after, 1))


def test_lost_case_or_final_newline_fails_even_without_the_digest():
    raw = FILE.read_bytes()
    for truncated in (raw[:-1], raw.rsplit(b"\n", 2)[0] + b"\n"):
        with pytest.raises(AssertionError):
            _records(truncated)


def test_same_words_in_noncanonical_unicode_fail_even_without_the_digest():
    raw = FILE.read_bytes()
    decomposed = unicodedata.normalize("NFD", raw.decode("utf-8")).encode("utf-8")
    assert raw != decomposed
    with pytest.raises(AssertionError):
        _records(decomposed)


def test_cross_class_copy_with_new_punctuation_is_detected():
    rows = _records(FILE.read_bytes())
    first = rows[0]
    assert first[2] != rows[-1][2]
    rows[0] = (*first[:3], rows[-1][3].upper() + "!")
    with pytest.raises(AssertionError):
        _check_variants(rows)
