"""Integridad textual de la segunda reserva, sin importar ni ejecutar Brain."""

import hashlib
import unicodedata
from collections import Counter
from pathlib import Path

LAB = Path(__file__).parent
FIRST = LAB / "quoted_blind" / "cases.tsv"
SECOND = LAB / "quoted_reserve" / "cases.tsv"
FIRST_SHA = "abec0b03b555d398ecac7e734d081101b848bfa6f61c2ccad7f7d54ea1f486d9"
SECOND_SHA = "19b071f2a2dc8625a1b3f78ac770e4391d145c9e4a52652cf802fb5ea0073d43"


def _rows():
    return [line.split("\t") for line in SECOND.read_bytes().decode().splitlines()]


def _key(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in folded if c.isalnum())


def test_frozen_files():
    assert hashlib.sha256(FIRST.read_bytes()).hexdigest() == FIRST_SHA
    assert hashlib.sha256(SECOND.read_bytes()).hexdigest() == SECOND_SHA


def test_canonical_tsv():
    raw = SECOND.read_bytes().decode("utf-8")
    assert unicodedata.normalize("NFC", raw) == raw
    assert raw.endswith("\n") and raw.count("\n") == 120 and "\r" not in raw
    rows = _rows()
    assert len(rows) == 120
    for index, (key, group, label, text) in enumerate(rows, 1):
        assert key == f"qr{index:03d}"
        assert group.isascii() and group.isalpha() and group.islower()
        assert label.isascii() and label.islower()
        assert text and text == text.strip() and "  " not in text, key


def test_readable_text():
    pairs = {"¿": "?", "¡": "!", "«": "»"}
    for key, group, _, text in _rows():
        assert all(c.isalpha() or c in " ,.…¿?¡!«»" for c in text), key
        expected_closers = []
        for c in text:
            if c in pairs:
                expected_closers.append(pairs[c])
            elif c in pairs.values():
                assert expected_closers and expected_closers.pop() == c, key
        assert not expected_closers, key
        subject = "hora" if group in {"clock", "recalled"} else "luz"
        assert subject in text.casefold(), key


def test_label_contract():
    assert Counter((group, label) for _, group, label, _ in _rows()) == {
        ("negated", "silent"): 24,
        ("recalled", "silent"): 24,
        ("clock", "query"): 16,
        ("quoted", "no_effect"): 8,
        ("withdrawn", "no_effect"): 8,
        ("recipient", "no_effect"): 8,
        ("conditional", "no_effect"): 8,
        ("irony", "no_effect"): 8,
        ("polite", "off"): 8,
        ("polite", "on"): 8,
    }


def test_distinct_after_folding():
    first = FIRST.read_bytes().decode("utf-8").splitlines()
    baseline = {_key(line.split("\t")[3]) for line in first}
    sample = {_key(text) for _, _, _, text in _rows()}
    assert (len(first), len(baseline)) == (96, 92)
    assert len(sample) == 120 and "" not in sample
    assert sample.isdisjoint(baseline)


def test_same_clock_request_in_different_contexts():
    rows = {key: (label, _key(text)) for key, _, label, text in _rows()}
    for recalled, asked in zip([*range(37, 46), 47, 48], range(49, 60), strict=True):
        previous_label, previous = rows[f"qr{recalled:03d}"]
        current_label, current = rows[f"qr{asked:03d}"]
        assert (previous_label, current_label) == ("silent", "query")
        assert current.startswith("nexa") and current[4:] in previous
