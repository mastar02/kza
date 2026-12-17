"""Synthetic CTC paths and decision boundaries. No model, clips or actions."""

import math
import re
from dataclasses import FrozenInstanceError, astuple, fields
from itertools import groupby, product

import numpy as np
import pytest

from nexa_ml.literal_probe import LiteralReading, _masses, _reading

TOKENS = "_^$?|'-abcdefghijklmnopqrstuvwxyzáéíñóöúü"
LANGUAGE = re.compile(
    r"\|?n[eé](?:x|cs|ks)[aá]\|(prend[eé]|encend[eé]|apag[aá])\|(la\|luz|el\|escritorio)\|?"
)


def frames(*steps):
    p = np.zeros((len(steps), 41), np.float32)
    for t, choices in enumerate(steps):
        for i, symbol in enumerate(choices, 1):
            p[t, TOKENS.index(symbol)] = i
    p /= p.sum(axis=1, keepdims=True)
    return p


def oracle(p):
    # Enumerate sparse paths, collapse by ID *before* removing blanks.
    weights = [[] for _ in range(4)]
    supports = [[(j, v / math.fsum(row)) for j, v in enumerate(row) if v] for row in p.tolist()]
    for path in product(*supports):
        indices, values = zip(*path, strict=True)
        spelling = "".join(TOKENS[j] for j, _ in groupby(indices) if j)
        match = LANGUAGE.fullmatch(spelling)
        if match:
            verb, noun = match.groups()
            weights[2 * noun.startswith("el") + verb.startswith("apag")].append(math.prod(values))
    return tuple(map(math.fsum, weights))


def test_all_spellings_are_complete_and_labels_are_in_wire_order():
    count = 0
    for prefix, vowel, middle, end, verb, noun, suffix in product(
        ("", "|"),
        ("é", "e"),
        ("x", "cs", "ks"),
        ("a", "á"),
        ("prende", "prendé", "encende", "encendé", "apaga", "apagá"),
        ("la|luz", "el|escritorio"),
        ("", "|"),
    ):
        p = frames(*f"{prefix}n{vowel}{middle}{end}|{verb}|{noun}{suffix}")
        label = 1 + 2 * noun.startswith("el") + verb.startswith("apag")
        masses = _masses(p)
        assert masses == tuple(float(i == label) for i in range(1, 5))
        assert _reading(5121, masses) == LiteralReading(5121, label, 3)
        count += 1
    assert count == 576


@pytest.mark.parametrize(
    "steps",
    [
        ("_|", "n", "_n", "n_", "eé", "xk", "_s", "aá", "|", *"prendé|la|luz"),
        (*"nexa|", *map("".join, zip("prende", "apaga_", strict=True)), *"|la|luz"),
        (*"nexa|apaga|", *map("".join, zip("la|luz_______", "el|escritorio", strict=True))),
        (*"nexa|apaga|la|luz", "z|_", "_|", "_|", "|'?", "n_", "o_"),
        ("^$?n", *"exa|aaa_paga|la|luuzz"),
    ],
)
def test_sparse_paths_match_independent_full_enumeration(steps):
    p = frames(*steps)
    old = p.copy()
    p.flags.writeable = False
    result = _masses(p)
    assert all(type(x) is float for x in result)
    assert result == pytest.approx(oracle(p), rel=1e-12, abs=0.0)
    assert np.array_equal(p, old)


@pytest.mark.parametrize(
    "spelling",
    (
        "dijo|nexa|apaga|la|luz",
        "nexa|no|apagues|la|luz",
        "nexa|apaga|la|luz|mejor|no",
        "nexa|prende|el|escritorio|y|la|luz",
        "nexa|apaga|la|luz|_|",
        "nexa|_|apaga|la|luz",
        "nexa|apaga|la|luz_z",
        "nexa|apaga|la|lu",
        "nexa|apaga|la|lúz",
        "alexa|apaga|la|luz",
        "nexaprende|la|luz",
        "prende|la|luz",
        "_",
        "?",
        "nexa",
    ),
)
def test_no_skipping_words_or_terminal_id(spelling):
    assert _masses(frames(*spelling)) == (0.0,) * 4


def test_absolute_mass_includes_special_tokens_and_tail():
    p = frames(*"nexa|apaga|la|luz", *(["_$"] * 20))
    m = _masses(p)
    assert m[1] == pytest.approx((1 / 3) ** 20, rel=1e-12, abs=0.0)
    assert _reading(112000, m) == LiteralReading(112000, 0, 0)


@pytest.mark.parametrize(
    "p",
    [
        None,
        np.ones((0, 41), np.float32),
        np.ones((513, 41), np.float32),
        frames(*"nexa").astype(np.float64),
        frames(*"nexa")[:, :-1],
        frames(*"nexa")[::2],
        frames(*"nexa") * 0.8,
        -frames(*"nexa"),
        np.full((8, 41), np.nan, np.float32),
    ],
)
def test_bad_posteriors_rejected(p):
    with pytest.raises(ValueError):
        _masses(p)


@pytest.mark.parametrize(
    "masses,label,band",
    [
        ((0.1, 0.0, 0.0, 0.0), 1, 3),
        ((0.0, math.nextafter(0.1, 0), 0.0, 0.0), 2, 2),
        ((0.0, 0.0, 0.01, 0.0), 3, 2),
        ((0.0, 0.0, 0.0, math.nextafter(0.01, 0)), 4, 1),
        ((0.0001, 0.0, 0.0, 0.0), 1, 1),
        ((0.0, math.nextafter(0.0001, 0), 0.0, 0.0), 0, 0),
        ((0.5, 0.0625, 0.03125, 0.03125), 0, 0),
        ((math.nextafter(0.5, 1), 0.0625, 0.03125, 0.03125), 1, 3),
        ((0.4, 0.04, 0.04, 0.04), 0, 0),
        ((0.35, 0.35, 0.0, 0.0), 0, 0),
        ((0.0, 0.0, 0.0, 0.0), 0, 0),
    ],
)
def test_strict_four_times_all_rivals_and_inclusive_absolute_floors(masses, label, band):
    result = _reading(5120, masses)
    assert [field.name for field in fields(result)] == ["samples", "label", "band"]
    assert astuple(result) == (5120, label, band)
    assert all(type(v) is int for v in astuple(result))
    with pytest.raises(FrozenInstanceError):
        result.band = 4
