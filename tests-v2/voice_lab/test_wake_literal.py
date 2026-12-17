"""Synthetic, finite-support tests for the complete CTC path sum (WN9-L)."""

from itertools import groupby, product
import math
import re

import numpy as np
import pytest

from experiment import Invalid
from wake_literal import masses

# Independent index-to-character map. '_' stands for a CTC blank.
VOCAB = "_^$?|'-abcdefghijklmnopqrstuvwxyzáéíñóöúü"
LANGUAGE = re.compile(
    r"\|?n[eé](?:x|cs|ks)[aá]\|(prend[eé]|encend[eé]|apag[aá])\|(la\|luz|el\|escritorio)\|?"
)
ZERO = (0.0,) * 4
SHORT = "nexa|apaga|la|luz"


def _frames(*steps):
    x = np.zeros((len(steps), 41), dtype="<f4")
    for t, choices in enumerate(steps):
        weights = {c: i + 1 for i, c in enumerate(choices)}
        for c, w in weights.items():
            x[t, VOCAB.index(c)] = w / sum(weights.values())
    return x


def _enumerate(x):
    supports = []
    for row in x.tolist():
        denominator = math.fsum(row)
        supports.append([(i, p / denominator) for i, p in enumerate(row) if p])
    terms = [[], [], [], []]
    for path in product(*supports):
        ids, probs = zip(*path, strict=True)
        word = "".join(VOCAB[i] for i, _ in groupby(ids) if i)
        if match := LANGUAGE.fullmatch(word):
            verb, obj = match.groups()
            slot = 2 * int(obj == "el|escritorio") + int(verb.startswith("apag"))
            terms[slot].append(math.prod(probs))
    return tuple(map(math.fsum, terms))


def _point(slot):
    return tuple(float(i == slot) for i in range(4))


def test_all_576_spellings_and_output_order():
    covered = set()
    for a, e, x, v, verb, obj, b in product(
        ("", "|"),
        ("e", "é"),
        ("x", "cs", "ks"),
        ("a", "á"),
        ("prende", "prendé", "encende", "encendé", "apaga", "apagá"),
        ("la|luz", "el|escritorio"),
        ("", "|"),
    ):
        word = f"{a}n{e}{x}{v}|{verb}|{obj}{b}"
        slot = (0 if obj.startswith("la") else 2) + (verb in ("apaga", "apagá"))
        observed = masses(_frames(*word))
        assert observed == _point(slot)
        assert type(observed) is tuple and all(type(p) is float for p in observed)
        covered.add(word)
    assert len(covered) == 576


@pytest.mark.parametrize(
    "steps",
    [
        ("_|", "n", "_n", "_n", "eé", "xk", "_s", "aá", "|", *"apaga|la|luz"),
        (*"nexa", "|_", "_|", "_|", "a_", *"paga|la|luz", "|n_", "n_", "o_"),
        (*"nexa|apaga|la|luz", "z|_", "_|", "_|", "|'?", "n_", "o_"),
        (*"nexa|", *map("".join, zip("prende", "apaga_", strict=True)), *"|la|luz"),
        (
            *"|neksá|encendé|",
            *map("".join, zip("la|luz_______", "el|escritorio", strict=True)),
            "|",
        ),
        (*"nécsá|apagá|la|l", "uü", "uz", "_z", "_|z", "_|"),
        (*"nexa|apaga|la|luz", *"|mejor|no"),
        (*"ne", "é_", "x_", "a_", "_|", *"paga|la|luz"),
    ],
)
def test_independent_enumeration_with_ambiguous_paths(steps):
    x = _frames(*steps)
    expected = _enumerate(x)
    assert masses(x) == pytest.approx(expected, abs=0.0, rel=1e-12)


@pytest.mark.parametrize("steps", [16, 17, 42, 200])
def test_closed_form_with_every_token_and_every_spelling_competing(steps):
    # Each m-token spelling has distinct neighbours. Allocate T-m remaining
    # frames to m extensions of runs or m+1 optional blank runs. All paths
    # have the same weight, including those outside the language.
    x = np.full((steps, 41), 1 / 41, dtype="<f4")
    expected = []
    for noun in (6, 13):
        for verbs in ((6, 7), (5,)):
            paths = 0
            for (name, names), verb, (bars, placements) in product(
                ((4, 4), (5, 8)), verbs, ((0, 1), (1, 2), (2, 1))
            ):
                m = name + 1 + verb + 1 + noun + bars
                paths += names * 2 * placements * math.comb(steps + m, 2 * m)
            expected.append(paths / 41**steps)
    assert masses(x) == pytest.approx(expected, abs=0, rel=4e-12)


@pytest.mark.parametrize(
    "text",
    (
        "nexa|pagá|la|luz",
        "nexapaga|la|luz",
        "nexa|no|apagues|la|luz",
        "nexa|apaga|la|luz|mejor|no",
        "nexa|prendé|el|escritorio|cancelá",
        "dijo|nexa|apaga|la|luz",
        "alexa|apaga|la|luz",
        "neza|apaga|la|luz",
        "nexa|prende|luz",
        "nexa|apaga|la|lúz",
        "nexa|apaga|la|lu",
        "nexa|apaga|la|luz|_|",
        "|_|nexa|apaga|la|luz",
        "nexa|_|apaga|la|luz",
        "neéxa|apaga|la|luz",
        "ne_exa|apaga|la|luz",
        "nexa|apaga|la|luz_z",
        "apaga|la|luz",
        "nexa",
        "___",
        "_",
        "?",
    ),
)
def test_cannot_complete_or_discard_a_collapsed_token(text):
    assert masses(_frames(*text)) == ZERO


@pytest.mark.parametrize(
    "extra", ["^", "$", "?", "'", "-", "ñ", "ö", "ó", "ú", "ü", "í"]
)
def test_unmatched_columns_are_not_silence(extra):
    assert masses(_frames(*SHORT, extra)) == ZERO


def test_true_repeats_and_long_blank_pauses_at_maximum_length():
    path = "__" + "___".join(c * 3 for c in "|" + SHORT + "|")
    assert masses(_frames(*path.ljust(512, "_"))) == _point(1)


def test_small_absolute_mass_is_neither_a_residual_nor_conditioned_on_success():
    x = _frames(*SHORT) * np.float32(2.0**-60)
    x[:, 1] = 1
    with np.errstate(all="raise"):
        result = masses(x)
    tiny = math.ldexp(1.0, -60 * len(SHORT))
    assert result[1] > 0
    assert result == pytest.approx((0.0, tiny, 0.0, 0.0), rel=2e-12, abs=0.0)


def test_competing_blank_alignments_are_added_without_a_beam():
    x = _frames(*SHORT, *(["_z"] * 494))
    x[-494:, (0, VOCAB.index("z"))] = 0.5
    # A run of z followed by blanks. A z after the first blank would add
    # a second collapsed z. Exactly 495 of the 2**494 paths are accepted.
    expected = 495 * (0.5**494)
    assert masses(x) == pytest.approx((0.0, expected, 0.0, 0.0), rel=2e-12, abs=0.0)


@pytest.mark.parametrize("delta", [-1.99e-5, 1.99e-5])
def test_normalize_full_rows_in_float64_without_mutating_readonly_input(delta):
    x = _frames(*SHORT) * np.float32(0.5)
    x[:, 3] = 0.5 + delta
    x.flags.writeable = False
    original = x.tobytes()
    result = masses(x)
    expected = (0.5 / (0.5 + float(x[0, 3]))) ** len(x)
    assert result == pytest.approx((0.0, expected, 0.0, 0.0), rel=1e-12, abs=0.0)
    assert result == masses(x) and original == x.tobytes()
    assert not x.flags.writeable


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [[]],
        np.array(0, dtype=np.float32),
        _frames(*SHORT)[0],
        _frames(*SHORT)[None],
        _frames(),
        _frames(*("_" * 513)),
        _frames(*SHORT).astype(">f4"),
        _frames(*SHORT).astype(np.float64),
        _frames(*SHORT).astype(bool),
        _frames(*SHORT)[:, :40].copy(),
        np.zeros((2, 42), dtype=np.float32),
        np.asfortranarray(_frames(*SHORT)),
        _frames(*SHORT)[::-1],
        np.ma.array(_frames(*SHORT)),
        np.zeros((1, 41), dtype=np.float32),
    ],
)
def test_reject_types_and_layout(bad):
    with pytest.raises(Invalid, match="wn9_probability"):
        masses(bad)


@pytest.mark.parametrize(
    ("primary", "other"),
    [
        (np.nan, 0),
        (np.inf, 0),
        (1.000001, 0),
        (1, -1e-7),
        (0.5, 0.4999799),
        (0.5, 0.5000201),
    ],
)
def test_reject_value_range_even_in_unused_columns(primary, other):
    x = _frames(*SHORT)
    x[-1, VOCAB.index("z")] = primary
    x[-1, 1] = other
    with pytest.raises(Invalid, match="wn9_probability"):
        masses(x)
