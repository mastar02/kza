"""Synthetic WN2 targets and an independent CTC path oracle. No engine or PCM."""

from collections import Counter
from dataclasses import replace
from itertools import groupby, product
from math import fsum, prod

import numpy as np
import pytest

from experiment import Invalid
import wake_sequence_decode as wn
import wake_sequence_pairs
import whisper_contrast_text as wla


def test_token_ids_and_all_3240_training_targets():
    assert wn.TOKENS == (
        "blank",
        "name",
        "rival",
        "lead",
        "on",
        "off",
        "payment",
        "neg",
        "tail",
        "retract",
    )
    totals = Counter()
    for grid in (wla.grid, wake_sequence_pairs.grid):
        examples, _ = grid()
        for example in examples:
            # Independent oracle from the balanced WLA2 rotation. The decoder
            # must instead infer the spoken direction even after a substitution.
            block, col = divmod(example.line.group, 6)
            d = 4 + (block + col) % 2
            expected = {
                "on": (1, 4, 8),
                "off": (1, 5, 8),
                "rival": (2, d, 8),
                "bare": (d, 8),
                "quote": (3, 1, d, 8),
                "negative": (1, 7, d, 8),
                "payment": (1, 6, 8),
                "retract_on": (1, 4, 8, 9),
                "retract_off": (1, 5, 8, 9),
            }
            targets = wn.labels(example)
            assert type(targets) is tuple and all(type(x) is int for x in targets)
            assert targets == expected[example.line.role]
            totals[example.line.role] += 1
    assert totals == dict.fromkeys((*wla.ROLES, *wake_sequence_pairs.ROLES), 360)


def _example(role, phrase):
    label = role if role in ("on", "off") else "reject"
    return wla.Example(wla.Sentence(0, label, role, phrase), 0, "near")


@pytest.mark.parametrize(
    ("role", "phrase", "tokens"),
    [
        ("negative", "Nexa, no me apagues", (1, 7, 5, 8)),
        ("negative", "Nexa, no apagues", (1, 7, 5, 8)),
        ("negative", "Nexa, no me enciendas", (1, 7, 4, 8)),
        ("negative", "Nexa, no prendas", (1, 7, 4, 8)),
        ("rival", "Nexo, apagame", (2, 5, 8)),
        ("bare", "apagá", (5, 8)),
        ("quote", "Él pidió Nexa, apagá", (3, 1, 5, 8)),
        ("payment", "Nexa, pagame", (1, 6, 8)),
    ],
)
def test_direction_from_actual_words_in_one_group(role, phrase, tokens):
    assert wn.labels(_example(role, phrase + " la luz del zaguán")) == tokens


@pytest.mark.parametrize(
    ("role", "phrase", "reason"),
    [
        ("rival", "Nexa, apagá", "rival"),
        ("quote", "Alguien, encendé", "lead"),
        ("negative", "Nexa, apagá", "negative"),
        ("negative", "Nexa, me apagues", "negative"),
        ("on", "Nexa, apagá", "direction"),
        ("off", "Nexo, apagá", "address"),
        ("off", "Nexa, pagá", "verb"),
        ("payment", "Nexa, apagá", "payment"),
        ("retract_off", "Nexa, apagá", "tail"),
        ("unknown", "Nexa, apagá", "role"),
    ],
)
def test_invalid_role_or_text_fails_closed(role, phrase, reason):
    with pytest.raises(Invalid, match="wn2_" + reason):
        wn.labels(_example(role, phrase + " la luz del zaguán"))


def test_inconsistent_or_untyped_metadata():
    e = _example("on", "Nexa, prendé la luz del zaguán")
    for bad in (None, e.line, replace(e, voice=True), replace(e, profile="overlap")):
        with pytest.raises(Invalid, match="wn2_example"):
            wn.labels(bad)
    for meta in (
        dict(label="reject"),
        dict(group=-1),
        dict(group=True),
        dict(text=None),
    ):
        with pytest.raises(Invalid, match="wn2_role"):
            wn.labels(replace(e, line=replace(e.line, **meta)))
    with pytest.raises(Invalid, match="wn2_direction"):
        wn.labels(_example("retract_on", "Nexa, apagá la luz del zaguán, no, cancelá"))


def _outcome(path):
    # Collapse consecutive raw labels first, including blanks in the grouping.
    emitted = tuple(symbol for symbol, _ in groupby(path) if symbol)
    if emitted in ((), (1,)):
        return None
    if emitted in ((1, 4), (1, 4, 8)):
        return 0
    if emitted in ((1, 5), (1, 5, 8)):
        return 1
    return 2


def _enumerate(p):
    matrix = p.astype(np.float64)
    matrix /= matrix.sum(axis=1, keepdims=True)
    support = [tuple(np.flatnonzero(row)) for row in matrix]
    oracle = []
    for end in range(1, len(p) + 1):
        buckets = [[], [], []]
        for path in product(*support[:end]):
            idx = _outcome(path)
            if idx is not None:
                buckets[idx].append(
                    prod(matrix[i, token] for i, token in enumerate(path))
                )
        oracle.append([fsum(masses) for masses in buckets])
    return np.asarray(oracle)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("frames", "tokens"), [(4, range(10)), (7, [0, 1, 4, 5, 8]), (6, [0, 1, 5, 8, 9])]
)
def test_each_time_matches_exhaustive_ctc_sum(dtype, frames, tokens):
    rng = np.random.default_rng(841)
    p = np.zeros((frames, 10), dtype=dtype)
    p[:, tokens] = rng.uniform(0.001, 1, (frames, len(tokens)))
    p /= p.sum(axis=1, keepdims=True)
    expected = _enumerate(p)
    np.testing.assert_allclose(wn.decode(p), expected, rtol=2e-14, atol=2e-15)


@pytest.mark.parametrize(
    "path",
    [
        (0, 0, 1, 0, 0),
        (1, 1, 4, 4, 0, 8, 8, 0),
        (0, 1, 0, 5, 5, 8, 0, 8),
        (1, 0, 1, 5),
        (1, 5, 0, 5, 8),
        (1, 5, 8, 9, 0, 1, 4),
        (1, 4, 8, 9, 1, 5, 8),
        (1, 4, 5),
        (1, 6, 8, 1, 5),
        (1, 7, 5, 8),
        (3, 1, 4, 8),
        (2, 1, 5, 8),
        (4, 8, 1, 5, 8),
        (1, 8, 4),
        (9, 1, 5, 8),
    ],
)
def test_no_restart_after_conflict_blank_separated_repeat_or_retraction(path):
    posterior = np.eye(10)[list(path)]
    assert np.array_equal(wn.decode(posterior), _enumerate(posterior))


def test_nonwinning_paths_and_small_masses_survive():
    p = np.zeros((2, 10))
    p[0, [0, 1]] = [0.6, 0.4]
    p[1, [0, 4, 5]] = [0.51, 0.22, 0.27]
    np.testing.assert_allclose(wn.decode(p)[1], [0.088, 0.108, 0.294], atol=1e-15)
    p[:] = 0
    p[:, 0] = 1
    p[0, 1] = p[1, 5] = 1e-70
    result = wn.decode(p)
    assert result[1, 1] == pytest.approx(1e-140, abs=0, rel=1e-14)
    assert result[1, 2] == pytest.approx(1e-70, abs=0, rel=1e-14)


def test_long_noncontiguous_input_keeps_causal_prefixes_and_mass():
    rng = np.random.default_rng(507)
    p = rng.uniform(size=(300, 20))[:, ::2]
    p /= p.sum(axis=1, keepdims=True)
    original = p.tobytes()
    p.flags.writeable = False
    assert not p.flags.c_contiguous
    with np.errstate(all="raise"):
        out = wn.decode(p)
    assert p.tobytes() == original
    assert out.dtype == np.float64 and out.shape == (300, 3)
    assert (out >= 0).all() and (out.sum(axis=1) <= 1).all()
    assert (np.diff(out[:, 2]) >= 0).all()
    assert not np.shares_memory(p, out)
    for end in (1, 2, 3, 4, 12, 15, 18, 32, 299):
        assert np.array_equal(wn.decode(p[:end]), out[:end])
        altered = p.copy()
        altered[end:] = np.eye(10)[9]
        assert np.array_equal(wn.decode(altered)[:end], out[:end])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        None,
        np.ones((1, 10), dtype=bool),
        np.ones((1, 10), dtype="i4"),
        np.ones((1, 10), dtype=object),
        np.ones((0, 10)),
        np.ones((1, 9)),
        np.ones((3, 11)),
        np.ones((10,)),
        np.ones((2, 1, 10)),
    ],
)
def test_reject_invalid_shapes_and_types(bad):
    with pytest.raises(Invalid, match="wn2_shape"):
        wn.decode(bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1e-30, 1.00000001])
def test_no_invalid_frames_even_after_rejection(bad):
    p = np.eye(10)[[2, 4, 8]]
    p[-1, 8] = bad
    with pytest.raises(Invalid, match="wn2_probability"):
        wn.decode(p)


def test_row_normalization_not_global_or_unconditional():
    p = np.eye(10)[[1, 5]]
    p[0, 0] = 1e-7
    np.testing.assert_allclose(wn.decode(p), _enumerate(p), rtol=1e-14)
    for w in (0.0, 0.5, 0.999998, 1.000002):
        p[0, [0, 1]] = w / 2
        with pytest.raises(Invalid, match="wn2_normalization"):
            wn.decode(p)
