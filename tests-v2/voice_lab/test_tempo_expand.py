"""AC8. Independent scalar oracle and in-memory synthetic signals."""

from fractions import Fraction
from math import sumprod

import numpy as np
import pytest

import tempo_expand as ws
from experiment import Invalid


def _frozen(values):
    return np.frombuffer(values.tobytes(), dtype=values.dtype)


def _pcm(samples):
    return _frozen(np.asarray(samples, dtype="<f4") / np.float32(32768))


def _oracle(values):
    """Exhaust admissible starts in priority order and mix sample by sample."""
    x = values.tolist()
    end = len(x) * 9 // 8
    out = x[:320]
    chosen = [0]
    while len(out) < end:
        y = len(out) - 160
        rest = (end - y - 320) // 160
        if rest:
            target = round(Fraction(8 * y, 9))
            prior = out[-160:]
            best = -1
            for i in sorted(
                range(target - 80, target + 81), key=lambda i: abs(i - target)
            ):
                if not 0 < i - chosen[-1] <= 320:
                    continue
                if not rest <= len(x) - 320 - i <= rest * 320:
                    continue
                candidate = x[i : i + 160]
                dot = sumprod(prior, candidate)
                score = (
                    Fraction(dot**2, sumprod(candidate, candidate)) if dot > 0 else 0
                )
                if score > best:
                    pick, best = i, score
            assert best >= 0
        else:
            pick = len(x) - 320
        chosen.append(pick)
        for j in range(160):
            out[y + j] += round(Fraction((j + 1) * (x[pick + j] - out[y + j]), 161))
        out.extend(x[pick + 160 : pick + 320])
    return chosen, _pcm(out)


@pytest.mark.parametrize("kind", ["rails", "impulses"])
def test_every_search_and_mix_matches_independent_rational_oracle(kind):
    size = 29 * 1280
    if kind == "rails":
        x = np.random.default_rng(71).choice([-32768, 32767, -1, 0, 1], size)
    else:
        x = np.zeros(size, dtype=np.int64)
        x[[0, 159, 160, 319, 320, size // 2, -161, -160, -1]] = [
            -32768,
            32767,
            -81,
            81,
            1,
            -1,
            161,
            -32768,
            32767,
        ]
    starts, expected = _oracle(x)
    assert ws._starts(x) == starts
    actual, limited = ws.render(_pcm(x))
    assert actual.tobytes() == expected.tobytes()
    assert limited == 0


@pytest.mark.parametrize("n", [29, 30, 47, 74])
def test_anchors_bounds_storage_grid_and_repeatability(n):
    samples = np.random.default_rng(n).integers(-32768, 32768, n * 1280)
    starts = ws._starts(samples)
    assert len(starts) == n * 9 - 1
    assert (starts[0], starts[-1]) == (0, len(samples) - 320)
    assert np.all((np.diff(starts) >= 1) & (np.diff(starts) <= 320))
    for k, start in enumerate(starts[1:-1], 1):
        assert abs(start - round(k * 160 * 8 / 9)) <= 80
    x = _pcm(samples)
    original = x.tobytes()
    y, limited = ws.render(x)
    repeated, again = ws.render(x)
    assert type(limited) is int and limited == again == 0
    assert x.tobytes() == original
    assert y.dtype.str == "<f4" and y.shape == (n * 1440,)
    assert y.flags.c_contiguous and type(y.base) is bytes
    with pytest.raises(ValueError):
        y.setflags(write=True)
    assert not np.shares_memory(x, y) and not np.shares_memory(y, repeated)
    assert y.tobytes() == repeated.tobytes()
    assert y[:160].tobytes() == x[:160].tobytes()
    assert y[-160:].tobytes() == x[-160:].tobytes()
    assert np.all(np.isfinite(y)) and y.min() >= -1 and y.max() < 1
    assert not np.any(y.view("<u4") == 0x80000000)
    assert np.array_equal(y * 32768, (y * 32768).astype("<i2"))


@pytest.mark.parametrize("pick", [631, 640, 641, 791, 792])
def test_ideal_match_at_or_outside_the_fifth_hop_limits(pick):
    # Hop five is centred at 711. Its first nominal candidate (631) is
    # behind the last chosen start (640). Enforce both bounds independently.
    x = np.random.default_rng(49).integers(-32768, 32768, 29 * 1280)
    x[pick:960] = np.resize(x[pick:800], 960 - pick)
    assert np.array_equal(x[pick : pick + 160], x[800:960])
    starts = ws._starts(x)
    assert starts[:5] == [0, 160, 320, 480, 640]
    assert 641 <= starts[5] <= 791
    if pick in (641, 791):
        assert starts[5] == pick


@pytest.mark.parametrize("value", [0, -32768, 32767])
def test_no_correlation_or_exact_tie_uses_nearest_integer_center(value):
    samples = np.full(74 * 1280, value, dtype=np.int64)
    centers = [round(Fraction(8 * y, 9)) for y in range(160, 74 * 1440 - 320, 160)]
    assert ws._starts(samples)[1:-1] == centers
    result, limited = ws.render(_pcm(samples))
    assert result.tobytes() == _pcm([value] * (74 * 1440)).tobytes()
    assert limited == 0


@pytest.mark.parametrize(
    "dots, energies, center, winner",
    [
        # Unequal amplitude, same cosine. Prefer proximity, then lower index.
        ([2, 0, 1], [4, 0, 1], 51, 50),
        ([2, 0, 0, 1], [4, 0, 0, 1], 52, 53),
        # Negative similarity never wins, even by absolute magnitude.
        ([-7, 0, 1], [49, 0, 3], 51, 52),
        ([-2, -3, 0], [4, 9, 0], 51, 51),
        ([0, 0, 0], [0, 0, 0], 49, 50),
        ([0, 0, 0], [0, 0, 0], 53, 52),
    ],
)
def test_order_for_equal_or_nonpositive_matches(dots, energies, center, winner):
    assert ws._best(np.array(dots), np.array(energies), 50, center) == winner


def test_exact_comparison_distinguishes_a_false_float64_tie_at_full_scale():
    ref = [32767] * 159 + [1]
    close = [32766] * 159 + [1]
    perfect = sumprod(ref, ref)
    dot = sumprod(close, ref)
    energy = sumprod(close, close)
    assert dot**2 < perfect * energy
    assert float(dot**2) == float(perfect * energy)
    assert (dot**2 * perfect).bit_length() > 110
    assert ws._best(np.array([dot, perfect]), np.array([energy, perfect]), 0, 0) == 1


def test_an_expanded_sinusoid_keeps_its_exact_250_hz_period():
    period = np.rint(30000 * np.sin(2 * np.pi * np.arange(64) / 64)).astype("<i2")
    x = _pcm(np.tile(period, 600))
    y, limited = ws.render(x)
    assert limited == 0
    assert y.tobytes() == _pcm(np.tile(period, 675)).tobytes()
    assert np.argmax(np.abs(np.fft.rfft(y))) * 16000 == 250 * y.size


def test_reject_noncanonical_publications_before_search():
    x = _pcm(np.zeros(29 * 1280))
    alias = x.copy()
    alias.flags.writeable = False
    for bad in (
        None,
        x.copy(),
        alias,
        x[None, :],
        x[::2],
        _frozen(x[:-1]),
        _frozen(x.astype(">f4")),
        _frozen(x.astype("<f8")),
        x.view("<i4"),
        _pcm(np.zeros(28 * 1280)),
        _pcm(np.zeros(75 * 1280)),
        np.frombuffer(x.tobytes() + bytes(4), dtype="<f4", count=len(x)),
    ):
        with pytest.raises(Invalid):
            ws.render(bad)
    for value in (-0.0, np.nan, np.inf, -np.inf, 1.0, -1.01, 0.5 / 32768):
        bad = x.copy()
        bad[-1] = value
        with pytest.raises(Invalid):
            ws.render(_frozen(bad))
