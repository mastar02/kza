"""PR8 synthetic geometry, correlation limits and presentation invariance."""

from itertools import combinations, permutations

import numpy as np
import pytest

import arrival_estimate as arrival


def impulses(offsets, n=1601):
    data = np.zeros((4, n), dtype=np.float32)
    data[np.arange(4), offsets] = [0.25, 1, 0.125, 0.75]
    data.flags.writeable = False
    return tuple(data)


def check_orders(channels, offsets, winner):
    for order in permutations(range(4)):
        result = arrival.estimate(tuple(channels[i] for i in order))
        assert result == dict(
            winner=order.index(winner) if winner is not None else None,
            reason="winner" if winner is not None else "no_lead",
            pairs=[offsets[j] - offsets[i] for i, j in combinations(order, 2)],
            residual=0,
        )
        assert all(type(x) is int for x in result["pairs"] + [result["residual"]])
        if winner is not None:
            assert type(result["winner"]) is int


@pytest.mark.parametrize(
    "offsets,winner",
    [
        ((0, 64, 799, 255), 0),
        ((0, 63, 799, 255), None),
        ((0, 0, 420, 180), None),
        ((224, 112, 352, 672), 1),
    ],
)
def test_signed_lags_lead_and_ties_in_all_orders(offsets, winner):
    check_orders(impulses(offsets), offsets, winner)


def test_broadband_with_gain_echo_and_independent_noise_in_all_orders():
    rng = np.random.default_rng(124)
    offsets = (0, 112, 272, 432)
    signal = rng.uniform(-0.3, 0.3, 2500).astype(np.float32)
    channels = rng.uniform(-0.002, 0.002, (4, 4096)).astype(np.float32)
    for r, (t, gain) in enumerate(zip(offsets, (0.5, 1.8, 0.4, 0.2), strict=True)):
        channels[r, t : t + signal.size] += gain * signal
        echo = t + 110 + 51 * r
        channels[r, echo : echo + signal.size] -= 0.2 * gain * signal
    check_orders(channels, offsets, 0)


@pytest.mark.parametrize(
    "offsets,pairs",
    [
        ((800, 64, 799, 0), [-736, -1, None, 735, -64, -799]),
        ((0, 64, 799, 800), [64, 799, None, 735, 736, 1]),
        ((0, 1280, 2560, 1280), [None, None, None, None, 0, None]),
    ],
)
def test_border_and_outside_delays_do_not_vote(offsets, pairs):
    assert arrival.estimate(impulses(offsets, 4096)) == dict(
        winner=None, reason="weak_pair", pairs=pairs, residual=None
    )


def test_one_missing_channel_preserves_only_supported_pairs():
    a, _, c, d = impulses((0, 100, 200, 300))
    for missing in (np.zeros_like(a), np.full_like(a, 1e-20)):
        assert arrival.estimate((a, missing, c, d)) == dict(
            winner=None,
            reason="weak_pair",
            pairs=[None, 200, 300, None, None, 100],
            residual=None,
        )
    assert arrival.estimate((np.zeros_like(a),) * 4)["pairs"] == [None] * 6


def test_equal_competing_paths_and_unrelated_noise_do_not_vote():
    a, b, c, d = impulses((0, 96, 192, 288))
    echo = b.copy()
    echo[320] = echo[96]
    assert arrival.estimate((a, echo, c, d)) == dict(
        winner=None,
        reason="weak_pair",
        pairs=[None, 192, 288, None, None, 96],
        residual=None,
    )
    noise = np.random.default_rng(16).uniform(-0.1, 0.1, (4, 16384))
    assert arrival.estimate(tuple(noise.astype(np.float32))) == dict(
        winner=None, reason="weak_pair", pairs=[None] * 6, residual=None
    )


@pytest.mark.parametrize("gap,reason", [(8, "winner"), (9, "inconsistent")])
def test_closure_checks_even_the_triangle_excluding_the_leader(gap, reason):
    # Give each pair an independent broadband component with a known delay.
    # The three triangles containing 0 all close to within three samples.
    lags = [64, 128, 192, 67, 125, 58 + gap]
    data = np.zeros((4, 16384), dtype=np.float32)
    rng = np.random.default_rng(123)
    for (i, j), lag in zip(combinations(range(4), 2), lags, strict=True):
        part = rng.uniform(-0.25, 0.25, 12000).astype(np.float32)
        data[i, : part.size] += part
        data[j, lag : lag + part.size] += part
    assert arrival.estimate(tuple(data)) == dict(
        winner=0 if gap == 8 else None, reason=reason, pairs=lags, residual=gap
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_peak_is_signed_unique_strict_and_dominates_outside_eight(side):
    scores = np.zeros(1601)
    scores[100] = -1
    scores[800] = 0.05
    assert arrival._peak(scores) is None
    scores[800] = np.nextafter(0.05, 1)
    assert arrival._peak(scores) == 0
    scores[800] = scores[800 + side] = 0.5
    assert arrival._peak(scores) is None
    scores[800 + side] = 0
    scores[800 + 8 * side] = 0.49
    scores[800 + 9 * side] = 0.25
    assert arrival._peak(scores) == 0
    scores[800 + 9 * side] = np.nextafter(0.25, 1)
    assert arrival._peak(scores) is None


@pytest.mark.parametrize("length,size", [(1601, 4096), (2048, 4096), (2049, 8192)])
def test_four_full_double_ffts_closed_band_and_six_inverses(monkeypatch, length, size):
    rfft, irfft = np.fft.rfft, np.fft.irfft
    channels = impulses((0, 0, 0, 0), length)
    calls = []
    hz = np.fft.rfftfreq(size, 1 / 16000)
    expected = (hz >= 200) & (hz <= 5000)

    def forward(x, n):
        assert n == size and x.dtype == np.float64
        np.testing.assert_array_equal(x, channels[len(calls)])
        calls.append("forward")
        return rfft(x, n=n)

    def inverse(x, n):
        assert n == size and x.dtype == np.complex128
        np.testing.assert_array_equal(x, expected)
        calls.append("inverse")
        return irfft(x, n=n)

    monkeypatch.setattr(np.fft, "rfft", forward)
    monkeypatch.setattr(np.fft, "irfft", inverse)
    assert arrival.estimate(channels)["reason"] == "no_lead"
    assert calls == ["forward"] * 4 + ["inverse"] * 6


def test_power_floor_is_strict_and_phase_uses_conjugate_of_first(monkeypatch):
    def inverse(x, n):
        assert n == 4096
        np.testing.assert_array_equal(np.flatnonzero(x), [102])
        assert x[102] == -1j
        return np.zeros(n)

    monkeypatch.setattr(np.fft, "irfft", inverse)
    power = np.array([0, 1e-12, np.nextafter(1e-12, 1)])
    assert arrival._lag(np.full(3, 1j), power, slice(100, 103), 4096) is None


def test_invalid_input_is_not_an_abstention():
    channels = impulses((0, 1, 2, 3))
    bad = [
        np.zeros(1601),
        np.zeros((1601, 1), np.float32),
        np.zeros(3202, np.float32)[::2],
        np.zeros(1602, np.float32),
        np.full(1601, np.nan, np.float32),
        np.full(1601, np.inf, np.float32),
        None,
    ]
    for candidate in (
        channels[:-1],
        channels + channels[:1],
        list(channels),
        (np.zeros(1600, np.float32),) * 4,
        (np.zeros(600_001, np.float32),) * 4,
        *(channels[:3] + (x,) for x in bad),
    ):
        with pytest.raises(ValueError, match="^channels$"):
            arrival.estimate(candidate)
