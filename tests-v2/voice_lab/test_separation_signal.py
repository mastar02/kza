"""SS98. Closed, label-free source choice and signed scale restoration."""

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from separation_signal import project


def impulse(*levels):
    a = np.zeros(1280, dtype="<f4")
    a[: len(levels)] = levels
    return a


def pcm(wav):
    return np.frombuffer(wav[44:], dtype="<i2")


@pytest.mark.parametrize("factor", [1.0, -1.0, 1 << 19, -(1 << 14), 2**-8])
def test_sign_magnitude_and_channel_number_do_not_choose_the_source(factor):
    x = impulse(0.25, -0.5)
    orig = x.tobytes()
    source = x * np.float32(factor)
    other = impulse(0, 0, 1500)
    for i in (0, 1):
        y = np.stack((source, other) if i == 0 else (other, source))
        raw = y.tobytes()
        wav, info = project(x, y)
        assert info["choice"] == i and info["status"] == "selected"
        assert info["flipped"] == (factor < 0)
        assert not info["limited"]
        assert (info["best_ppm"], info["next_ppm"]) == (1000000, 0)
        assert wav == to_wave(np.rint(x * 32768).astype("<i2").tobytes())
        assert y.tobytes() == raw and x.tobytes() == orig


def test_orthogonal_leak_is_not_reinserted_or_amplified():
    x = impulse(0.5, 0.25)
    wav, info = project(x, impulse(-5000)[None, :])
    assert (info["choice"], info["flipped"], info["next_ppm"]) == (0, True, None)
    assert np.array_equal(pcm(wav)[:2], [16384, 0])
    # Peak limiting is common gain, not saturation of only one sample.
    loud = impulse(-1.0, 0.5)
    wav, info = project(loud, loud[None, :].copy())
    assert info["limited"] and np.array_equal(pcm(wav)[:2], [-31130, 15565])


@pytest.mark.parametrize(
    ("x", "outputs", "status"),
    [
        (impulse(), [impulse(0.2)], "silent"),
        (impulse(-1.0), [impulse()], "empty"),
        (impulse(-1.0), [impulse(0, 1)], "weak"),
        (impulse(0.5), [impulse(0.6, 0.8)], "weak"),
        (impulse(0.5, 0.5), [impulse(1), impulse(0, -3000)], "tie"),
        (impulse(0.5), [impulse(1), impulse(1, 0.25)], "tie"),
    ],
)
def test_inconclusive_keeps_every_original_sample(x, outputs, status):
    wav, info = project(x, np.stack(outputs))
    assert info["choice"] is None and info["status"] == status
    assert np.array_equal(pcm(wav), x * 32768)


def test_low_but_distinct_candidate_and_zero_degenerate_partner():
    x = impulse(0.5)
    for outputs in (
        [impulse(0.66, 0.74), impulse(0.6, 0.8)],
        [impulse(0.66, 0.74), impulse()],
    ):
        _, info = project(x, np.stack(outputs))
        assert info["choice"] == 0 and 650000 < info["best_ppm"] < 670000


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "inf",
        "columns",
        "partial",
        "dtype",
        "extra",
        "empty",
        "scalar",
        "input",
        "negative_zero",
    ],
)
def test_corrupt_audio_is_a_hard_stop_even_on_the_discarded_channel(bad):
    x = impulse(0.125)
    y = np.stack([x, x * 0])
    if bad == "input":
        x[2] = 0.1
    if bad == "negative_zero":
        x[-1] = -0.0
    if bad in ("nan", "inf"):
        y[-1, -1] = float(bad)
    if bad == "columns":
        y = y.T
    if bad == "partial":
        y = y[:, :-1]
    if bad == "dtype":
        y = y.astype("<f8")
    if bad == "extra":
        y = np.vstack([y, x])
    if bad == "empty":
        y = y[:0]
    if bad == "scalar":
        y = y[0]
    with pytest.raises(Invalid):
        project(x, y)
