"""WN4-A. Numeric controls only, without any corpus or synthesizer."""

import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiment import Invalid
import wake_address_augment as aug


def _signal(n):
    t = np.arange(n) / 16_000
    return np.rint(
        750 + 3500 * np.sin(2 * np.pi * 220 * t) + 1500 * np.cos(2 * np.pi * 1300 * t)
    ).astype("<i2")


def _reference(x, index):
    """Convolve an independent impulse response and sum the noise taps by hand."""
    generator = np.random.default_rng([2026121704, index])

    def draw(low, high):
        return int(generator.integers(low, high, endpoint=True))

    def signed(low, high):
        return (draw(low, high) / 100) * (2 * draw(0, 1) - 1)

    gain = 10 ** (draw(-12, 3) / 20)
    tilt = signed(4, 20)
    d1, c1 = draw(80, 320), signed(8, 22)
    d2, c2 = draw(400, 960), signed(4, 12)
    snr = draw(12, 28)
    impulse = np.zeros(d2 + 1)
    impulse[[0, d1, d2]] = (1, c1, c2)
    response = np.convolve(impulse, (1 - tilt, tilt))
    wet = np.convolve(x, response)[: len(x)]
    white = generator.integers(-32768, 32768, size=len(x), dtype=np.int32)
    r = np.zeros(len(x))
    for lag, strength in enumerate((16, 12, 9, 7, 5, 4, 3, 2, 1)):
        r[lag:] += strength * white[: len(x) - lag]
    r -= r.mean()
    offered = (wet + r * (wet.std() / r.std() * 10 ** (-snr / 20))) * gain
    offered *= min(1, 31129 / abs(offered).max())
    return np.rint(offered).astype("<i2").tobytes(), wet * gain, snr


@pytest.mark.parametrize("index", [0, 1, 59, 719, 2159, 2160, 3239])
def test_reference_level_color_and_unchanged_clock(index):
    x = _signal(31_361)
    expected, clean, snr = _reference(x, index)
    raw = x.tobytes()
    result = aug.apply(raw, index)
    assert type(result) is bytes and len(result) == 2 * len(x)
    assert result == expected and result != raw
    assert raw == x.tobytes()
    y = np.frombuffer(result, dtype="<i2").astype(np.float64)
    assert abs(y).max() < 31129
    added = y - clean
    assert 20 * np.log10(clean.std() / added.std()) == pytest.approx(snr, abs=0.05)
    assert 0.70 <= np.corrcoef(added[1:], added[:-1])[0, 1] <= 0.80


@pytest.mark.parametrize("d1,d2", [(80, 400), (320, 960)])
@pytest.mark.parametrize("tilt", [0.20, -0.20])
def test_direct_first_no_circular_echo_or_feedback(d1, d2, tilt):
    source = np.zeros(2400)
    source[37] = 100
    source[-1] = -100
    expected = np.zeros_like(source)
    for lag, scale in ((0, 1), (d1, -0.22), (d2, 0.12)):
        expected[37 + lag : 39 + lag] = np.array([100 * (1 - tilt), 100 * tilt]) * scale
    expected[-1] = -100 * (1 - tilt)
    measured = aug._wet(source, tilt, d1, -0.22, d2, 0.12)
    np.testing.assert_array_equal(measured, expected)
    assert np.argmax(abs(measured)) == 37
    assert not np.any(measured[:37])


def test_quantization_and_common_peak_limiter():
    samples = np.array([-3.5, -2.5, -0.5, 0.5, 1.5, 2.5])
    assert aug._pack(samples) == np.array([-4, -2, 0, 0, 2, 2], dtype="<i2").tobytes()
    values = np.array([-62258.0, 2000.0, 62258.0])
    assert aug._pack(values) == np.array([-31129, 1000, 31129], dtype="<i2").tobytes()
    raw = np.tile(np.array([-32768, 32767], dtype="<i2"), aug.LOW // 2).tobytes()
    peaks = [
        abs(np.frombuffer(aug.apply(raw, i), dtype="<i2").astype(np.int32)).max()
        for i in range(32)
    ]
    assert min(peaks) < max(peaks) == 31129


def test_index_independent_of_order_epoch_and_legacy_rng():
    raw = _signal(aug.LOW + 1).tobytes()
    indices = (0, 2, 66, 2160, 3239)
    before = np.random.get_state()
    first = {i: aug.apply(raw, i) for i in indices}
    assert len(set(first.values())) == len(indices)
    assert first == {i: aug.apply(raw, i) for i in reversed(indices)}
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_same_bytes_in_fresh_processes_and_bounded_maximum_scratch():
    program = """
from hashlib import sha256
import tracemalloc
import numpy as np
from wake_address_augment import apply
raw = np.arange(112000, dtype='<i2').tobytes()
tracemalloc.start()
copy = apply(raw, 3239)
assert len(copy) == len(raw)
assert tracemalloc.get_traced_memory()[1] < 200 * 1024**2
print(sha256(copy).hexdigest())
"""
    raw = np.arange(112000, dtype="<i2").tobytes()
    expected = hashlib.sha256(aug.apply(raw, 3239)).hexdigest()
    for seed in ("123", "2401"):
        child = subprocess.run(
            [sys.executable, "-Bs", "-c", program],
            cwd=Path(__file__).resolve().parent,
            env={"PYTHONHASHSEED": seed},
            capture_output=True,
            check=True,
            timeout=30,
            text=True,
        )
        assert child.stdout.strip() == expected


@pytest.mark.parametrize("index", [-1, 3240, False, True, 1.0, np.int64(3), "0", None])
def test_reject_indices(index):
    with pytest.raises(Invalid, match="wn4a_index"):
        aug.apply(_signal(aug.LOW).tobytes(), index)


@pytest.mark.parametrize(
    "value",
    [
        b"",
        None,
        "not pcm",
        bytearray(25600),
        memoryview(bytes(25600)),
        bytes(2 * aug.LOW - 2),
        bytes(2 * aug.LOW + 1),
        bytes(2 * aug.HIGH + 2),
    ],
)
def test_reject_wrong_sample_framing(value):
    with pytest.raises(Invalid, match="wn4a_pcm"):
        aug.apply(value, 0)


@pytest.mark.parametrize(
    "dc,level", [(0, 0), (0, 1), (-32768, 0), (32767, 0), (11000, 7)]
)
def test_ac_energy_not_dc(dc, level):
    x = np.tile(np.array([dc - level, dc + level], dtype="<i2"), 6400)
    with pytest.raises(Invalid, match="wn4a_signal"):
        aug.apply(x.tobytes(), 0)
    threshold = np.tile(np.array([-8, 8], dtype="<i2"), 6400).tobytes()
    assert len(aug.apply(threshold, 0)) == len(threshold)


def test_no_fallback_on_broken_noise_or_output(monkeypatch):
    monkeypatch.setattr(aug, "_noise", lambda rng, n: np.zeros(n))
    with pytest.raises(Invalid, match="wn4a_energy"):
        aug.apply(_signal(aug.LOW).tobytes(), 0)
    for values in ([1.0, np.nan], [0.0, np.inf], [0.0, 0.0], [0.02, 0.2]):
        with pytest.raises(Invalid):
            aug._pack(np.array(values))


def test_global_seed_inventory_no_collisions_on_one_artificial_input():
    # Exercise all integer addresses with one tone, never a held-out wave.
    raw = _signal(aug.LOW).tobytes()
    digests = {hashlib.sha256(aug.apply(raw, i)).digest() for i in range(3240)}
    assert len(digests) == 3240 and hashlib.sha256(raw).digest() not in digests
