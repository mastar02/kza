"""Independent AC8 reference, numerical controls and synthetic PCM only."""

import math

import numpy as np
import pytest

import activity_pcm
import tempo_late as late
from experiment import Invalid

FRAME = 1280


def frozen(x):
    return np.frombuffer(x.tobytes(), dtype=x.dtype)


def from_units(units):
    return frozen(units.astype("<i2").astype("<f4") / np.float32(32768))


def oracle(x):
    """Full complex FFT, explicit lags, augmented QR and scalar frame overlap."""
    padded = np.zeros(x.size + 1024)
    padded[512:-512] = x
    window = np.array([math.sin(math.pi * (n + 0.5) / 512) for n in range(512)])
    starts = range(0, len(padded) - 511, 128)
    original = np.array(
        [np.fft.fft(window * padded[s : s + 512])[:257] for s in starts]
    )
    residual = original.copy()
    for f in range(257):
        series = original[:, f]
        history = np.column_stack([series[11 - d : -d] for d in range(4, 12)])
        floor = max(1e-8, 0.01 * np.mean(np.abs(series) ** 2))
        for _ in range(2):
            power = np.abs(residual[:, f]) ** 2
            centered = np.convolve(
                np.r_[power[0], power, power[-1]], np.full(3, 1 / 3), "valid"
            )
            scale = 1 / np.sqrt(np.maximum(centered[11:], floor))
            weighted = scale[:, None] * history
            ridge = 0.001 * np.vdot(weighted, weighted).real / 8 + 1e-8
            # Solve least squares directly. Never form the normal matrix.
            q, r = np.linalg.qr(np.vstack([weighted, math.sqrt(ridge) * np.eye(8)]))
            response = np.r_[scale * series[11:], np.zeros(8)]
            coefficients = np.linalg.solve(r, q.conj().T @ response)
            residual[11:, f] = series[11:] - history @ coefficients

    total = np.zeros_like(padded)
    norm = np.zeros_like(padded)
    for start, frame in zip(starts, residual, strict=True):
        full = np.r_[frame, frame[-2:0:-1].conj()]
        total[start : start + 512] += window * np.fft.ifft(full).real
        norm[start : start + 512] += window**2
    return (total / norm)[512:-512]


def reflection(n):
    # Repeat a non-stationary source at the first, an interior and the
    # last fitted lag. Keep independent tails, phase and energy variations.
    rng = np.random.default_rng(817)
    direct = rng.integers(-16000, 16001, n)
    direct[n // 4 : n // 2] //= 256
    direct[n // 2 : n * 3 // 4] = 0
    out = direct.copy()
    for lag, gain in [(512, 2), (896, -4), (1408, 8)]:
        out[lag:] += direct[:-lag] // gain
    return from_units(out)


def tone(n):
    return from_units(np.rint(24000 * np.sin(np.arange(n) * (math.pi / 8))))


@pytest.mark.parametrize("case", ["echo", "tone", "wide", "quiet"])
def test_numerical_agreement_with_independent_qr_and_rounded_pcm(case):
    n = 29 * FRAME
    rng = np.random.default_rng(19)
    if case == "echo":
        x = reflection(n)
    elif case == "tone":
        # Highly correlated histories stress the diagonal loading.
        x = tone(74 * FRAME)
    elif case == "wide":
        x = from_units(rng.integers(-32768, 32768, n))
    else:
        # Exercise the absolute floor and ridge at PCM resolution.
        x = from_units(rng.integers(-1, 2, n))
    expected = oracle(x)
    actual = late._wpe(x.astype(np.float64))
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)
    # No window overlapping the first 11*128 - 512 samples was fitted.
    np.testing.assert_allclose(actual[:896], x[:896], rtol=0, atol=2e-15)
    units = [round(float(sample) * 32768) for sample in expected]
    clipped = sum(not -32768 <= u <= 32767 for u in units)
    if case == "wide":
        assert clipped > 0
    y, count = late.render(x)
    assert type(count) is int and count == clipped
    assert y[:896].tobytes() == x[:896].tobytes()
    assert y.tobytes() == from_units(np.clip(units, -32768, 32767)).tobytes()


def test_first_eleven_spectra_are_retained_without_feedback_or_cross_bin_state():
    rng = np.random.default_rng(33)
    spectra = rng.normal(size=(4, 45)) + 1j * rng.normal(size=(4, 45))
    snapshots = spectra.copy()
    result = late._predict(spectra)
    assert result.dtype == np.complex128
    np.testing.assert_array_equal(result[:, :11], snapshots[:, :11])
    np.testing.assert_array_equal(spectra, snapshots)
    assert np.all(result[:, 11] != snapshots[:, 11])
    np.testing.assert_allclose(
        result, late._predict(spectra[::-1])[::-1], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("frames", [29, 74])
def test_silence_and_isolated_full_scale_endpoints_keep_length_and_level(frames):
    units = np.zeros(frames * FRAME, dtype="<i2")
    for first, last in [(0, 0), (-32768, 32767), (32767, -32768)]:
        units[0], units[-1] = first, last
        x = from_units(units)
        y, count = late.render(x)
        assert count == 0 and y.tobytes() == x.tobytes()
        assert not np.shares_memory(y, x)


def test_periodic_signal_is_attenuated_and_has_no_cross_clip_state():
    x = tone(74 * FRAME)
    before = x.tobytes()
    y, count = late.render(x)
    assert count == 0
    assert np.linalg.norm(y) < 0.5 * np.linalg.norm(x)
    assert y[:896].tobytes() == x[:896].tobytes()
    assert activity_pcm._units(y, publication=True).shape == x.shape
    with pytest.raises(ValueError):
        y.setflags(write=True)
    late.render(reflection(37 * FRAME))
    again, clipped = late.render(x)
    assert clipped == count and again.tobytes() == y.tobytes()
    assert x.tobytes() == before and not np.shares_memory(again, y)


def test_saturation_counts_after_rounding_and_eliminates_signed_zero():
    units = np.array(
        [
            -32768.51,
            -32768.5,
            -32767.5,
            -2.5,
            -1.5,
            -0.5,
            -0.0,
            0.5,
            1.5,
            2.5,
            32766.5,
            32767.49,
            32767.5,
            32768,
        ]
    )
    y, count = late._quantize(units / 32768)
    expected = [
        -32768,
        -32768,
        -32768,
        -2,
        -2,
        0,
        0,
        0,
        2,
        2,
        32766,
        32767,
        32767,
        32767,
    ]
    assert count == 3
    assert y.tobytes() == from_units(np.array(expected)).tobytes()


def test_only_canonical_published_pcm_reaches_the_transform(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid publication reached the FFT")

    monkeypatch.setattr(np.fft, "rfft", unexpected)
    x = from_units(np.zeros(58 * FRAME, dtype="<i2"))
    owned = x.copy()
    owned.flags.writeable = False
    for bad in (
        None,
        x.copy(),
        owned,
        x[::2],
        x[None, :],
        x[:-1],
        frozen(x.astype(">f4")),
        frozen(x.astype("<f8")),
        from_units(np.zeros(28 * FRAME)),
        from_units(np.zeros(75 * FRAME)),
    ):
        with pytest.raises(Invalid, match="^ac5_pcm$"):
            late.render(bad)
    for value in (np.nan, np.inf, -np.inf, -0.0, -1.01, 1.0, 0.5 / 32768):
        bad = x.copy()
        bad[-1] = value
        with pytest.raises(Invalid):
            late.render(frozen(bad))


@pytest.mark.parametrize("stage", ["rfft", "solve", "irfft", "singular"])
def test_numeric_failures_do_not_become_valid_silence(monkeypatch, stage):
    if stage == "singular":

        def broken(*args, **kwargs):
            raise np.linalg.LinAlgError("internal diagnostic")

        monkeypatch.setattr(np.linalg, "solve", broken)
    else:
        module = np.linalg if stage == "solve" else np.fft
        inner = getattr(module, stage)

        def contaminated(*args, **kwargs):
            out = inner(*args, **kwargs)
            out.flat[0] = np.nan
            return out

        monkeypatch.setattr(module, stage, contaminated)
    with pytest.raises(Invalid, match="^ac8_late_(fit|fft|ifft)$"):
        late.render(reflection(29 * FRAME))
