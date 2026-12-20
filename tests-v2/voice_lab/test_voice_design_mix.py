"""VD54-C. Entirely artificial signals. No speech, models or audio devices."""

from hashlib import sha256
import json

import numpy as np
import pytest

import voice_design_matrix as matrix
import voice_design_mix as mix

SEED = 2026122003
PIN = {
    "near": "5bbdc2897e3a75c10cc71542fcc0bf49fc88836553df57743da18261917dcfb5",
    "far": "c87c5632e1e28012f861deb4724a471b2d276b71a531532c82b9ae9026e22b24",
}


def probe():
    # Exact binary fractions, two active runs, leading and trailing silence.
    x = ((np.arange(1920 * 6) % 257 - 128) / 128).astype("<f4")
    x[::241] *= 2
    x[:960] = x[4320:5760] = x[-480:] = 0
    return np.frombuffer(x.tobytes(), dtype="<f4")


@pytest.mark.parametrize("profile", mix.PROFILES)
def test_readonly_native_geometry_levels_and_exact_s16_fingerprint(profile):
    raw = probe()
    assert not raw.flags.writeable
    original = raw.tobytes()
    case = matrix.cases()[3]
    assert case["seed"] == SEED
    samples, m = mix.mix(case, raw, profile)
    assert raw.tobytes() == original and not np.shares_memory(samples, raw)
    assert (
        type(samples) is np.ndarray
        and samples.dtype == np.float32
        and samples.ndim == 1
    )
    assert json.loads(json.dumps(m, allow_nan=False)) == m
    assert m["profile"] == profile and m["samples"] == len(samples)
    assert m["raw_sha256"] == sha256(original).hexdigest() and m["raw_samples"] == len(
        raw
    )
    assert m["raw_over"] == 15 and m["raw_peak"] == np.max(np.abs(raw))
    assert m["raw_rms"] == pytest.approx(np.sqrt(np.mean(raw.astype(float) ** 2)))
    start = 38400 + 960
    assert m["onset"] == start and m["end"] == start + 6 * 1280
    assert m["active_onset"] == start + 2 * 320 and m["active_end"] == m["end"] - 320
    assert m["active_blocks"] == 18
    assert m["room_end"] == m["end"] + (1760 if profile == "far" else 0)
    assert m["clipped"] == 0 and not m["peak_limited"]
    assert m["mixed_peak"] == np.max(np.abs(samples)) < 1
    assert m["mixed_rms"] == pytest.approx(np.sqrt(np.mean(samples.astype(float) ** 2)))
    assert np.all(np.any(samples.reshape(-1, 1280) != 0, axis=1))
    units = samples * 32768
    assert np.array_equal(units, units.astype("<i2"))
    assert (
        m["pcm_sha256"]
        == sha256(units.astype("<i2").tobytes()).hexdigest()
        == PIN[profile]
    )
    # The same seed is sufficient. No text, split or label participates.
    other, marks = mix.mix({"seed": SEED}, raw, profile)
    assert np.array_equal(samples, other) and marks == m


def test_paired_floor_and_echoes_do_not_shift_or_fill_reference_activity():
    raw = probe()
    near, a = mix.mix({"seed": SEED}, raw, "near")
    far, b = mix.mix({"seed": SEED}, raw, "far")
    assert a["raw_sha256"] == b["raw_sha256"] and a["pcm_sha256"] != b["pcm_sha256"]
    assert len(near) == len(far)
    assert a["direct_rms"] == pytest.approx(0.055) and b["direct_rms"] == pytest.approx(
        0.016
    )
    assert a["noise_rms"] == pytest.approx(0.00055) and b["noise_rms"] == pytest.approx(
        0.0017
    )
    for segment in (slice(None, a["onset"]), slice(b["room_end"], None)):
        # Same background to within half a code of quantization in each WAV.
        ratio = 0.0017 / 0.00055
        assert np.max(abs(far[segment] - near[segment] * ratio)) <= (1 + ratio) / 65536
        assert np.std(near[segment]) == pytest.approx(0.00055, rel=0.05)
        assert np.std(far[segment]) == pytest.approx(0.0017, rel=0.05)
    # The internal 60 ms gap survives. Inspect its middle in the dry condition.
    gap = near[a["onset"] + 3200 : a["onset"] + 3520]
    assert 0 < np.std(gap) < 0.001
    assert b["active_onset"] == a["active_onset"] and b["active_end"] == a["active_end"]


@pytest.mark.parametrize("frames", [1, 90, 91, 119])
@pytest.mark.parametrize("phase", range(4))
def test_tail_geometry_at_both_sides_of_the_cap(frames, phase):
    source = np.full(1920 * frames, 0.125, dtype="<f4")
    for profile in mix.PROFILES:
        x, m = mix.mix(dict(seed=phase), source, profile)
        assert m["phase"] == 320 * phase and m["onset"] == 30 * 1280 + phase * 320
        assert m["active_onset"] == m["onset"]
        assert m["active_end"] == m["end"] == m["onset"] + 1280 * frames
        assert x.size % 1280 == 0 and x.size <= 187 * 1280
        tail = min(66, 187 - 30 - frames - int(phase > 0))
        assert m["tail_frames"] == tail and (x.size - m["end"]) // 1280 == tail
        assert (
            m["tail_shortened"] is (tail < 66) and m["tail_missing_frames"] == 66 - tail
        )
        # Even after the last room reflection, allow nine 80 ms endpoint frames
        # and the 24 subsequent observations required by command_tail.rs.
        assert (x.size - m["room_end"]) // 1280 >= 35


def test_resampler_band_and_alias_rejection():
    # One-Hz design grid at the internal 48 kHz rate.
    response = np.abs(np.fft.rfft(mix._FILTER, n=48000)) / 2
    assert np.max(abs(20 * np.log10(response[:7001]))) < 0.0001
    assert np.max(response[8000:]) < 1e-5
    assert np.array_equal(mix._FILTER, mix._FILTER[::-1])


def tone(hz, rate=24000):
    return np.cos(2 * np.pi * (hz / rate) * np.arange(20 * rate * 80 // 1000))


@pytest.mark.parametrize(
    "hz", [100, 1000, 4000, 6500, 7000, 8000, 8100, 8500, 9000, 10000, 11000, 11900]
)
def test_direct_tone_measurements_and_time_origin(hz):
    # Exclude only the boundary transients from these spectral measurements.
    x = mix._resample(tone(hz).astype("<f4"))[1280:-1280]
    ref = tone(hz, 16000)[1280:-1280]
    error = x - ref if hz <= 7000 else x
    assert np.linalg.norm(error) / np.linalg.norm(ref) < 1.1e-5


@pytest.mark.parametrize("profile", mix.PROFILES)
def test_alias_stays_low_after_noise_and_final_quantization(profile):
    raw = ((tone(1000) + tone(10000)) / 4).astype("<f4")
    x, m = mix.mix(dict(seed=SEED), raw, profile)
    y = x[m["onset"] + 1280 : m["end"] - 1280].astype(float)
    spectrum = 2 * np.abs(np.fft.rfft(y)) / y.size
    main, alias = spectrum[y.size // 16], spectrum[6 * y.size // 16]
    assert main > 0.02 and 20 * np.log10(alias / main) < -75


def test_delay_compensation_and_three_independent_reflections():
    raw = np.zeros(1920, dtype="<f4")
    raw[360] = 1.25
    direct = mix._resample(raw)
    assert np.argmax(np.abs(direct)) == 240
    samples, m = mix.mix(dict(seed=SEED), raw, "far")
    clean = samples.astype(float) - mix._background(SEED, len(samples), 0.0017)
    position = m["onset"] + 240
    for ms, scale in [(0, 1), (27, 0.31), (58, -0.18), (110, 0.10)]:
        assert clean[position + 16 * ms] == pytest.approx(
            direct[240] * m["direct_gain"] * scale, abs=1 / 65536
        )
    assert abs(clean[position + 16 * 54]) <= 1 / 65536


def test_ties_and_immediate_neighbors_round_once_before_narrowing():
    ties = np.array([0.5, 1.5, 17142.5, 17143.5])
    for sign in (-1, 1):
        for offset, wanted in [
            (np.inf, [1, 2, 17143, 17144]),
            (-np.inf, [0, 1, 17142, 17143]),
        ]:
            x = sign * np.nextafter(ties, offset) / 32768
            assert np.array_equal(mix._quantize(x), sign * np.array(wanted))
        assert np.array_equal(
            mix._quantize(sign * ties / 32768), sign * np.array([0, 2, 17142, 17144])
        )
    for rail in (-32768.0, 32767.0):
        with pytest.raises(ValueError, match="saturation"):
            mix._quantize(np.array([rail / 32768]))


def test_peak_protection_preserves_ratios_and_does_not_clamp_native_overflow():
    raw = np.zeros(1920 * 4, dtype="<f4")
    raw[[3, 900, 2400, 3000]] = [1, -1, 2, -4]
    a, b = mix.mix(dict(seed=0), raw, "near")
    same, info = mix.mix(dict(seed=0), raw * 2, "near")
    assert b["raw_over"] == 2 and info["raw_over"] == 4 and b["peak_limited"]
    assert b["direct_gain"] == 2 * info["direct_gain"]
    assert np.array_equal(a, same) and b["clipped"] == 0
    raw[3] = np.finfo(np.float32).max
    with np.errstate(over="raise", invalid="raise"):
        y, marks = mix.mix(dict(seed=0), raw, "far")
    assert np.max(np.abs(y)) < 0.95 and marks["peak_limited"]
    json.dumps(marks, allow_nan=False)


def test_activity_threshold_is_fixed_before_scaling():
    raw = np.full(1920, np.float32(0.002), dtype="<f4")
    assert mix.mix(dict(seed=0), raw, "near")[1]["active_blocks"] == 4
    raw[:] = np.nextafter(raw[0], np.float32(0))
    with pytest.raises(ValueError, match="vd54_no_activity"):
        mix.mix(dict(seed=0), raw, "near")


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [0.1] * 1920,
        np.empty(0, dtype="<f4"),
        np.ones((1920, 1), dtype="<f4"),
        np.ones(1920, dtype=np.float64),
        np.ones(1920, dtype=np.int16),
        np.ones(1919, dtype="<f4"),
        np.ones(1921, dtype="<f4"),
        np.ones(120 * 1920, dtype="<f4"),
        np.full(1920, np.inf, dtype="<f4"),
        np.full(1920, np.nan, dtype="<f4"),
        np.zeros(1920, dtype="<f4"),
    ],
)
def test_reject_invalid_or_inactive_input(raw):
    with pytest.raises(ValueError, match="vd54_(native|no_activity)"):
        mix.mix(dict(seed=0), raw, "near")


@pytest.mark.parametrize(
    "case", [None, {}, dict(seed=-1), dict(seed=2**31), dict(seed=True), dict(seed=1.0)]
)
def test_require_valid_seed(case):
    with pytest.raises(ValueError, match="vd54_seed"):
        mix.mix(case, probe(), "far")


def test_profile_set_is_closed():
    assert mix.PROFILES == ("near", "far")
    with pytest.raises(ValueError, match="vd54_profile"):
        mix.mix(dict(seed=0), probe(), "overlap")
