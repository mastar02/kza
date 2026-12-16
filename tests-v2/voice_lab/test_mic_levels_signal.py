"""Independent algebraic and signal-level checks with generated PCM only."""

import hashlib
import math

import experiment as exp
import mic_levels_signal as audio
import pytest
import wake_signal as wake

np = pytest.importorskip("numpy")
SHA = "abcdef01" * 8


def pcm():
    samples = np.zeros(wake.SAMPLES, dtype=np.float32)
    samples[: audio.PREFIX : 2] = 0.00048828125
    samples[audio.PREFIX :] = 0.0625
    return samples


def test_full_sha_seed_pole_and_zero_history():
    wanted = np.random.Generator(np.random.PCG64(int(SHA, 16))).standard_normal(64)
    for i in range(1, len(wanted)):
        wanted[i] += 0.82 * wanted[i - 1]
    assert np.array_equal(audio.background(SHA, 64), wanted)
    assert not np.array_equal(audio.background("0" + SHA[1:], 64), wanted)
    assert not np.array_equal(audio.background(SHA[:-1] + "2", 64), wanted)
    with pytest.raises(exp.Invalid):
        audio.background("bad", 64)


@pytest.mark.parametrize("correlation", [-1, -0.1, 0, 0.1, 1])
def test_quadratic_is_the_positive_root_with_correlated_background(correlation):
    p = np.array([0.002, -0.002] * 8)
    n = np.array([1.0, 1.0] * 8) + correlation * p * 500
    for target in (0.02, math.nextafter(audio.rms(p), math.inf)):
        gain = audio.amplitude(p, n, target)
        assert gain > 0
        assert audio.rms(p + gain * n) == pytest.approx(target, rel=1e-14)
    assert audio.amplitude(p, n, 0.001) == 0
    assert audio.amplitude(p, n, audio.rms(p)) == 0
    with pytest.raises(exp.Invalid):
        audio.amplitude(p, np.zeros_like(n), 0.01)


def test_target_region_truncated_without_moving_the_clock():
    samples = pcm()
    mixes, meta = audio.mixtures(samples, audio.PREFIX, wake.SAMPLES + 1200, SHA)
    assert meta["end_outside"] and meta["original_rms"] == 0.0625
    control, other = audio.mixtures(samples, audio.PREFIX, wake.SAMPLES, SHA)
    assert not other["end_outside"]
    noise = audio.background(SHA, wake.SAMPLES)
    for name, (source_db, prefix_db) in audio.LEVELS.items():
        level = meta["levels"][name]
        assert not level["exceeded"] and level["added_amplitude"] > 0
        assert level["source_rms"] == pytest.approx(10 ** (source_db / 20))
        assert level["prefix_after"] == pytest.approx(10 ** (prefix_db / 20))
        assert np.array_equal(control[name], mixes[name])
        assert not mixes[name].flags.writeable
        expected = (
            samples.astype(np.float64) * level["source_gain"]
            + noise * level["added_amplitude"]
        )
        assert np.array_equal(expected, mixes[name])
        for db in audio.GAINS:
            signal, record = audio.view(samples, mixes, audio.key(name, db))
            assert np.array_equal(
                signal, (expected * 10 ** (db / 20)).astype(np.float32)
            )
            assert record["mix_f64le_sha256"] == level["mix_f64le_sha256"]
    assert np.array_equal(samples, pcm())


def test_prefix_at_or_above_target_is_never_reduced():
    samples = pcm()
    samples[: audio.PREFIX] = 0.125
    mixes, meta = audio.mixtures(samples, audio.PREFIX, wake.SAMPLES, SHA)
    for m, level in meta["levels"].items():
        assert level["exceeded"] and level["added_amplitude"] == 0
        assert level["prefix_before"] == level["prefix_after"]
        assert np.array_equal(
            mixes[m], samples.astype(np.float64) * level["source_gain"]
        )


def test_worker_quantization_mirrored_only_for_hashing():
    samples = pcm()
    full = np.zeros(len(samples), dtype=np.float64)
    full[:9] = [-1.01, -1, -0.99, -0.9899, -0.2000123, 0.99, 1, 1.01, 0.000001]
    signal, record = audio.view(samples, {"A": full}, "A0")
    assert signal[0] < -1 and signal[-1] == 0 and signal[8] > 0
    assert (record["saturated"], record["near_full"], record["over_range"]) == (4, 6, 2)
    expected = np.zeros_like(full, dtype="<i2")
    expected[:9] = [
        math.trunc(float(np.float32(np.clip(x, -1, 1) * 32767))) for x in signal[:9]
    ]
    assert (
        record["effective_s16le_sha256"]
        == hashlib.sha256(expected.tobytes()).hexdigest()
    )
    original, _ = audio.view(samples, {}, "original")
    assert np.array_equal(original, samples) and original is not samples


@pytest.mark.parametrize(
    "fault", ["silence", "shape", "float64", "fraction", "nan", "early", "empty"]
)
def test_reject_invalid_measurement_regions_and_unregistered_pcm(fault):
    samples = pcm()
    onset, end = audio.PREFIX, wake.SAMPLES
    if fault == "silence":
        samples[:] = 0
    elif fault == "shape":
        samples = samples[:-1]
    elif fault == "float64":
        samples = samples.astype(np.float64)
    elif fault == "fraction":
        samples[0] = 0.000001
    elif fault == "nan":
        samples[0] = np.nan
    elif fault == "early":
        onset -= 1
    elif fault == "empty":
        end = onset
    with pytest.raises(exp.Invalid):
        audio.mixtures(samples, onset, end, SHA)


def test_ten_way_rotation():
    assert len(audio.VIEWS) == 10
    assert [audio.order(i)[0] for i in range(10)] == list(audio.VIEWS)
    assert all(sorted(audio.order(i)) == sorted(audio.VIEWS) for i in range(20))
