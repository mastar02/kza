"""VD86-S. Artificial ramps, impulses and tones only."""

from hashlib import sha256
import json

import numpy as np
import pytest

import fresh_mix as mix
import voice_design_mix as vd54

SEED = 2026122003
PCM = {
    "near": "4371b67a8753ec6b7acfc47589d2f9d08afcbf7eebaa073b54db4c9108a5f7d0",
    "far": "b27667d81e759a73c2caab2a4218fa792a06f98c5f14323eefd22709c58c626c",
    "overlap": "0f61ec818d20770d33d0557a35c5634ec72a6714c37ed12642da10cbc962db2d",
    "music": "445604f0ca4bb1b577ca3012a6f0596b625b4595e0970dd765891ce2312e1724",
}


def ramp(frames=6, step=43):
    i = np.arange(1920 * frames)
    y = (((i * step + 13) % 251 - 125) / 128).astype("<f4")
    y[:480] = y[-480:] = 0
    y[4 * 480 : 7 * 480] = 0
    return np.frombuffer(y.tobytes(), dtype="<f4")


def rms(x):
    return np.mean(x.astype(np.float64) ** 2) ** 0.5


def test_pinned_artificial_bank_readonly_pure_in_both_orders():
    raw, other = ramp(), ramp(9, 73)
    saved = raw.tobytes(), other.tobytes()
    state = np.random.get_state()
    first = {}
    assert mix.PROFILES == tuple(PCM)
    for profile in (*mix.PROFILES, *reversed(mix.PROFILES)):
        bg = other if profile == "overlap" else None
        pcm, marks = mix.mix(SEED, raw, profile, bg)
        assert json.loads(json.dumps(marks, allow_nan=False)) == marks
        assert marks["profile"] == profile
        assert marks["raw_sha256"] == sha256(saved[0]).hexdigest()
        assert marks["raw_samples"] == raw.size
        assert pcm.dtype == np.dtype("<f4") and pcm.shape == (marks["samples"],)
        assert not np.shares_memory(raw, pcm) and not np.shares_memory(other, pcm)
        assert np.isfinite(pcm).all() and marks["clipped"] == 0
        assert np.max(np.abs(pcm)) == marks["mixed_peak"] < 1
        assert marks["mixed_rms"] == pytest.approx(rms(pcm))
        units = (pcm * 32768).astype("<i2")
        assert np.array_equal(units.astype(np.float32) / 32768, pcm)
        assert (
            sha256(units.tobytes()).hexdigest() == marks["pcm_sha256"] == PCM[profile]
        )
        assert (marks["active_onset"], marks["active_end"], marks["active_blocks"]) == (
            39680,
            46720,
            19,
        )
        if profile in first:
            prior, prior_info = first[profile]
            assert pcm.tobytes() == prior.tobytes() and marks == prior_info
            assert not np.shares_memory(pcm, prior) and marks is not prior_info
        else:
            first[profile] = (pcm, marks)
    assert (raw.tobytes(), other.tobytes()) == saved
    after = np.random.get_state()
    assert after[0] == state[0] and after[2:] == state[2:]
    assert np.array_equal(after[1], state[1])


@pytest.mark.parametrize("frames", [1, 90, 91, 119])
@pytest.mark.parametrize("seed", [0, 1, 2, 2**31 - 1])
def test_four_phases_both_sides_of_tail_limit_and_legacy_exactness(frames, seed):
    raw = np.full(frames * 1920, 0.125, dtype="<f4")
    other = np.full(1920, -0.25, dtype="<f4")
    reference = {p: vd54.mix(dict(seed=seed), raw, p) for p in ("near", "far")}
    for profile in mix.PROFILES:
        bg = other if profile == "overlap" else None
        pcm, m = mix.mix(seed, raw, profile, bg)
        if profile in reference:
            old, original = reference[profile]
            assert np.array_equal(pcm, old) and m == original
        else:
            for field, value in reference["far"][1].items():
                if field not in ("profile", "mixed_peak", "mixed_rms", "pcm_sha256"):
                    assert m[field] == value
        phase = (seed % 4) * 320
        tail = min(66, 187 - 30 - frames - int(bool(phase)))
        assert m["phase"] == phase
        assert m["onset"] == m["active_onset"] == 38400 + phase
        assert m["end"] == m["active_end"] == m["onset"] + frames * 1280
        assert m["room_end"] == m["end"] + (0 if profile == "near" else 1760)
        assert m["tail_frames"] == (len(pcm) - m["end"]) // 1280 == tail
        assert m["tail_shortened"] is (tail < 66)
        assert m["tail_missing_frames"] == 66 - tail
        assert len(pcm) % 1280 == 0 and len(pcm) <= 187 * 1280
        assert len(pcm) - m["room_end"] >= 35 * 1280


@pytest.mark.parametrize("seed,delay", [(0, 320), (4, 640), (8, 960)])
def test_impulse_delay_filter_no_loop_and_one_rounding_of_the_sum(seed, delay):
    raw = ramp()
    other = np.zeros(1920 * 2, dtype="<f4")
    other[600] = 0.25
    far, _ = mix.mix(seed, raw, "far")
    pcm, m = mix.mix(seed, raw, "overlap", other)
    info = m["interference"]
    start, end = info["onset"], info["end"]
    assert info["delay"] == start - m["onset"] == delay
    assert end - start == 2560 and not info["truncated"]
    assert info["raw_sha256"] == sha256(other.tobytes()).hexdigest()
    assert info["raw_samples"] == other.size
    assert np.array_equal(far[:start], pcm[:start])
    assert np.array_equal(far[end:], pcm[end:])
    delta = pcm[start:end].astype(float) - far[start:end]
    assert np.argmax(np.abs(delta)) == 400
    dry = vd54._resample(other.astype(float))
    expected = np.convolve(dry, [1 / 16, 0.25, 0.375, 0.25, 1 / 16], "same")
    expected *= info["gain"]
    assert np.max(abs(delta - expected)) <= 1 / 32768
    assert info["peak"] == np.max(abs(expected))
    analog = mix._far(seed, raw, m)
    assert np.array_equal(far * 32768, np.rint(analog * 32768))
    actual = pcm[start:end] * 32768
    assert np.array_equal(actual, np.rint((analog[start:end] + expected) * 32768))
    assert not np.array_equal(actual, np.rint((far[start:end] + expected) * 32768))


@pytest.mark.parametrize("profile,ratio", [("overlap", 0.5), ("music", 0.25)])
def test_level_is_relative_to_actual_direct_rms_on_full_and_shared_support(
    profile, ratio
):
    raw = np.zeros(1920 * 8, dtype="<f4")
    raw[1000] = 2.0
    bg = ramp(12, 73) if profile == "overlap" else None
    far, _ = mix.mix(SEED, raw, "far")
    pcm, m = mix.mix(SEED, raw, profile, bg)
    assert m["peak_limited"] and m["direct_rms"] < 0.016
    info = m["interference"]
    expected = ratio * m["direct_rms"]
    assert max(info["rms"], info["overlap_rms"]) == pytest.approx(expected)
    assert info["target_rms"] == expected
    start, end = info["onset"], info["end"]
    delta = pcm.astype(float) - far
    for name, lo, hi in (
        ("rms", start, end),
        ("overlap_rms", max(start, m["onset"]), min(end, m["end"])),
    ):
        measured = rms(delta[lo:hi])
        assert 0 < measured < m["direct_rms"]
        assert measured == pytest.approx(info[name], abs=1 / 32768)


def test_music_has_chord_modulation_and_seed_phase_in_lead_and_tail():
    raw = ramp()
    chords = []
    for seed in [0, 4]:
        far, _ = mix.mix(seed, raw, "far")
        y, m = mix.mix(seed, raw, "music")
        info = m["interference"]
        assert (info["onset"], info["end"], info["delay"]) == (0, y.size, None)
        assert info["raw_samples"] is info["raw_sha256"] is None
        assert not info["truncated"]
        music = y.astype(float) - far
        assert np.all(np.any(music.reshape(-1, 1280), axis=1))
        # Two whole seconds of lead resolve the slow modulation at 0.5 Hz.
        spectrum = abs(np.fft.rfft(music[:32000])) / 16000
        for tone in (196, 247, 294, 392):
            i = 2 * tone
            assert spectrum[i] == pytest.approx(0.65 * info["gain"], abs=1e-6)
            for side, depth in [(1, 0.05), (4, 0.125)]:
                for sign in [-1, 1]:
                    assert spectrum[i + side * sign] == pytest.approx(
                        depth * info["gain"], abs=1e-6
                    )
        chords.append(music)
    assert not np.allclose(*chords, atol=1 / 32768)


def test_secondary_is_truncated_only_at_output_bound():
    raw, other = ramp(1), ramp(119, 73)
    pcm, m = mix.mix(0, raw, "overlap", other)
    info = m["interference"]
    assert info["raw_samples"] == 119 * 1920 and info["truncated"]
    assert info["end"] == pcm.size and info["onset"] == m["onset"] + 320
    assert m["end"] == m["onset"] + 1280
    assert m["tail_frames"] == 66 and len(pcm) == 97 * 1280


def reject(reason, *args):
    with pytest.raises(ValueError) as caught:
        mix.mix(*args)
    assert caught.value.args == (reason,)
    return reason in mix.MIX_FAILURES


def test_background_validity_and_activity_at_both_sides_of_intersection():
    raw = ramp(1)
    x = np.zeros(1920, dtype="<f4")
    x[:480] = np.nextafter(np.float32(0.002), np.float32(0))
    assert reject("vd86_background_no_activity", 8, raw, "overlap", x)
    # Sixty ms of delay leaves exactly the first twenty ms in common.
    x[480:960] = np.float32(0.002)
    assert reject("vd86_no_overlap", 8, raw, "overlap", x)
    x[:480] = np.float32(0.002)
    mix.mix(8, raw, "overlap", x)
    assert reject("vd54_no_activity", 8, x * 0, "music")
    assert not reject("vd86_same_background", 8, raw, "overlap", raw.copy())


@pytest.mark.parametrize("sign", [-1, 1])
def test_coincident_peaks_reject_the_slot_without_clamping_or_retry(sign):
    raw = np.zeros(3 * 1920, dtype="<f4")
    bg = raw.copy()
    raw[1200] = bg[720] = sign
    assert mix.mix(0, raw, "far")[1]["clipped"] == 0
    assert reject("vd54_saturation", 0, raw, "overlap", bg)


def test_inaudible_or_absent_layer_never_becomes_a_success(monkeypatch):
    raw = ramp(1)
    bg = np.ones(2 * 1920, dtype="<f4")
    bg[2500:] = 1e12
    assert reject("vd86_no_interference", 0, raw, "overlap", bg)
    resample = vd54._resample
    monkeypatch.setattr(
        vd54,
        "_resample",
        lambda x: np.zeros(2560) if x.size == bg.size else resample(x),
    )
    assert reject("vd86_background_no_baseband", 0, raw, "overlap", bg)
    monkeypatch.setattr(vd54, "_resample", lambda _: np.zeros(1280))
    assert reject("vd54_no_baseband", 0, raw, "music")


@pytest.mark.parametrize("profile", ["near", "far", "music"])
def test_other_profiles_never_take_speech(profile):
    assert not reject("vd86_background", 0, ramp(), profile, ramp(9, 73))


@pytest.mark.parametrize("seed", [None, True, 0.0, np.int64(3), -1, 2**31, {"seed": 1}])
def test_bad_seed_is_a_contract_error(seed):
    assert not reject("vd54_seed", seed, ramp(), "music")


@pytest.mark.parametrize("profile", ["", "near ", "ambient", 0, None, ["far"]])
def test_closed_profiles(profile):
    assert not reject("vd86_profile", 0, ramp(), profile)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [0.25] * 1920,
        np.ones(1920),
        np.ones(1920, dtype=">f4"),
        np.ones(1920, dtype="<i2"),
        np.ones((1, 1920), dtype="<f4"),
        np.ones(0, dtype="<f4"),
        np.ones(1919, dtype="<f4"),
        np.ones(1921, dtype="<f4"),
        np.ones(120 * 1920, dtype="<f4"),
        np.full(1920, np.inf, dtype="<f4"),
        np.full(1920, np.nan, dtype="<f4"),
    ],
)
def test_malformed_signal_is_never_an_acoustic_skip(bad):
    assert not reject("vd86_background", 0, ramp(), "overlap", bad)
    assert not reject("vd54_native", 0, bad, "music")
