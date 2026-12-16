"""HF2 in-memory checks with a generated waveform double and no Piper assets."""

import hashlib
import json
import math
from collections import Counter
from importlib import import_module

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
fw = import_module("fresh_wake")


def synth(voice, text, length_scale):
    seed = int.from_bytes(
        hashlib.sha256(f"{voice}:{text}:{length_scale}".encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    n = 32000 if text == fw.BACKGROUND else 1300 + 47 * len(text)
    wave = rng.integers(800, 5800, n).astype(np.float32) / 32768
    wave[::2] *= -1
    wave[:23] = wave[-49:] = 0
    wave[320:780] = 0  # a deliberate internal silence that must survive
    wave.flags.writeable = False
    return wave


def test_locked_inventory_and_pairs():
    plan = fw.recipe()
    encoded = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert json.loads(encoded) == plan
    assert (
        hashlib.sha256(encoded.encode()).hexdigest()
        == "e31da81800bdbe435ee3e6ca7d66b1069482296f469e2fb1936a2724e70fb7fd"
    )
    assert [v[0] for v in fw.VOICES] == [
        "es_ES-mls_9972-low",
        "es_ES-mls_10246-low",
        "es_ES-carlfm-x_low",
        "es_ES-davefx-medium",
    ]
    grid = list(fw.grid())
    assert len(grid) == len({c.key for c in grid}) == 512
    assert (grid[0].key, grid[-1].key) == ("hf2-0-00-0", "hf2-3-31-3")
    assert Counter(c.group for c in grid) == {
        "request": 192,
        "phonetic": 192,
        "named_nonorder": 64,
        "mention": 64,
    }
    assert Counter(c.intent for c in grid) == {
        "off": 64,
        "on": 64,
        "time": 16,
        "temperature": 16,
        "state": 32,
        "none": 320,
    }
    assert Counter((c.voice, c.profile) for c in grid) == {
        (v, p): 32 for v in range(4) for p in fw.PROFILES
    }
    items = plan["items"]
    assert len(set(t["text"] for t in items)) == 32
    assert len(set(t["paused"][0] for t in items[12:24])) == 12
    for target, rival in zip(items[:12], items[12:24], strict=True):
        assert target["paused"][0] == "Nexa" != rival["paused"][0]
        assert target["paused"][1] == rival["paused"][1]
        assert target["text"][4:] == rival["text"][len(rival["paused"][0]) :]


def test_all_512_signals_are_reproducible_complete_and_aligned():
    plan = fw.recipe()
    fingerprints, pauses, pairs = {}, Counter(), {}
    for index, case in enumerate(fw.grid()):
        assert index == case.voice * 128 + case.item * 4 + fw.PROFILES.index(
            case.profile
        )
        calls = []

        def logged(*args):
            calls.append(args)
            return synth(*args)

        info, raw = fw.render(case, logged)
        assert json.loads(json.dumps(info, allow_nan=False)) == info
        assert info["id"] == case.key and info["profile"] == case.profile
        assert info["request"] == (case.item < 12)
        assert info["named"] == (case.item < 12 or 24 <= case.item < 28)
        assert len(raw) == 2 * info["samples"] and len(raw) % 2560 == 0
        assert hashlib.sha256(raw).hexdigest() == info["pcm_sha256"]
        fingerprints[case.key] = info["pcm_sha256"]
        units = np.frombuffer(raw, "<i2").astype(np.int32)
        assert abs(units).max() <= round(32768 * 0.94)
        assert info["onset"] == info["source_start"] + 23 == 32 * 1280 + info["phase"]
        assert 0 <= info["phase"] < 1280
        assert info["end"] == info["source_end"] - 49
        assert 40 * 1280 <= info["samples"] - info["mix_end"] < 41 * 1280
        assert info["room_end"] == info["source_end"] + (
            0 if case.profile == "brisk" else 137 * 16
        )
        parts = plan["items"][case.item][
            "paused" if case.profile == "pause_echo" else "continuous"
        ]
        scale = round(fw.VOICES[case.voice][2] * (0.91, 1.08, 1.0, 0.96)[index % 4], 6)
        expected = [(case.voice, text, scale) for text in parts]
        if case.profile == "tv_mix":
            other = (case.voice + 1) % 4
            expected.append((other, fw.BACKGROUND, fw.VOICES[other][2]))
            assert info["background_voice"] == other != case.voice
            assert info["background_onset"] + 6400 == info["onset"]
            assert info["background_end"] - info["background_start"] == 32000
            assert info["overlap_samples"] > 0
            assert info["mix_end"] == max(info["room_end"], info["background_end"])
        else:
            assert (
                info["mix_end"] == info["room_end"] and "background_voice" not in info
            )
        assert expected == calls
        lengths = [1300 + 47 * len(text) for text in parts]
        assert (
            info["source_end"] - info["source_start"]
            == sum(lengths) + 16 * info["pause_ms"]
        )
        if case.profile == "pause_echo":
            pauses[info["pause_ms"]] += 1
        else:
            assert info["pause_ms"] == 0
        if case.group == "mention":
            assert info["name_onset"] == info["onset"] + lengths[0]
            assert info["name_end"] == info["name_onset"] + lengths[1] - 72
            assert info["onset"] < info["name_onset"] < info["name_end"] < info["end"]
        elif case.group == "phonetic":
            assert info["name_onset"] is None and info["name_end"] is None
        else:
            assert info["name_onset"] == info["onset"]
            assert info["name_end"] == (
                info["source_start"] + lengths[0] - 49 if info["pause_ms"] else None
            )
        condition = (
            info["seed"],
            info["phase"],
            info["pause_ms"],
            info["length_scale"],
            raw[:32000],
        )
        key = (case.voice, case.pair, case.profile)
        if case.group == "request":
            pairs[key] = condition
        elif case.group == "phonetic":
            assert condition == pairs.pop(key)
    assert not pairs and len(set(fingerprints.values())) == 512
    assert pauses == {200: 32, 360: 32, 520: 32, 680: 32}
    for case in reversed(list(fw.grid())):
        info, raw = fw.render(case, synth)
        assert (
            fingerprints[case.key]
            == info["pcm_sha256"]
            == hashlib.sha256(raw).hexdigest()
        )


@pytest.mark.parametrize("profile", fw.PROFILES)
def test_signal_parity_with_independent_gain_echo_and_noise_composition(profile):
    case = fw.Case(3, 31, profile)
    waves = []

    def callback(*args):
        signal = synth(*args).astype(np.float64)
        waves.append(signal)
        return signal

    meta, pcm = fw.render(case, callback)
    # One continuous source with inserted silence. Retain all original leading,
    # trailing and interior zeros, even when the background outlasts the target.
    direct = np.concatenate(
        [waves[0], waves[1], np.zeros(meta["pause_ms"] * 16), waves[2]]
    )
    source = np.concatenate(waves[:3])
    desired = (0.043, 0.012, 0.024, 0.026)[fw.PROFILES.index(profile)]
    direct *= min(desired / np.sqrt((source**2).mean()), 0.65 / abs(source).max())
    ref = np.zeros(meta["samples"])
    start = meta["onset"] - 23
    for delay, gain in [(0, 1), (19, 0.3), (61, -0.16), (137, 0.09)]:
        if profile != "brisk" or delay == 0:
            i = start + delay * 16
            ref[i : i + len(direct)] += gain * direct
    if profile == "tv_mix":
        bg = waves[-1]
        start -= 6400
        ref[start : start + len(bg)] += bg * min(
            0.009 / np.sqrt((bg**2).mean()), 0.2 / abs(bg).max()
        )
    idx = fw.PROFILES.index(profile)
    rng = np.random.default_rng([20261216, 2, 3, 31, idx])
    white = rng.standard_normal(len(ref))
    rms = (0.00065, 0.0022, 0.0013, 0.0018)[idx]
    taps = [1, 0.73, 0.41, 0.20]
    for delay, tap in enumerate(taps):
        ref[delay:] += white[: len(ref) - delay] * (tap * rms / math.hypot(*taps))
    ref *= min(1, 0.94 / abs(ref).max())
    np.testing.assert_array_equal(np.frombuffer(pcm, "<i2"), np.rint(32768 * ref))


def test_a_callback_may_reuse_a_scratch_buffer():
    buf = np.zeros(2000, dtype=np.float64)

    def fresh(_, text, _scale):
        return np.full(2000, len(text) * 0.005)

    def shared(*args):
        buf[:] = fresh(*args)
        return buf

    case = fw.Case(0, 28, "pause_echo")
    assert fw.render(case, fresh) == fw.render(case, shared)


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, "brisk"),
        (4, 0, "brisk"),
        (False, 0, "brisk"),
        (0, -1, "brisk"),
        (0, 32, "brisk"),
        (0, True, "brisk"),
        (0, 0, "other"),
        (0, 0, None),
    ],
)
def test_no_unknown_key_or_voice(args):
    with pytest.raises(Invalid, match="hf2_case"):
        fw.Case(*args)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        None,
        np.ones(319),
        np.ones((320, 1)),
        np.ones(320, dtype=np.int16),
        np.ones(320, dtype=np.float16),
        np.zeros(320),
        np.full(320, 0.002),
        np.full(320, np.nan),
        np.full(320, np.inf),
    ],
)
def test_no_silent_coercion_of_invalid_or_absent_speech(bad):
    with pytest.raises(Invalid):
        fw.render(fw.Case(1, 2, "brisk"), lambda *_: bad)


def test_missing_vocal_overlap_fails_even_if_array_extents_overlap():
    def silent_tail(voice, text, scale):
        if text == fw.BACKGROUND:
            return np.r_[np.ones(1000) * 0.1, np.zeros(16000)]
        return synth(voice, text, scale)

    with pytest.raises(Invalid, match="hf2_no_overlap"):
        fw.render(fw.Case(1, 4, "tv_mix"), silent_tail)


def test_aligned_echo_peaks_are_attenuated_once_not_clipped():
    wave = np.zeros(20_000, dtype=np.float64)
    peak = 137 * 16
    wave[[0, peak - 19 * 16, peak]] = 1.0
    wave[peak - 61 * 16] = -1.0
    info, pcm = fw.render(fw.Case(0, 0, "quiet_room"), lambda *_: wave)
    assert info["direct_gain"] == 0.65 and 0 < info["mix_gain"] < 1
    units = np.frombuffer(pcm, "<i2")
    assert units[info["source_start"] + peak] == round(0.94 * 32768)
    assert not np.isin(units, [-32768, 32767]).any()
