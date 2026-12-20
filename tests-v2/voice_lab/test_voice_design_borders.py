"""Synthetic VD54-Z contrasts. No decoder, file or external waveform."""

from dataclasses import replace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import voice_design_borders as z
from voice_design_intervals import Inventory
import voice_design_mix as mix
import voice_design_pass as vd

F = 1280
M = 2 * F


def _empty():
    lost = ({}, "forward", "near", None, {"status": "truncated"})
    return Inventory(
        [lost] * 480,
        ([None] * 480, [None] * 480),
        {},
        {name: [None] * 480 for name in vd.CORE},
        {},
    )


def _mix(profile="near", seed=102, frames=8):
    # The source starts in the middle of a frame and is active at both ends.
    raw = np.cos(np.arange(frames * 1920) * 0.077).astype("<f4")
    case = dict(seed=seed)
    x, marks = mix.mix(case, raw, profile)
    marks["status"] = "ok"
    return case, "forward", profile, x, marks


def _put(inv, i, slot, lo=None, hi=None):
    case, order, profile, x, marks = slot
    x = np.frombuffer(x.tobytes(), dtype="<f4")
    inv.slots[i] = case, order, profile, x, marks
    inv.views["whole"][i] = sha(x)
    inv.pcm.setdefault(sha(x), x)
    for name, arm in zip(("a", "b"), inv.arms, strict=True):
        arm[i] = dict(clips=[])
        if lo is not None:
            arm[i]["clips"].append(dict(start=lo, end=hi))
            clip = np.frombuffer(x[lo:hi].tobytes(), dtype="<f4")
            inv.views[name][i] = sha(clip)
            inv.pcm.setdefault(sha(clip), clip)


def _inventory():
    inv = _empty()
    _put(inv, 0, _mix(), 31 * F, 42 * F)
    return inv


@pytest.mark.parametrize("profile", ["near", "far"])
@pytest.mark.parametrize("late", [False, True])
def test_exact_borders_and_uniform_noise_clock_at_plus_and_minus_40_ms(profile, late):
    inv = _empty()
    slot = _mix(profile)
    case, _, _, wave, marks = slot
    lo = (30 + late) * F
    hi = 42 * F
    assert lo - marks["active_onset"] == (640 if late else -640)
    _put(inv, 0, slot, lo, hi)
    pcm, views = z.matrix(inv)
    clip = wave[lo:hi]
    # Recreate the original bed independently. Both the DC adjustment and
    # level are based on the entire WAV. Cutting before scaling is incorrect.
    rng = np.random.Generator(np.random.PCG64(case["seed"]))
    y = np.convolve(rng.standard_normal(wave.size), 0.82 ** np.arange(64))[: wave.size]
    y -= y.mean()
    y *= mix.LEVELS[profile][1] / np.sqrt(np.mean(y**2))
    # Going through S16 also maps a negative rounded zero to positive zero.
    bed = np.rint(y * 32768).astype("<i2").astype("<f4") / 32768
    blank = np.zeros(F, dtype="<f4")
    expected = dict(
        a=clip,
        pre=wave[lo - M : hi],
        pre_zero=np.r_[blank, blank, clip],
        post_silence=np.r_[clip, blank, blank],
        pre_last=np.r_[blank, wave[lo - F : lo], clip],
        pre_floor=np.r_[blank, bed[lo - F : lo], clip],
        pre_noise=np.r_[bed[lo - M : lo], clip],
        sandwich=np.r_[blank, clip, blank],
        pre_short=np.r_[blank, clip],
    )
    assert tuple(views) == tuple(expected) == z.VIEWS
    for name, signal in expected.items():
        assert views[name] == [sha(signal)] + [None] * 479
        assert pcm[views[name][0]].tobytes() == signal.tobytes()
    assert (views["pre_last"] != views["pre_floor"]) == late
    assert (views["pre"] != views["pre_noise"]) == late
    _, original = vd.matrix(inv, True)
    for name in ("a", "pre", "pre_zero"):
        assert views[name] == original[name]


def test_repeated_syntheses_and_changed_labels_keep_one_frozen_signal_per_digest():
    inv = _inventory()
    case, _, profile, x, marks = inv.slots[0]
    _put(inv, 240, (case, "reverse", profile, x, marks), 31 * F, 42 * F)
    _put(inv, 1, _mix("far"), 31 * F, 42 * F)
    pcm, views = z.matrix(inv)
    assert all(row[0] == row[240] for row in views.values())
    expected = dict.fromkeys(row[i] for i in (0, 1) for row in views.values())
    assert list(pcm) == list(expected)
    for key, x in pcm.items():
        assert x.dtype == np.dtype("<f4") and x.ndim == 1 and x.flags.c_contiguous
        assert sha(x) == key and not x.flags.writeable
        assert type(x.base) is bytes and len(x.base) == x.nbytes
        with pytest.raises(ValueError):
            x.setflags(write=True)
    case.update(request=False, text="ignored", split="evaluation")
    marks.update(active_onset=12, active_end=13)
    for arm in inv.arms:
        arm[0]["clips"].append(dict(start=0, end=43 * F))
        arm[0]["clips"][0].update(leading_speech_cut=True, command_tail="unknown")
    again, index = z.matrix(inv)
    assert index == views and list(again) == list(pcm)
    assert all(pcm[key].tobytes() == again[key].tobytes() for key in pcm)


def test_swapped_arms_and_different_timers_ignore_only_metadata_for_same_pcm():
    inv = _inventory()
    for i, (seed, frames) in enumerate(((100, 1), (101, 119), (103, 2)), start=1):
        _put(inv, i, _mix("far", seed, frames), 31 * F, 42 * F)
    for i, arm in enumerate(inv.arms):
        arm[0]["clips"][0]["shadow_ms"] = 11 + i
    pcm, views = z.matrix(inv)
    other, swapped = z.matrix(replace(inv, arms=inv.arms[::-1]))
    assert views == swapped and list(pcm) == list(other)
    assert views["a"][:4] == inv.views["a"][:4]
    for i in range(4):
        # Moving a block of zeroes preserves the entire original interval.
        clip = pcm[views["a"][i]].tobytes()
        assert pcm[views["pre_zero"][i]][M:].tobytes() == clip
        assert pcm[views["post_silence"][i]][:-M].tobytes() == clip
        assert pcm[views["sandwich"][i]][F:-F].tobytes() == clip
        assert pcm[views["pre_short"][i]][F:].tobytes() == clip


def test_common_population_including_exact_cap_and_no_real_suffix():
    inv = _empty()
    slot = _mix()
    end = slot[3].size
    _put(inv, 0, slot, end - 6 * F, end)
    _put(inv, 1, slot, F, end - 30 * F)
    _put(inv, 2, slot, M, vd.CAPTURE_LIMIT)
    _put(inv, 3, slot, M, vd.CAPTURE_LIMIT + 1)
    _put(inv, 4, slot)
    pcm, views = z.matrix(inv)
    for row in views.values():
        assert len(row) == 480 and [i for i, key in enumerate(row) if key] == [0, 2]
    assert inv.views["a"][1] and inv.views["a"][3]
    assert np.count_nonzero(pcm[views["post_silence"][0]][-M:]) == 0
    assert pcm[views["pre"][2]].size == vd.CAPTURE_LIMIT
    assert pcm[views["pre_short"][2]].size == vd.CAPTURE_LIMIT - F
    assert set(pcm) == {key for row in views.values() for key in row if key}


def test_missing_first_margin_never_falls_back_to_a_later_publication():
    inv = _empty()
    _put(inv, 0, _mix(), 0, 14 * F)
    for arm in inv.arms:
        arm[0]["clips"].append(dict(start=31 * F, end=42 * F))
    with pytest.raises(Invalid, match="vd54z_empty"):
        z.matrix(inv)


@pytest.mark.parametrize("damaged", [np.float32(-0.0), np.float32(0.25 / 32768)])
def test_pcm_must_round_trip_through_exact_s16_even_if_rounded_codes_match(damaged):
    inv = _empty()
    slot = _mix()
    x, marks = slot[-2:]
    x[33 * F] = damaged
    marks["pcm_sha256"] = sha((x * 32768).astype("<i2"))
    _put(inv, 0, slot, 31 * F, 42 * F)
    with pytest.raises(Invalid, match="vd54z_codes"):
        z.matrix(inv)


@pytest.mark.parametrize("profile", ["near", "far"])
@pytest.mark.parametrize("side", ["start", "stop"])
def test_floor_validation_on_both_sides_even_with_rebound_wave_and_codes(profile, side):
    inv = _empty()
    slot = _mix(profile, frames=mix.MAX_FRAMES)
    x, marks = slot[-2:]
    assert marks["tail_shortened"]
    index = marks["onset"] - 1 if side == "start" else marks["room_end"]
    x[index] += 1 / 32768
    marks["pcm_sha256"] = sha((x * 32768).astype("<i2"))
    _put(inv, 0, slot, 31 * F, 42 * F)
    with pytest.raises(Invalid, match="vd54z_floor"):
        z.matrix(inv)


@pytest.mark.parametrize(
    "damage",
    [
        "seed",
        "profile",
        "clock",
        "codes",
        "position",
        "missing_clip",
        "variant",
        "both",
        "copied_digest",
        "extra",
        "mutable",
        "grid",
        "bad_bounds",
        "unaligned",
        "absent",
        "missing_wave",
        "unpublished",
    ],
)
def test_damaged_inputs_are_not_counted_as_omissions(damage):
    inv = _inventory()
    case, _, _, wave, marks = inv.slots[0]
    left, right = inv.arms
    if damage == "seed":
        case["seed"] += 4  # Same phase, different noise.
    if damage == "profile":
        marks["profile"] = "far"
    if damage == "clock":
        marks["room_end"] += F
    if damage == "codes":
        marks["pcm_sha256"] = sha(wave)
    if damage == "position":
        right[0]["clips"][0]["start"] -= F
    if damage == "missing_clip":
        right[0]["clips"].clear()
    if damage == "variant":
        inv.views["b"][0] = inv.views["whole"][0]
    if damage == "both":
        for arm in inv.arms:
            arm[0]["clips"][0]["end"] -= 1
    if damage == "copied_digest":
        inv.views["b"][0] = inv.views["a"][0] = inv.views["whole"][0]
    if damage == "extra":
        inv.pcm["0" * 64] = wave
    if damage == "mutable":
        inv.pcm[sha(wave)] = wave.copy()
    if damage == "grid":
        inv.views["a"].pop()
    if damage == "bad_bounds":
        left[0]["clips"][0]["end"] = wave.size + 1
    if damage == "unaligned":
        left[0]["clips"][0]["start"] -= 1
    if damage == "absent":
        left[1] = dict(clips=[])
    if damage == "missing_wave":
        inv.slots[0] = inv.slots[1]
    if damage == "unpublished":
        for arm in inv.arms:
            arm[0]["clips"].clear()
    with pytest.raises(Invalid):
        z.matrix(inv)
