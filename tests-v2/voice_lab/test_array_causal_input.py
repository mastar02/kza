"""AR380. Synthetic observations only, without loading a detector or a bank."""

from math import sqrt
import struct

import numpy as np
import pytest

import array_causal_input as wire
from experiment import Invalid
from test_array_objection import F, _scene, _voice
from test_array_rivals import _data


def _serial(samples):
    energy = 0.0
    for sample in samples:
        energy += float(sample) * float(sample)
    return sqrt(energy / F)


def test_native_fields_are_exact_little_endian_in_role_order_from_frame_zero():
    scene = _scene(n=40)
    waves, scores, _ = scene
    rng = np.random.default_rng(380)
    for role in range(4):
        waves[role][:] = rng.uniform(-1, 1, waves[role].size)
        scores[role][:] = rng.uniform(0, 0.45, 40).astype("<f4").tolist()
    # These frames straddle an F32 midpoint under serial F64 accumulation.
    waves[0][:F] = 2**-27
    waves[0][:2] = [1.0, 0.00020662142196670175]
    waves[1][:F] = waves[0][:F][::-1]
    scores[0][0] = -0.0
    slot, mixes, _, vads = _data(scene, at=25)
    slot["events"][0].update(winner=2, start=3 * F, samples=29 * F + 640)
    slot.update(detected=[True] * 4, id="unreported", profile="unreported")
    hits = ([0, 25], [8, 25], [25, 27, 29], [0, 25, 27, 28, 30])
    expected = bytearray()
    masks = {0: 9, 8: 2, 25: 15, 27: 12, 28: 8}
    for i in range(29):
        for track in mixes:
            expected += struct.pack("<f", _serial(track[i * F : (i + 1) * F]))
        for track in vads:
            expected += struct.pack("<f", track[i])
        expected.append(masks.get(i, 0))
    assert expected[:4] != expected[4:8]
    result = wire.build(slot, mixes, hits, vads)
    assert result == dict(
        winner=2, at=25, delivery=32, signal=bytes(expected), expected=0
    )
    assert type(result["signal"]) is bytes and len(result["signal"]) == 29 * 33
    assert all(type(result[k]) is int for k in ("winner", "at", "delivery", "expected"))


@pytest.mark.parametrize(
    ("delta", "delivery", "bits"),
    [(-3 * F, 29, 1), (-640, 31, 1), (0, 32, 7), (640, 32, 7), (F, 33, 7)],
)
def test_delivery_is_absolute_not_rounded_and_does_not_shorten_diagnostic(
    delta, delivery, bits
):
    slot, mixes, hits, vads = _data()
    before = wire.build(slot, mixes, hits, vads)
    slot["events"][0].update(start=15 * F, samples=17 * F + delta)
    assert wire.build(slot, mixes, hits, vads) == dict(
        before, delivery=delivery, expected=bits
    )
    assert len(before["signal"]) == 32 * 33


@pytest.mark.parametrize(
    ("at", "frames", "bits"), [(14, 18, 0), (15, 19, 7), (16, 19, 0), (18, 19, 0)]
)
def test_end_of_available_evidence_is_not_padded(at, frames, bits):
    scene = _scene(n=19)
    for role, level in enumerate((0.02, 0.04, 0.04)):
        _voice(scene, role, 10, level)
    row = wire.build(*_data(scene, at))
    assert row["delivery"] == 19 and row["expected"] == bits
    assert len(row["signal"]) == frames * 33


def test_eligibility_may_first_be_known_half_a_frame_after_delivery():
    scene = _scene()
    for role, level in enumerate((0.02, 0.04, 0.04)):
        _voice(scene, role, 29, level)
    slot, mixes, hits, vads = _data(scene)
    event = slot["events"][0]
    event.update(start=13 * F, samples=19 * F - 640)
    diagnostic = wire.build(slot, mixes, hits, vads)
    assert diagnostic["expected"] == 1 and diagnostic["delivery"] == 31
    assert len(diagnostic["signal"]) == 32 * 33
    event["samples"] += 640
    assert wire.build(slot, mixes, hits, vads) == dict(
        diagnostic, expected=7, delivery=32
    )
    vads[0][31] = 0.0
    assert wire.build(slot, mixes, hits, vads)["expected"] == 0


def test_previous_verdict_must_still_match_when_provided():
    slot, mixes, hits, vads = _data()
    row = wire.build(slot, mixes, hits, vads)
    slot["objection"] = dict(eligible=True, relative=True, joint=True)
    assert wire.build(slot, mixes, hits, vads) == row
    slot["objection"]["joint"] = False
    with pytest.raises(Invalid, match="^ar378_previous$"):
        wire.build(slot, mixes, hits, vads)


def test_empty_complete_delivery_can_still_have_a_trigger():
    data = _data(_scene(n=1), 0)
    data[0]["events"][0]["samples"] = 640
    row = wire.build(*data)
    assert row["delivery"] == row["expected"] == 0
    assert len(row["signal"]) == 33 and row["signal"][-1] == 1


def test_future_hits_levels_and_vads_do_not_change_bytes_or_new_bits():
    slot, mixes, hits, vads = _data()
    baseline = wire.build(slot, mixes, hits, vads)
    assert baseline["expected"] == 7
    assert wire.rivals.assess(slot, mixes, hits, vads)["joint"]
    for i, wave in enumerate(mixes):
        changed = wave.copy()
        changed[32 * F :] = -1.0
        changed.flags.writeable = False
        mixes[i] = changed
        vads[i][32:] = [1.0] * 4
        hits[i].extend([32, 35])
        slot["detected"][i] = True
    assert not wire.rivals.assess(slot, mixes, hits, vads)["joint"]
    assert wire.build(slot, mixes, hits, vads) == baseline
    # The preceding frame is still inside the decision, including its mask.
    hits[1].insert(0, 31)
    one = wire.build(slot, mixes, hits, vads)
    assert one["expected"] == 3 and one["signal"][-1] == 2
    hits[2].insert(0, 31)
    neither = wire.build(slot, mixes, hits, vads)
    assert neither["expected"] == 1 and neither["signal"][-1] == 6


@pytest.mark.parametrize(
    "why", ["absent", "multiple", "recovered", "clipped", "ambiguous", "clock"]
)
def test_no_fallback_or_stream_if_the_clock_is_excluded(why):
    slot, _, hits, vads = _data()
    events = slot["events"]
    if why == "clock":
        slot["clock_ok"] = False
        hits[0].clear()
    elif why == "absent":
        events.clear()
    elif why == "multiple":
        events.append(dict(events[0]))
    else:
        events[0][why] = True
    assert wire.build(slot, None, hits, vads) is None


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("winner", False, "winner"),
        ("ambiguous", 0, "event"),
        ("samples", 28 * F, "interval"),
        ("samples", 32 * F + 1, "interval"),
    ],
)
def test_invalid_marker_does_not_become_a_missing_vote(key, value, reason):
    data = _data()
    data[0]["events"][0][key] = value
    with pytest.raises(Invalid, match=f"^ar378_{reason}$"):
        wire.build(*data)


@pytest.mark.parametrize("track", [[1, 1], [2, 1], [36], [-1], [False], [31.0]])
def test_mask_requires_strict_order_and_valid_indices(track):
    data = _data()
    data[2][1] = track
    with pytest.raises(Invalid, match="^ar378_crossings$"):
        wire.build(*data)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (True, "ar228_vad"),
        (0, "ar228_vad"),
        (float("nan"), "ar228_vad"),
        (float("inf"), "ar228_vad"),
        (-0.01, "ar228_vad"),
        (1.01, "ar228_vad"),
        (0.5 - 2**-40, "ar380_vad"),
    ],
)
def test_independent_validation_of_last_vad_before_scoring(monkeypatch, bad, reason):
    data = _data()
    data[3][-1][-1] = bad
    monkeypatch.setattr(
        wire.rivals, "assess", lambda *_: pytest.fail("before validation")
    )
    with pytest.raises(Invalid, match=f"^{reason}$"):
        wire.build(*data)


@pytest.mark.parametrize(
    "bad", ["shape", "dtype", "writable", "short", "nan", "positive", "negative"]
)
def test_independent_validation_of_the_fourth_channel_before_scoring(monkeypatch, bad):
    slot, mixes, hits, vads = _data()
    x = mixes[-1].copy()
    if bad == "shape":
        x = x.reshape(-1, F)
    elif bad == "dtype":
        x = x.astype(">f4")
    elif bad == "short":
        x = x[:-1]
    elif bad != "writable":
        x[-1] = dict(nan=np.nan, positive=1.01, negative=-1.01)[bad]
    x.flags.writeable = bad == "writable"
    mixes[-1] = x
    monkeypatch.setattr(
        wire.rivals, "assess", lambda *_: pytest.fail("before validation")
    )
    reason = "length" if bad == "short" else "pcm"
    with pytest.raises(Invalid, match=f"^ar228_{reason}$"):
        wire.build(slot, mixes, hits, vads)


@pytest.mark.parametrize(
    "patch", [dict(one=1), dict(eligible=False), dict(short=True), dict(extra=False)]
)
def test_never_pack_an_inconsistent_expectation(monkeypatch, patch):
    data = _data()
    vote = wire.rivals.assess(*data) | patch
    monkeypatch.setattr(wire.rivals, "assess", lambda *_: vote)
    with pytest.raises(Invalid, match="^ar380_assessment$"):
        wire.build(*data)
