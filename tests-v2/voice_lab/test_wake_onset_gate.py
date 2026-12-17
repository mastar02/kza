"""WE3. Synthetic integer frame powers, no models, files or clocks."""

from dataclasses import replace
import hashlib
import json
from math import sqrt
import struct

import pytest

from experiment import Invalid
import rearm_proof_inputs as inp
from wake_onset_gate import describe


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def below(x):
    return struct.unpack("<f", struct.pack("<I", bits(x) - 1))[0]


def tick(amplitude=32, vad=0.01, bank=0.0, primary=0.1, *, energy=None):
    # A constant S16 frame, or a specified sum of squared S16 units.
    power = amplitude**2 * 1280 if energy is None else energy
    return inp.Tick(
        f32(primary), f32(bank), 1.0, f32(vad), f32(sqrt(power / 1280) / 32768), power
    )


def event(ticks):
    return dict(
        id="blind-40-000-0",
        sha256="a" * 64,
        frames=len(ticks),
        trace=[[t.primary, t.bank, 1.0] for t in ticks],
        threshold=f32(0.4),
        clips=[],
        peak=max(t.primary for t in ticks),
        secondary=max(t.bank for t in ticks),
        max_wake_ms=1.0,
        detected=0,
        selected=0,
        dropped=0,
        guard=0,
        no_speech=0,
        incomplete=0,
    )


def one(ticks):
    (only,) = describe(ticks, event(ticks))["candidates"]
    return only


def test_cache_roundtrip_loses_a_clean_onset_during_the_wait_only():
    # Before 30 the first four frames are quiet and the last voice is exactly
    # five frames old. Before 33 the leading quiet has shrunk to one frame.
    ticks = [tick()] * 34
    ticks[10:26] = [tick(800, 0.35)] * 16
    ticks[30] = tick(bank=0.55)
    e = event(ticks)
    raw, decoded, pins, scores = bytearray(), bytearray(), [], []
    for i, t in enumerate(ticks):
        magnitude = 800 if 10 <= i < 26 else 32
        raw.extend(struct.pack("<h", magnitude) * 1280)
        pcm = struct.pack("<f", magnitude / 32768) * 1280
        decoded.extend(pcm)
        pins.append(hashlib.sha256(pcm).hexdigest())
        scores.append(
            dict(
                primary=bits(t.primary),
                bank=bits(t.bank),
                probe=bits(1.0),
                vad=bits(t.vad),
                native_wake_ms=bits(1.0),
            )
        )
    record = dict(
        signal=dict(
            id=e["id"],
            wav=e["sha256"],
            frames=pins,
            pcm=hashlib.sha256(decoded).hexdigest(),
        ),
        scores=scores,
    )
    restored, _ = inp.signal(record, e, bytes(raw))
    assert restored == ticks
    report = describe(restored, e)
    encoded = json.dumps(report, allow_nan=False)
    assert e["id"] not in encoded and e["sha256"] not in encoded
    assert report["bank_crossings"] == [30]
    (c,) = report["candidates"]
    assert (c["cross"], c["due"], c["fire"]) == (30, 33, 33)
    a, b = c["at_cross"], c["at_fire"]
    assert (a["start"], a["first_voiced"], a["age"], a["strong_run"]) == (6, 10, 5, 16)
    assert a["ok"] and a["reject"] == []
    assert (b["start"], b["age"], b["voiced"]) == (9, 8, 16)
    assert not b["ok"] and c["status"] == "onset_rejected"
    assert c["lost"] == b["reject"] == ["short_lead", "loud_head", "no_recent_vad"]
    assert c["recovered"] == []


def test_pending_scores_include_fire_without_restarting_and_eof_cannot_fire():
    ticks = [tick()] * 37
    ticks[23] = tick(250, 0.35, 0.6)  # Today's VAD cannot start its own wait.
    ticks[24] = tick(bank=0.66)
    ticks[25] = tick(bank=0.7)
    ticks[27:34] = [tick(250, 0.35)] * 7
    ticks[34] = tick(bank=0.81)
    ticks[35] = tick(bank=0.66)
    ticks[36] = tick(bank=0.88)
    r = describe(ticks, event(ticks))
    assert r["bank_crossings"] == [23, 24, 25, 34, 35, 36]
    a, b, c = r["candidates"]
    assert a["status"] == "no_prior_vad"
    assert a["due"] is a["fire"] is a["at_cross"]["age"] is None
    assert a["at_cross"]["reject"] == [
        "short_history",
        "no_prior_vad",
        "no_recent_vad",
        "sparse_vad",
        "no_strong_pair",
    ]
    assert (b["cross"], b["fire"], b["score"], b["peak_frame"]) == (
        24,
        34,
        f32(0.81),
        34,
    )
    assert b["cross_score"] == f32(0.66)
    assert b["at_cross"]["age"] == b["at_fire"]["age"] == 1
    assert b["recovered"] == ["sparse_vad", "no_strong_pair"]
    assert b["status"] == "acoustic_pass" and b["at_fire"]["ok"]
    assert (c["cross"], c["due"], c["peak_frame"]) == (35, 41, 36)
    assert c["status"] == "unfinished"
    for x in a, c:
        assert x["at_fire"] is x["fire"] is x["lost"] is x["recovered"] is None


def test_delay_saturates_at_both_ends_and_uses_first_retained_voice():
    for elapsed, delay in enumerate([10] * 8 + [9, 8, 7, 6, 5, 4] + [3] * 10, start=1):
        ticks = [tick()] * 41
        ticks[30 - elapsed] = tick(250, 0.35)
        ticks[29] = tick(250, 0.9)
        ticks[30] = tick(bank=0.6)
        ticks[31] = tick(bank=0.6)
        c = one(ticks)
        assert (c["due"], c["fire"], c["peak_frame"]) == (30 + delay, 30 + delay, 30)
        prefix = ticks[: 30 + delay]
        d = one(prefix)
        assert d["at_cross"] == c["at_cross"]
        assert d["fire"] is None and d["due"] == c["due"]


def test_expired_vad_cannot_arm_a_later_high_even_with_probe_one():
    ticks = [tick(310, 0.35)] + [tick()] * 24 + [tick(bank=0.9)]
    c = one(ticks)
    assert c["status"] == "no_prior_vad"
    assert c["at_cross"]["age"] == 25
    assert c["at_cross"]["voiced"] == 0
    assert "short_history" not in c["at_cross"]["reject"]


def test_four_voiced_two_consecutive_strong_and_quiet_head_strict_boundaries():
    ticks = [tick(0)] * 25
    for i in (4, 11, 12, 19):
        ticks[i] = tick(40, 0.35)
    ticks[11:13] = [tick(vad=0.35, energy=49_478_024)] * 2  # .006_f32
    ticks[24] = tick(bank=0.55)
    w = one(ticks)["at_cross"]
    assert w["ok"] and w["strong_run"] == 2
    assert w["strong_min"] == ticks[11].rms == f32(0.006)
    for i in (0, 1, 2):
        noisy = ticks.copy()
        noisy[i] = tick(energy=5_497_559)
        assert noisy[i].rms == w["quiet_limit"] == f32(0.002)
        assert one(noisy)["at_cross"]["reject"] == (["loud_head"] if i < 2 else [])
    ticks[12] = tick(196, 0.35)
    ticks[19] = tick(250, 0.35)
    assert one(ticks)["at_cross"]["reject"] == ["no_strong_pair"]
    ticks[19] = tick(250, below(0.35))
    assert one(ticks)["at_cross"]["reject"] == [
        "no_recent_vad",
        "sparse_vad",
        "no_strong_pair",
    ]


def test_noise_before_fire_includes_cross_if_strictly_below_point_two():
    ticks = [tick(128)] * 10 + [tick(383, 0.5)] * 18 + [tick(128)] * 2
    ticks += [tick(128, 0.20, 0.8)] + [tick(128, 0.2)] * 2 + [tick(128)]
    before = one(ticks)
    # 12 ambient observations before the fire. The 13th is the fire itself.
    assert before["at_cross"]["floor"] == before["at_fire"]["floor"] == f32(0.002)
    ticks[30] = tick(128, below(0.2), 0.8)
    c = one(ticks)
    assert c["at_cross"] == before["at_cross"]
    assert c["at_fire"]["floor"] == 128 / 32768
    assert c["at_fire"]["strong_min"] == 384 / 32768
    assert c["at_fire"]["quiet_limit"] == f32(1.8) / 256
    assert "no_strong_pair" in c["lost"]
    ticks[10:12] = [tick(384, 0.5)] * 2
    assert one(ticks)["at_fire"]["strong_run"] == 2


@pytest.mark.parametrize(
    "ambient,expected",
    [
        ([0] * 13, f32(0.0006)),
        ([32768] * 13, f32(0.05)),
        ([32] * 3 + [224] * 10, 0.0033203130587935448),  # rank 2.4000000953674316
        (
            [32] * 26 + [224] * 100,
            0.005664058029651642,
        ),  # last 125, rank 24.799999237060547
    ],
)
def test_interpolated_floor_clips_and_removes_oldest_ambient_only(ambient, expected):
    ticks = [t for x in ambient for t in (tick(x), tick(0, 0.2))]
    ticks.append(tick(bank=0.6))
    assert one(ticks)["at_cross"]["floor"] == expected


@pytest.mark.parametrize(
    "key", ["detected", "selected", "guard", "no_speech", "incomplete", "dropped"]
)
def test_no_native_activity_or_prior_veto_allowed(key):
    ticks = [tick(bank=0.75)]
    with pytest.raises(Invalid, match="^we3_idle$"):
        describe(ticks, event(ticks) | {key: 1})


def test_reject_unbound_inputs_and_out_of_scope_even_after_expected_fire():
    ticks = [tick(400, 0.4)] * 24 + [tick(bank=0.55)] + [tick()] * 4
    with pytest.raises(Invalid, match="^we3_primary$"):
        one(ticks + [tick(primary=0.4)])
    with pytest.raises(Invalid, match="^we3_no_bank$"):
        one([tick(bank=below(0.55))])
    with pytest.raises(Invalid, match="^we3_trace$"):
        describe(ticks, event(list(reversed(ticks))))
    with pytest.raises(Invalid, match="^we3_idle$"):
        describe(ticks[:-1], event(ticks))
    for field, value in [("rms", 0.0), ("vad", float("nan")), ("energy", -1)]:
        with pytest.raises(Invalid, match="^we3_signal$"):
            describe([replace(ticks[0], **{field: value}), *ticks[1:]], event(ticks))
    with pytest.raises(Invalid):
        describe(ticks, event(ticks) | {"clips": [{}]})


def test_old_voice_arms_but_can_expire_before_fire_and_current_voice_is_excluded():
    ticks = [tick(512, 0.9)] + [tick()] * 23
    ticks += [tick(bank=0.7), tick(), tick(), tick(700, 0.8, 0.66)]
    c = one(ticks)
    assert (c["cross"], c["fire"], c["status"]) == (24, 27, "onset_rejected")
    assert c["at_cross"]["age"] == 24
    assert c["at_fire"]["age"] == 27 and c["at_fire"]["first_voiced"] is None
    assert c["lost"] == ["no_prior_vad"]
    assert c == one([replace(t, probe=0.0) for t in ticks])
