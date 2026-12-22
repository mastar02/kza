"""AG353. Cross the actual AG350 render, JSONL validation and receipt boundaries."""

from copy import deepcopy
import json
import struct

import pytest

from experiment import Invalid
import gain_capture as capture
from hybrid_run import encode, sha
from test_dual_phase_events import idle, publish
from test_gain_events import FIRST, LAST, _rms, _stream
from test_gain_frames import N, _frame


def test_multiframe_gain_and_silence_at_the_six_frame_boundary():
    small = _frame(1, -1, 3, -3)
    half = _frame(2, -2, 4, -4)  # 3/2, ties to even
    four = _frame(4, -4, 12, -12)

    def sequence(first, peak, age6, age7, after_silence):
        return first + peak + _frame() * 5 + age6 + age7 + _frame() * 7 + after_silence

    raw = sequence(small, _frame(-16384), small, small, small)
    # Only global can know the second frame's peak at the first frame.
    stats = dict(
        samples=17 * N,
        frames=17,
        boosted_frames=17,
        changed_frames=5,
        changed_samples=17,
        saturated_before=0,
        saturated_after=0,
        rails_before=0,
        rails_after=0,
        peak_before=16384,
        peak_after=24576,
    )
    for profile, outside in (("global", half), ("local", four)):
        expected = sequence(outside, _frame(-24576), half, outside, outside)
        assert capture._transform(raw, "native", profile) == (expected, stats)

    # Unity gain through age six. Seven trailing zero frames count as
    # boosted despite changing no samples, and both existing rails survive.
    rails = _frame(-32768, 32767)
    raw = sequence(small, rails, small, small, small)
    assert capture._transform(raw, "native", "local") == (
        sequence(four, rails, small, four, four),
        dict(
            stats,
            boosted_frames=10,
            changed_frames=3,
            changed_samples=12,
            saturated_before=2,
            saturated_after=2,
            rails_before=2,
            rails_after=2,
            peak_before=32768,
            peak_after=32768,
        ),
    )


@pytest.fixture
def acquisition(monkeypatch):
    # Shift one sign reversal per frame so Rust's first PCM match is
    # unambiguous while RMS is exact before and after the gain.
    def wave(peak):
        pair = struct.pack("<hh", peak, -peak)
        flipped = struct.pack("<hh", -peak, peak)
        return b"".join(pair * i + flipped * (N // 2 - i) for i in range(112))

    waves = {FIRST: wave(16384), LAST: wave(27000)}
    cases = {k: dict(id=k, split="tune", samples=len(v) // 2) for k, v in waves.items()}
    monkeypatch.setattr(capture, "_pcm", lambda _, case: waves[case["id"]])
    step = ("reverse", "native", "global")
    rendered = capture._render(None, cases, step)
    rows, signals, pcm = rendered
    events = [idle(c) for c in rows.values()]
    assert [e["id"] for e in events] == [LAST, FIRST]
    for kind, first, last, tick in [(5, 3, 46, 27), (1, 55, 105, 70)]:
        clip = publish(events[-1], kind, first=first, last=last, tick=tick)
        clip["rms"] = _rms(pcm[FIRST], clip, 0)
        assert clip["rms"] == 0.75 and _rms(waves[FIRST], clip, 0) == 0.5
    assert signals[LAST]["boosted_frames"] == 0
    return (cases, {}, step, rendered), events


@pytest.mark.parametrize(
    "fault",
    [
        "missing_secondary_time",
        "missing_primary_time",
        "idle_object",
        "clip_list",
        "trace_object",
        "tick_object",
        "cut_null",
        "negative_start",
        "empty_range",
        "past_wave",
        "max_without_tick",
        "primary_time",
        "pre_gain_rms",
    ],
)
def test_no_stable_hash_before_entire_jsonl_passes(acquisition, monkeypatch, fault):
    args, events = acquisition
    capture._audit(*args, _stream(events))
    event = events[-1]
    secondary, primary = event["clips"]
    if fault == "missing_secondary_time":
        del secondary["shadow_ms"]
    elif fault == "missing_primary_time":
        del primary["shadow_ms"]
    elif fault == "idle_object":
        events[0]["clips"] = {}
    elif fault == "clip_list":
        event["clips"][-1] = list(primary)
    elif fault == "trace_object":
        event["trace"] = dict(enumerate(event["trace"]))
    elif fault == "tick_object":
        event["trace"][-1] = {"0": 0.0, "1": 0.0, "2": 1.0}
    elif fault == "cut_null":
        primary["leading_speech_cut"] = None
    elif fault == "negative_start":
        secondary["start"] = -N
    elif fault == "empty_range":
        primary["end"] = primary["start"]
    elif fault == "past_wave":
        primary["end"] = (event["frames"] + 1) * N
    elif fault == "max_without_tick":
        event["max_wake_ms"] = 2.0
    elif fault == "primary_time":
        primary["shadow_ms"] = 1
    elif fault == "pre_gain_rms":
        primary["rms"] = 0.5

    monkeypatch.setattr(
        capture.gain_events, "stable", lambda _: pytest.fail("premature stable")
    )
    with pytest.raises(Invalid, match="^ag350_events$") as err:
        capture._audit(*args, _stream(events))
    assert err.value.__cause__ is err.value.__context__ is None


@pytest.mark.parametrize(
    "change", ["tick", "maximum", "verifier", "score", "cut", "tail"]
)
def test_receipt_distinguishes_clock_drift_from_content(acquisition, change):
    args, original = acquisition
    events = deepcopy(original)
    event = events[-1]
    if change == "tick":
        event["trace"][1] = [0.0, 0.0, 0.5]
    elif change == "maximum":
        event["trace"][1] = [0.0, 0.0, 2.0]
        event["max_wake_ms"] = 2.0
    elif change == "verifier":
        event["clips"][0]["shadow_ms"] += 1
    elif change == "score":
        event["trace"][1] = [0.125, 0.0, 1.0]
    elif change == "cut":
        event["clips"][1]["leading_speech_cut"] = True
    elif change == "tail":
        event["clips"][0]["command_tail"] = "continued"

    def audit(records):
        raw = _stream(records)
        receipt, table = capture._audit(*args, raw)
        meta = json.loads(receipt)
        assert list(table) == [FIRST, LAST]
        assert [row["event"] for row in reversed(table.values())] == records
        assert meta["events"] == sha(raw)
        assert meta["signals"] == sha(
            encode({k: v["signal"] for k, v in table.items()})
        )
        assert meta["stable"] == sha(encode({k: v["stable"] for k, v in table.items()}))
        return meta, table

    before, a = audit(original)
    after, b = audit(events)
    assert before.pop("events") != after.pop("events")
    timers_only = change in ("tick", "maximum", "verifier")
    assert (before.pop("stable") == after.pop("stable")) is timers_only
    assert before == after and a[LAST] == b[LAST]
    assert (a[FIRST]["stable"] == b[FIRST]["stable"]) is timers_only
