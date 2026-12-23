"""HX860. Invented GP789 controls and native-format pulse captures."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
from name_cover import BANK_MIN
import rebind_reads as binder
from temporal_endpoint_events import read
import test_bridge_proof as fixture
import test_guard_takeover as gp

F = 1280
KEY = "tune-0-002-0"


def _pack(*rows):
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def _run(s, reverse=False):
    seq = list(s.events.values())
    raw = _pack(*(seq[::-1] if reverse else seq))
    return read(raw, s.cases, s.base, s.pulses, s.count, reverse)


def _series(count=0, tick=39, frames=144):
    cases = {gp.ID: gp._case()}
    arm = {0: "normal", 3: "strict", 9: "cooldown"}[count]
    base = gp._version(cases, added=True)[arm]
    case = cases[KEY] = gp._case(KEY) | dict(samples=frames * F, sha256="e" * 64)
    base[KEY] = fixture.capture(case, "current") | dict(
        frames=frames,
        trace=[[0.15, 0.25, 1.5] for _ in range(frames)],
        peak=0.15,
        secondary=0.25,
        max_wake_ms=1.5,
    )
    events = deepcopy(base)
    events[KEY].update(
        detected=1, selected=1, clips=[fixture.clip() | dict(start=20 * F, end=62 * F)]
    )
    return SimpleNamespace(
        cases=cases,
        base=base,
        pulses={gp.ID: None, KEY: tick},
        events=events,
        count=count,
    )


def _hit(s, at, lane, value):
    for rows in (s.events, s.base):
        e = rows[KEY]
        e["trace"][at][lane] = value
        e[("peak", "secondary")[lane]] = value


@pytest.mark.parametrize("count", [0, 3, 9])
@pytest.mark.parametrize("reverse", [False, True])
def test_replay_returns_manifest_order_and_preserves_the_extra(count, reverse):
    s = _series(count)
    if s.events[gp.ID]["clips"]:
        s.events[gp.ID]["clips"][0]["shadow_ms"] += 1
    before = deepcopy(s)
    got = _run(s, reverse)
    assert list(got) == list(s.cases)
    assert got == s.events and s == before
    assert got[KEY]["clips"][0]["score"] == binder.PROBE_MIN
    assert got[KEY]["trace"] == s.base[KEY]["trace"]


@pytest.mark.parametrize("tick", [35, 42])
@pytest.mark.parametrize("post", [13, 62])
def test_inclusive_wait_endpoint_and_tail_boundaries(tick, post):
    # 20 preceding frames outside the clip + 24 retained + the trigger = 45.
    end = 45 + post
    s = _series(tick=tick, frames=end + 24)
    s.events[KEY]["clips"][0]["end"] = end * F
    assert _run(s)[KEY] == s.events[KEY]


@pytest.mark.parametrize(
    "tick,change",
    [
        (34, {}),
        (43, {}),
        (19, dict(start=0)),
        (39, dict(end=57 * F)),
        (39, dict(end=108 * F)),
        (39, dict(end=62 * F + 640)),
        (39, dict(end=121 * F)),
        (39, dict(solo=False)),
        (39, dict(leading_speech_cut=True)),
        (39, dict(command_tail="continued")),
        (39, dict(command_tail="unknown")),
        (39, dict(score=0.90)),
        (39, dict(kind=1, shadow="")),
    ],
)
def test_unsupported_auxiliary_delivery_is_not_evidence(tick, change):
    s = _series(tick=tick)
    s.events[KEY]["clips"][0].update(change)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("lane,score", [(0, binder.THRESHOLD), (1, BANK_MIN)])
def test_competitor_before_during_or_at_last_tail_tick_preempts_even_in_cooldown(
    lane, score
):
    for at in (0, 38, 44, 61, 85):
        s = _series(9)
        _hit(s, at, lane, score)
        with pytest.raises(Invalid, match="^hx860_unanchored$"):
            _run(s)
    s = _series(9)
    _hit(s, 86, lane, score)
    assert _run(s)[KEY] == s.events[KEY]


def test_same_kind_and_score_can_be_real_bank_or_extra_with_a_later_competitor():
    s = _series()
    _hit(s, 100, 1, binder.PROBE_MIN)
    ordinary = fixture.clip() | dict(start=81 * F, end=126 * F, command_tail="unknown")
    s.base[KEY].update(detected=1, selected=1, clips=[ordinary])
    s.events[KEY]["clips"].append(ordinary)
    s.events[KEY].update(detected=2, selected=2)
    got = _run(s)
    assert got[KEY]["clips"] == s.events[KEY]["clips"]
    # A later equal bank score cannot legitimize an earlier, mistimed pulse.
    s.pulses[KEY] = 34
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_one_pulse_cannot_explain_two_publications():
    s = _series()
    e = s.events[KEY]
    e.update(detected=2, selected=2)
    e["clips"].append(deepcopy(e["clips"][0]))
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_pulse_can_be_invisible_or_a_selected_drop_but_not_before_enough_frames():
    s = _series(frames=79)
    s.events[KEY] = deepcopy(s.base[KEY])
    assert not _run(s)[KEY]["clips"]
    s.events[KEY].update(detected=1, selected=1, dropped=1)
    assert _run(s)[KEY]["dropped"] == 1
    s.pulses[KEY] = 40
    with pytest.raises(Invalid, match="^hx860_counts$"):
        _run(s)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("shadow", "changed"),
        ("start", 8 * F),
        ("command_tail", "unknown"),
        ("leading_speech_cut", True),
        ("rms", 0.125),
    ],
)
def test_no_pulse_rejects_clip_drift_except_verifier_time(field, bad):
    s = _series(3)
    s.events[gp.ID]["clips"][0][field] = bad
    with pytest.raises(Invalid, match="^hx860_control$"):
        _run(s)


def test_no_pulse_rejects_silent_counter_drift_and_lost_tick():
    s = _series(3)
    s.events[gp.ID]["guard"] = 0
    with pytest.raises(Invalid, match="^hx860_control$"):
        _run(s)
    s = _series()
    s.pulses[KEY] = None
    with pytest.raises(Invalid, match="^hx860_control$"):
        _run(s)


@pytest.mark.parametrize(
    "patch",
    [
        dict(guard=1),
        dict(selected=2, detected=2),
        dict(dropped=1),
        dict(detected=2, no_speech=1),
        dict(detected=2, incomplete=1),
        dict(clips=[], selected=0),
        dict(detected=0),
        dict(detected=True),
    ],
)
def test_impossible_dispositions(patch):
    s = _series()
    s.events[KEY].update(patch)
    with pytest.raises(Invalid, match="^(hx860_counts|bad_capture)$"):
        _run(s)


@pytest.mark.parametrize("old,new", [(0, 3), (3, 9)])
def test_pressure_mode_substitution_rejected_even_with_pulse(old, new):
    s = _series(old)
    s.pulses[gp.ID] = 39
    s.count = new
    with pytest.raises(Invalid, match="^hx860_clip$"):
        _run(s)


@pytest.mark.parametrize("column", [0, 1, 2])
def test_all_three_trace_columns_remain_exact_even_when_maxima_do_not_change(column):
    s = _series()
    s.events[KEY]["trace"][12][column] = 0.0
    with pytest.raises(Invalid, match="^hx860_trace$"):
        _run(s)


@pytest.mark.parametrize(
    "patch",
    [
        dict(start=20 * F + 1),
        dict(end=62 * F - 1),
        dict(kind=True),
        dict(solo=1),
        dict(shadow_ms=True),
        dict(shadow_ms=2**32),
        dict(shadow="   "),
        dict(rms=float("nan")),
        dict(extra=1),
        dict(score=float("inf")),
    ],
)
def test_malformed_clips(patch):
    s = _series()
    s.events[KEY]["clips"][0].update(patch)
    with pytest.raises(Invalid, match="^(bad_clip|hx860_clip)$"):
        _run(s)


@pytest.mark.parametrize("tick", [0, 145, False, 39.0])
def test_effective_ticks_are_in_bounds_or_none(tick):
    s = _series(tick=tick)
    with pytest.raises(Invalid, match="^hx860_tick$"):
        _run(s)


def test_strict_arguments_direct_inventory_and_untrusted_json():
    s = _series()
    a, b = s.events.values()
    body = _pack(a, b)
    for raw in (
        _pack(b, a),
        _pack(a, a),
        _pack(a),
        body + b"\n",
        body[:-1],
        body.replace(b"\n", b"\r\n"),
        _pack(a, None),
        _pack(a, b | dict(frames=True)),
        _pack(a, b | dict(sha256=a["sha256"])),
        _pack(a, b | dict(clips=[None])),
        _pack(a, b | dict(trace=[])),
        _pack(a, b | dict(peak=0.25)),
        _pack(a, b | dict(threshold=0.4)),
        _pack(a, b | dict(pulse=39)),
        body.replace(b'"solo":', b'"solo": false, "solo":'),
        body.replace(b"tune", b"\xff"),
    ):
        with pytest.raises(Invalid):
            read(raw, s.cases, s.base, s.pulses, 0, False)
    for pulses, base, count, reverse in (
        ({KEY: 39}, s.base, 0, False),
        (dict(reversed(s.pulses.items())), s.base, 0, False),
        (s.pulses, dict(reversed(s.base.items())), 0, False),
        (s.pulses, s.base, False, False),
        (s.pulses, s.base, 1, False),
        (s.pulses, s.base, 0, 0),
    ):
        with pytest.raises(Invalid, match="^hx860_inventory$"):
            read(body, s.cases, base, pulses, count, reverse)


@pytest.mark.parametrize("old,new,value", [(3, 0, 0.42), (9, 3, 0.7)])
def test_block_from_stricter_mode_needs_enough_rejections(old, new, value):
    s = _series(old)
    _hit(s, 32, 0, gp.f32(value))
    s.events[KEY] = deepcopy(s.base[KEY])
    for rows in (s.base, s.events):
        rows[KEY]["guard"] = 1
    assert _run(s)[KEY]["guard"] == 1
    s.count = new
    # A stricter arm cannot supply the selected arm's counters.
    for mapping in (s.events, s.cases, s.base, s.pulses):
        mapping.pop(gp.ID)
    with pytest.raises(Invalid, match="^hx860_counts$"):
        _run(s)


def test_an_unpaired_surrogate_is_not_a_native_utf8_witness():
    s = _series()
    s.events[KEY]["clips"][0]["shadow"] = "\udc00"
    with pytest.raises(Invalid, match="^hx860_input$"):
        _run(s)


def test_silent_baseline_and_pulsed_ordinary_loss_are_both_observable():
    s = _series(3)
    s.events[KEY] = deepcopy(s.base[KEY])
    s.pulses[KEY] = None
    assert _run(s) == s.base
    # A bank reservation can lose its delivery. Keep it in the evidence
    # for the scoring veto rather than silently restoring the control.
    s.events[gp.ID].update(clips=[], dropped=1)
    with pytest.raises(Invalid, match="^hx860_control$"):
        _run(s)
    s.pulses[gp.ID] = 39
    assert _run(s)[gp.ID] == s.events[gp.ID]


def test_first_possible_trigger_and_last_possible_tail_before_a_drop():
    s = _series(tick=16, frames=63)
    s.events[KEY]["clips"][0].update(start=F, end=39 * F)
    assert _run(s)[KEY] == s.events[KEY]
    s.events[KEY].update(clips=[], dropped=1)
    assert _run(s)[KEY]["selected"] == 1
    s.pulses[KEY] = 15
    with pytest.raises(Invalid, match="^hx860_counts$"):
        _run(s)


def test_observed_rejections_can_tighten_normal_within_an_unpaced_wave():
    s = _series()
    e = deepcopy(s.base[KEY])
    for at in [8, 48, 88]:
        e["trace"][at][0] = 0.6
    e["trace"][130][0] = gp.f32(0.42)
    e.update(peak=0.6, detected=3, no_speech=3, guard=1)
    s.events[KEY] = e
    s.base[KEY] = deepcopy(e)
    assert _run(s)[KEY]["guard"] == 1
