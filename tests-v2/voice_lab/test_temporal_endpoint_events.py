"""HX860. Invented GP789 controls and native-format pulse captures."""

from copy import deepcopy
import json
import math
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
    # Keep the primary at its 15-frame lead, or after the bank clip in
    # Strict. A rejected raw primary still preempts an open bank clip.
    base = gp._version(cases, added=True, at=32 if not count else 52)[arm]
    if not count:
        base[gp.ID]["clips"][0]["start"] = 17 * F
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
        e[("peak", "secondary")[lane]] = max(t[lane] for t in e["trace"])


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


def test_late_bank_peak_inside_the_clip_cannot_rescue_a_mistimed_pulse():
    s = _series(tick=34)
    _hit(s, 100, 1, binder.PROBE_MIN)
    s.events[KEY]["clips"][0].update(
        end=101 * F, solo=False, leading_speech_cut=True, command_tail="continued"
    )
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def _ordinary(lane, *, count=0):
    s = _series(tick=34, count=count)
    c = s.events[KEY]["clips"][0]
    if lane == 0:
        c.update(kind=1, shadow="")
    return s


@pytest.mark.parametrize("lane", [0, 1])
def test_one_crossing_cannot_cover_two_publications_despite_an_unrelated_hit(lane):
    s = _ordinary(lane)
    _hit(s, 39, lane, binder.PROBE_MIN)
    _hit(s, 118, lane, gp.f32(0.65))
    e = s.events[KEY]
    e.update(detected=2, selected=2)
    e["clips"].append(deepcopy(e["clips"][0]))
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    # A second independent crossing with identical score is valid.
    _hit(s, 99, lane, binder.PROBE_MIN)
    e["clips"][1].update(start=80 * F, end=122 * F, command_tail="unknown")
    assert _run(s)[KEY] == e
    e["clips"].reverse()
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("lane", [0, 1])
@pytest.mark.parametrize("post", [13 * F, 62 * F + F // 2])
def test_ordinary_post_trigger_minimum_and_partial_cap(lane, post):
    # W=44 zero-based. The bank starts its wait at W-5.
    s = _ordinary(lane)
    _hit(s, 44 - 5 * lane, lane, binder.PROBE_MIN)
    c = s.events[KEY]["clips"][0]
    c.update(end=45 * F + post)
    assert _run(s)[KEY] == s.events[KEY]
    c["end"] += -F if post == 13 * F else F // 2
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    # No partial frame before the five-second cap.
    c.update(end=58 * F + F // 2)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_primary_score_is_fixed_at_open_and_never_promoted_from_later_frames():
    s = _ordinary(0)
    _hit(s, 44, 0, binder.THRESHOLD)
    _hit(s, 45, 0, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    s.events[KEY]["clips"][0].update(score=binder.THRESHOLD)
    assert _run(s)[KEY] == s.events[KEY]


@pytest.mark.parametrize("wait", [3, 10])
def test_bank_uses_the_entire_wait_including_its_last_tick(wait):
    s = _ordinary(1)
    _hit(s, 44 - wait, 1, BANK_MIN)
    _hit(s, 44, 1, binder.PROBE_MIN)
    assert _run(s)[KEY] == s.events[KEY]
    s.events[KEY]["clips"][0]["score"] = BANK_MIN
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("wait", [2, 11])
def test_lone_bank_crossing_cannot_be_too_early_or_late(wait):
    s = _ordinary(1)
    _hit(s, 44 - wait, 1, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("at", [39, 44, 61])
def test_raw_primary_preempts_bank_despite_strict_guard(at):
    s = _ordinary(1, count=3)
    _hit(s, 39, 1, binder.PROBE_MIN)
    _hit(s, at, 0, binder.THRESHOLD)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    _hit(s, at, 0, gp.f32(binder.THRESHOLD - 2**-25))
    assert _run(s)[KEY] == s.events[KEY]


def test_published_cannot_exceed_selected_even_with_a_pulse():
    s = _series()
    s.events[KEY]["selected"] = 0
    with pytest.raises(Invalid, match="^bad_capture$"):
        _run(s)


@pytest.mark.parametrize("previous", ["published", "dropped", "not_selected", "absent"])
def test_only_a_previous_submission_can_retire_a_bank_prefix(previous):
    s = _ordinary(1)
    e = s.events[KEY]
    if previous != "absent":
        _hit(s, 39, 1, binder.PROBE_MIN)
        e.update(detected=2, selected=2)
    first = e["clips"].pop()
    if previous == "published":
        e["clips"].append(first | dict(command_tail="continued"))
    elif previous in ("dropped", "not_selected"):
        e["dropped"] = 1
        if previous == "not_selected":
            e["selected"] = 1
    # Closed through frame 61. A fresh vote at 62 allows a five-frame
    # wait at 75, opening at 80 with only 18 unspent frames of history.
    _hit(s, 75, 1, BANK_MIN)
    e["clips"].append(first | dict(start=62 * F, end=94 * F, score=BANK_MIN))
    if previous in ("absent", "not_selected"):
        with pytest.raises(Invalid, match="^hx860_unanchored$"):
            _run(s)
    else:
        assert _run(s)[KEY] == e


def test_cooldown_uses_bank_peak_at_expiry_without_rounding_a_changed_score():
    s = _ordinary(1, count=9)
    _hit(s, 34, 1, BANK_MIN)
    _hit(s, 44, 1, binder.PROBE_MIN)
    _hit(s, 45, 1, 1.0)
    assert _run(s)[KEY] == s.events[KEY]
    c = s.events[KEY]["clips"][0]
    for value in [binder.PROBE_MIN + 2**-53, 1.0]:
        c["score"] = value
        with pytest.raises(Invalid, match="^hx860_unanchored$"):
            _run(s)


def test_a_short_bank_prefix_still_needs_a_prior_vote_and_its_own_wait():
    s = _ordinary(1)
    _hit(s, 39, 1, binder.PROBE_MIN)
    _hit(s, 63, 1, BANK_MIN)
    e = s.events[KEY]
    e.update(detected=2, selected=2)
    # First unspent vote at 62, only one frame before the new crossing.
    # A full ten-frame wait makes 73 the earliest possible trigger.
    second = fixture.clip() | dict(start=62 * F, end=87 * F, score=BANK_MIN)
    e["clips"].append(second)
    assert _run(s)[KEY] == e
    second["end"] = 86 * F
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("later", [36, 40, 44])
def test_primary_with_15_frame_lead_cannot_borrow_a_later_peak(later):
    s = _ordinary(0)
    _hit(s, 35, 0, binder.THRESHOLD)
    _hit(s, later, 0, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    s.events[KEY]["clips"][0]["score"] = binder.THRESHOLD
    assert _run(s)[KEY] == s.events[KEY]


def test_strict_can_block_a_primary_in_an_extended_prefix():
    s = _ordinary(0, count=3)
    _hit(s, 35, 0, binder.THRESHOLD)
    _hit(s, 40, 0, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(guard=1)
    assert _run(s)[KEY] == e
    # A guard frame elsewhere cannot explain an earlier strict crossing.
    _hit(s, 8, 0, binder.THRESHOLD)
    _hit(s, 35, 0, gp.f32(0.6))
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("lead", [16, 17, 18])
def test_primary_extension_needs_two_voiced_and_two_quiet_frames(lead):
    s = _ordinary(0)
    _hit(s, 20 + lead, 0, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("second", [0, 1])
def test_only_a_primary_can_retain_a_pending_banks_pcm(first, second):
    s = _ordinary(first)
    _hit(s, 39 if first else 35, first, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(selected=2, detected=2)
    if second:
        # The next possible full bank prefix would start at 41, before
        # the earlier endpoint at 62. A bank never receives that PCM.
        _hit(s, 62, 1, BANK_MIN)
        clip = fixture.clip() | dict(start=41 * F, end=79 * F, score=BANK_MIN)
    else:
        _hit(s, 63, 0, binder.PROBE_MIN)
        clip = fixture.clip() | dict(kind=1, shadow="", start=48 * F, end=79 * F)
    e["clips"].append(clip)
    if first and not second:
        # The verifier need not have posted its receipt at trigger 63.
        assert _run(s)[KEY] == e
    else:
        with pytest.raises(Invalid, match="^hx860_unanchored$"):
            _run(s)


def _short_after_drop(start, count=0):
    s = _ordinary(1, count=count)
    _hit(s, start + 13, 1, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(detected=2, selected=2, dropped=1)
    e["clips"][0].update(start=start * F, end=(start + 32) * F)
    return s


@pytest.mark.parametrize("at,lane", [(39, 0), (46, 1), (105, 1)])
def test_unseen_selection_requires_a_bank_wait_and_endpoint_at_the_cut(at, lane):
    s = _short_after_drop(62)
    _hit(s, at, lane, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_unseen_bank_requires_no_raw_primary_and_sufficient_peak():
    s = _short_after_drop(62, count=9)
    _hit(s, 45, 1, BANK_MIN)
    _hit(s, 125, 1, binder.PROBE_MIN)  # Enough total hits, too late for this cut.
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    # Exactly three waiting frames, then 13 post-trigger frames.
    _hit(s, 48, 1, binder.PROBE_MIN)
    assert _run(s)[KEY] == s.events[KEY]
    _hit(s, 61, 0, binder.THRESHOLD)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_unseen_bank_can_retire_its_last_half_frame_but_no_more():
    # Hit 14 + 10 ticks, trigger 24 and 62.5 frames, spent through frame 87.
    s = _short_after_drop(88)
    _hit(s, 14, 1, binder.PROBE_MIN)
    assert _run(s)[KEY] == s.events[KEY]
    s = _short_after_drop(89)
    _hit(s, 14, 1, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_unseen_bank_must_rebuild_full_history_after_a_primary():
    s = _short_after_drop(99)
    _hit(s, 35, 0, binder.PROBE_MIN)
    _hit(s, 82, 1, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(detected=3, selected=3)
    first = fixture.clip() | dict(
        kind=1, shadow="", start=20 * F, end=62 * F, leading_speech_cut=True
    )
    e["clips"].insert(0, first)
    # After 37 frames the 24-frame history + trigger + 13 cannot fit.
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    # One more frame allows a bank to open at 86 and close through 99.
    e["clips"][-1].update(start=100 * F, end=132 * F)
    assert _run(s)[KEY] == e


def test_two_unexplained_retirements_need_distinct_unpublished_selections():
    s = _short_after_drop(38)
    _hit(s, 21, 1, BANK_MIN)  # Could submit through 37.
    _hit(s, 88, 1, BANK_MIN)  # After [38,70), could submit through 104.
    _hit(s, 118, 1, BANK_MIN)
    e = s.events[KEY]
    e["clips"].append(fixture.clip() | dict(start=105 * F, end=137 * F, score=BANK_MIN))
    e.update(detected=3, selected=3, dropped=1)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    e.update(detected=4, selected=4, dropped=2)
    assert _run(s)[KEY] == e


def test_visible_bank_cap_spends_the_remaining_half_frame():
    s = _ordinary(1)
    _hit(s, 39, 1, binder.PROBE_MIN)
    _hit(s, 121, 1, BANK_MIN)
    e = s.events[KEY]
    e.update(detected=2, selected=2)
    e["clips"][0]["end"] = 107 * F + F // 2
    c = fixture.clip() | dict(start=108 * F, end=140 * F, score=BANK_MIN)
    e["clips"].append(c)
    assert _run(s)[KEY] == e
    c["start"] -= F
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_primary_inside_a_short_bank_prefix_must_have_been_guarded():
    s = _short_after_drop(62, count=3)
    _hit(s, 39, 1, binder.PROBE_MIN)
    # A primary between retirement and the next bank hit would empty
    # the very history that supplied the retained prefix.
    _hit(s, 68, 0, binder.THRESHOLD)
    e = s.events[KEY]
    e["guard"] = 1
    assert _run(s)[KEY] == e
    e["guard"] = 0
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_no_auxiliary_fallback_for_an_unsupported_short_bank_prefix():
    s = _series()
    _hit(s, 86, 1, binder.PROBE_MIN)  # First frame after the 24-frame tail.
    assert _run(s)[KEY] == s.events[KEY]
    # A vote at 31 can only support an ordinary trigger up to 41, never
    # the full prefix at 44. That same vote rules out the auxiliary lane.
    _hit(s, 31, 1, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


@pytest.mark.parametrize(
    "count,lane,floor",
    [
        (0, 0, binder.THRESHOLD),
        (0, 1, BANK_MIN),
        (3, 0, gp.f32(0.45)),
        (9, 0, gp.f32(0.85)),
        (9, 1, gp.f32(0.85)),
    ],
)
def test_clip_score_must_match_the_native_f32_floor_without_repair(count, lane, floor):
    s = _ordinary(lane, count=count)
    _hit(s, 39 if lane else 35, lane, floor)
    clip = s.events[KEY]["clips"][0]
    clip["score"] = floor
    assert _run(s)[KEY] == s.events[KEY]
    for toward, reason in [(0.0, "hx860_clip"), (1.0, "hx860_unanchored")]:
        clip["score"] = math.nextafter(floor, toward)
        assert gp.f32(clip["score"]) == floor
        with pytest.raises(Invalid, match=f"^{reason}$"):
            _run(s)


@pytest.mark.parametrize("lane", [0, 1])
def test_two_disjoint_prefixes_cannot_reuse_a_single_guard(lane):
    s = _ordinary(lane, count=3)
    e = s.events[KEY]
    e["clips"].append(e["clips"][0] | dict(start=80 * F, end=122 * F))
    for offset in (0, 60):
        _hit(s, offset + 29, 0, binder.THRESHOLD)
        _hit(s, offset + (39 if lane else 35), lane, binder.PROBE_MIN)
    e.update(selected=2, detected=2, guard=2)
    assert _run(s)[KEY] == e
    e["guard"] = 1
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_same_guard_frame_in_bank_and_pending_receipt_preroll_counts_once():
    s = _ordinary(1, count=3)
    _hit(s, 40, 0, binder.THRESHOLD)
    _hit(s, 41, 1, binder.PROBE_MIN)
    _hit(s, 58, 0, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(selected=2, detected=2, guard=1)
    e["clips"][0]["end"] = 58 * F
    e["clips"].append(
        fixture.clip() | dict(kind=1, shadow="", start=34 * F, end=78 * F)
    )
    assert _run(s)[KEY] == e


def test_primary_before_unseen_bank_vote_drains_the_required_history():
    s = _short_after_drop(62)
    _hit(s, 45, 1, binder.PROBE_MIN)  # Only possible trigger 48.
    assert _run(s)[KEY] == s.events[KEY]
    _hit(s, 40, 0, binder.PROBE_MIN)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_unseen_and_published_banks_must_account_for_both_guards():
    s = _short_after_drop(62, count=3)
    _hit(s, 40, 0, binder.THRESHOLD)
    _hit(s, 45, 1, binder.PROBE_MIN)
    _hit(s, 68, 0, binder.THRESHOLD)
    e = s.events[KEY]
    e["guard"] = 2
    assert _run(s)[KEY] == e
    e["guard"] = 1
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_later_unseen_trigger_can_need_one_fewer_guard():
    s = _short_after_drop(97, count=3)
    _hit(s, 26, 0, binder.PROBE_MIN)
    _hit(s, 58, 0, binder.THRESHOLD)
    _hit(s, 74, 1, binder.PROBE_MIN)
    e = s.events[KEY]
    e.update(detected=3, no_speech=1)
    # Frame 58 can be the last of 32 post-trigger frames of NoSpeech.
    # An opening at 83 can use history [59,83) and close through 96.
    assert _run(s)[KEY] == e
    _hit(s, 59, 0, binder.THRESHOLD)
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)


def test_missing_guard_cannot_be_bypassed_by_another_trigger_or_the_pulse():
    s = _series(count=3, tick=39)
    e = s.events[KEY]
    assert _run(s)[KEY] == e  # Geometry alone admits the auxiliary pulse.
    _hit(s, 23, 0, binder.THRESHOLD)
    _hit(s, 34, 1, binder.PROBE_MIN)
    # All possible bank openings from 38 through 44 share frame 23.
    # The raw hits also prevent the auxiliary lane from reaching the tail.
    with pytest.raises(Invalid, match="^hx860_unanchored$"):
        _run(s)
    e["guard"] = 1
    assert _run(s)[KEY] == e
