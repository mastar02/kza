"""Boundaries, counterexamples and causality. No devices or inference."""

from dataclasses import replace
from random import Random

import carryover_report as audit
import carryover_stream as acoustic
import experiment as exp
import latch_report as report
import latch_stream as latch
import pytest
from test_carryover_stream import A, B, P, Q, QUIET, V, Z, following, sample


def replay(ticks, starts=(), ends=None):
    marks = {i: latch.Notice(opens=True) for i in starts}
    for i, delay in (ends or {}).items():
        marks[i] = latch.Notice(opens=i in starts, remaining=24 + delay)
    return list(latch.observe(ticks, lambda i: marks.get(i, report.EMPTY)))


def compare(x, y, target):
    entries = [x, y]
    original = list(audit.replay(entries, "tune", target))
    result, rows = report.contrast(entries, "tune", target, original)
    assert result["baseline"] == audit.summarize(original)
    return result, rows


def test_only_one_frame_requested_and_a_notice_never_selects_its_own_crossing():
    lead = QUIET + (V, P)
    notices = []

    def limited():
        yield from lead
        pytest.fail("future acoustics read")

    def cue(i):
        assert i == len(notices) < len(lead)
        notices.append(i)
        return latch.Notice(opens=i == len(lead) - 1)

    it = latch.observe(limited(), cue)
    events = [next(it) for _ in lead]
    assert len(notices) == len(lead)
    assert events[-1].wait == 10
    assert events == replay(lead)
    # An oracle opening cannot make a cold, unvoiced or regular hit eligible.
    for prefix in [(V, P), QUIET + (P,), QUIET + (V, B), QUIET + (V, A)]:
        assert not replay(prefix, [len(prefix) - 1])[-1].wait


@pytest.mark.parametrize("ms,delay", [(0, 0), (640, 8), (1800, 23)])
def test_never_release_before_real_close_tail_and_verification(ms, delay):
    assert latch.frames(ms) == delay
    ticks = QUIET + (V, P) + (Q,) * 100
    # Quiet alone would have armed after frame 49.
    events = replay(ticks, [25], {30: delay})
    assert [i for i, e in enumerate(events) if e.armed_after] == [23, 54 + delay]
    assert events[54 + delay].armed_after == 54 + delay - 25
    assert all(not e.wait for e in events[26:])


def test_no_reuse_of_silence_that_ended_before_release():
    # 28 quiet frames then speech. At release 54 the quiet proof is stale.
    ticks = QUIET + (V, P) + (Q,) * 28 + (V, P) + QUIET + (V, P)
    events = replay(ticks, [25], {30: 0})
    assert events[55].result == "blocked_renew_silence"
    assert events[-1].result == "reserved"
    assert [i for i, e in enumerate(events) if e.wait] == [25, 81]


@pytest.mark.parametrize("interrupt", [V, Z, A, B, P])
def test_the_last_protected_frame_cannot_rearm_or_reserve(interrupt):
    ticks = QUIET + (V, P) + (Q,) * 28 + (interrupt,) + QUIET
    events = replay(ticks, [25], {30: 0})
    assert not events[54].wait and not events[54].armed_after
    assert not any(e.armed_after for e in events[26:-1])
    assert events[-1].armed_after


def test_incomplete_close_survives_later_window_and_release_order_does_not_shorten():
    ticks = QUIET + (V, P) + QUIET + (V, A) + (Q,) * 120 + (V, P)
    pending = replay(ticks, [25, 51], {54: 0})
    assert not any(e.armed_after or e.wait for e in pending[26:])
    # Completion 1 at 97 must outlive the later window's completion at 78.
    reverse = replay(ticks, [25, 51], {50: 23, 54: 0})
    assert [i for i, e in enumerate(reverse) if e.armed_after] == [23, 97]
    assert reverse[-1].wait


def test_no_unseen_or_negative_deadlines():
    with pytest.raises(exp.Invalid, match="opening_without_crossing"):
        replay(QUIET, [1])
    with pytest.raises(exp.Invalid, match="invalid_release"):
        replay(QUIET, ends={3: 0})
    with pytest.raises(exp.Invalid, match="invalid_release"):
        replay((A, Q), [0], {1: -1})


def test_nonoracle_timer_tracks_every_hit_not_just_the_first_reservation():
    assert latch.MAX_HOLD == 120
    ticks = QUIET + (V, P) + QUIET + (A,) + (Q,) * 120 + (V, P)
    events = list(latch.observe(ticks))
    assert [i for i, e in enumerate(events) if e.armed_after] == [23, 170]
    assert events[-1].wait


def test_never_introduce_a_reservation_for_any_random_suffix_or_invalid_silence():
    rng = Random(120)
    ticks = []
    for _ in range(100):
        ticks.extend((Q,) * rng.randrange(1, 155))
        ticks.extend(rng.choices([V, Z, A, B, P], k=4))
    base = list(acoustic.observe(ticks))
    opens = [i for i, x in enumerate(ticks) if x.ordinary or x.probe]
    closes = {i + 8: 23 for i in opens if i + 8 < len(ticks)}
    for events in (list(latch.observe(ticks)), replay(ticks, opens, closes)):
        assert all(e.wait == base[i].wait for i, e in enumerate(events) if e.wait)
        assert all(
            ticks[i - 23 : i + 1] == list(QUIET)
            for i, e in enumerate(events)
            if e.armed_after
        )


@pytest.mark.parametrize("duration,gap", [(640, 31), (1800, 46)])
def test_ordinary_win_at_final_verification_tick_vs_later_diagnostic(duration, gap):
    outcomes = []
    for actual in (gap, gap + 1):
        _, rows = compare(sample(), following(), actual)
        matching = next(
            t
            for t in rows[0]["trials"]
            if t["policy"] == "oracle" and t["verification_ms"] == duration
        )
        outcomes.append(matching["window"])
    at, later = outcomes
    assert at["flags"] == ["ordinary_during_verification"]
    assert later["flags"] == [] and later["late_ordinary"]
    assert at["reservation"] == later["reservation"] == "reserved"


def test_endpoint_removed_and_insufficient_verification_are_censored():
    x = sample()
    post = replace(x, end=45, pulses=x.pulses[:45] + QUIET + (Q,) * 4)
    result, rows = compare(post, x, 0)
    for trial in result["trials"]:
        assert trial["partial"]["missing_close"] == 1
        assert trial["censored_frames"] == len(x.pulses) - 24
    new = rows[1]["trials"][1]["window"]
    assert new["reservation"] == "blocked_occupied"
    assert "prior_close_unknown" in new["flags"]
    assert new["partial"] == "short_verification"
    assert "short_verification" in new["flags"]
    assert not rows[1]["trials"][1]["reservations"]


def test_full_profiles_reveal_the_cost_of_a_fixed_hold_and_partial_results():
    x = sample()
    y = replace(x, key="next", pulses=x.pulses + QUIET)
    out, rows = compare(x, y, None)
    oral, _, slow, timer = out["trials"]
    assert oral["requests"]["eligible"] == 2 and not oral["counterexample"]
    assert slow["requests"]["eligible"] == 2
    assert timer["requests"]["lost_isolated"] == 1
    assert timer["checks"]["lost_full_requests"] == 1
    assert timer["counterexample"]
    assert rows[1]["trials"][-1]["window"]["reservation"] == "blocked_occupied"


def test_partial_profile_keeps_denominator_and_labels_do_not_affect_gate():
    x = sample()
    out, rows = compare(x, x, 24)
    assert out["trials"][0]["requests"]["isolated"] == 2
    _, changed = compare(replace(x, request=False), replace(x, request=False), 24)
    for a, b in zip(rows, changed, strict=True):
        assert a["trials"] == b["trials"]


def test_removing_a_second_reservation_can_expose_an_old_control():
    # A secondary control has a long quiet body. The next input shows
    # weak VAD (enough to cross but not to veto a tail) and a probe.
    x = replace(
        sample(),
        request=False,
        end=59,
        pulses=QUIET + (V,) * 10 + (P,) + QUIET * 2,
        window=replace(sample().window, close=58),
    )
    y = replace(
        following(P), pulses=(Q,) * 23 + (replace(V, voiced=False), P, Q) + QUIET
    )
    result, rows = compare(x, y, 0)
    assert rows[0]["baseline"]["failures"] == ["overlapping_reservation"]
    assert rows[1]["baseline_reservations"] == [60]
    assert not rows[1]["trials"][0]["reservations"]
    assert result["trials"][0]["checks"]["new_controls"] == 1
    assert result["trials"][0]["checks"]["new_controls_equal"] == 1
    assert result["trials"][0]["counterexample"]
