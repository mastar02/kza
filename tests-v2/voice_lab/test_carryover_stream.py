"""These counterexamples use no WAV, inference, case labels or archived data."""

from dataclasses import replace

import carryover_report as audit
import causal_cover_stream as live
import pytest
import rebind_reads as binder
from carryover_inputs import Entry, Window
from carryover_stream import observe, pulse
from experiment import Invalid


def frame(p=0.1, b=0.2, m=None, vad=0.1, rms=0.001):
    return pulse(live.Frame(p, b, b if m is None else m, signal=(vad, rms)))


Q = frame()
Z = frame(rms=0)
V = frame(vad=live.VAD, rms=live.MIN_RMS)
P = frame(m=binder.PROBE_MIN)
B = frame(b=0.55)
A = frame(p=0.4)
QUIET = (Q,) * 24


@pytest.mark.parametrize(
    "interrupt", [V, Z, frame(vad=live.VAD), frame(rms=live.MIN_RMS), P, A, B]
)
def test_require_unbroken_silence_at_boot_and_after_a_crossing(interrupt):
    ticks = QUIET[:-1] + (interrupt,) + QUIET[:-1] + (V, P)
    assert not any(e.wait or e.armed_after for e in observe(ticks))
    prefix = QUIET + (V, P)
    events = list(observe(prefix + ticks + QUIET + (V, P)))
    assert [e.wait for e in events if e.wait] == [10, 10]
    assert [e.armed_after for e in events if e.armed_after] == [24, len(ticks) + 24]


def test_zero_returns_to_lock_even_after_a_valid_silence():
    assert list(observe(QUIET + (Z, V, P)))[-1].result == "blocked_blank"
    assert list(observe((Z,) * 300 + (V, P)))[-1].result == "blocked_blank"
    assert list(observe(QUIET + (P, V, P)))[-1].result == "blocked_spent"


@pytest.mark.parametrize("hit", [frame(p=0.4, m=0.91), frame(b=0.55, m=0.99)])
def test_ordinary_always_wins_and_cannot_be_undone_by_p12(hit):
    events = list(observe(QUIET + (V, hit, V, P)))
    assert events[-3].result == "ordinary"
    assert events[-1].result == "blocked_ordinary"
    assert not any(e.wait for e in events)


def test_stream_consumes_no_future_and_never_upgrades_a_previous_crossing():
    prefix = QUIET + (V,) * 15 + (P,)

    def limited():
        yield from prefix
        pytest.fail("read ahead")

    stream = observe(limited())
    expected = [next(stream) for _ in prefix]
    assert expected[-1].wait == 3
    for suffix in (QUIET, (A,), (P, B), (Z,), (V,) * 50):
        assert list(observe(prefix + suffix))[: len(prefix)] == expected


@pytest.mark.parametrize("bad", [None, (0.1, float("nan")), (-1, 0), (True, 0), (0, 2)])
def test_unmeasured_frames_invalidate_the_experiment(bad):
    with pytest.raises(Invalid):
        pulse(live.Frame(0.2, 0.1, 0.1, signal=bad))


def sample():
    # First crossing 34, prior speech from 24 => wait 8. Last voice is
    # the closing frame 48. The earliest legal rearm is 72 inclusive.
    return Entry(
        "a",
        True,
        24,
        49,
        QUIET + (V,) * 10 + (P,) + (V,) * 14 + QUIET,
        Window(34, 48, 18, 42),
    )


def following(head=A):
    return Entry("b", False, 24, 26, QUIET + (head, V) + QUIET, None)


def rows(x, y, target):
    return list(audit.replay([x, y], "tune", target))


def test_competition_at_last_tail_frame_vetoes_and_next_frame_only_warns():
    at, later = (rows(sample(), following(), gap)[0] for gap in (23, 24))
    assert at["reservations"] == later["reservations"] == [34]
    assert at["window"]["failures"] == ["ordinary_through_tail"]
    assert later["window"]["failures"] == []
    assert later["window"]["late_ordinary"] is True
    assert later["window"]["tail_crosses_join"]
    assert later["window"]["resolution"] == 72
    assert not later["window"]["early_rearm"]


@pytest.mark.parametrize("head,reason", [(Z, "digital_blank"), (V, "final_voice")])
def test_suffix_vetoes_on_blank_or_last_voice(head, reason):
    out = rows(sample(), following(head), 23)
    assert out[0]["window"]["failures"] == [reason]
    assert audit.summarize(out)["requests"]["lost"] == 1


def test_known_pair_and_incomplete_tail_do_not_count():
    assert "continued" in rows(sample(), following(V), 0)[0]["window"]["failures"]
    short = replace(sample(), pulses=sample().pulses[:-1])
    assert list(audit.replay([short], "tune", None))[0]["window"]["failures"] == [
        "short_tail"
    ]


def test_trimming_reports_missing_close_and_never_stitches_an_invented_endpoint():
    x = sample()
    post = replace(x, end=45, pulses=x.pulses[:45] + QUIET + (Q,) * 4)
    out = rows(post, following(), 0)
    assert out[0]["window"]["close"] is None
    assert out[0]["window"]["failures"] == ["missing_close"]
    assert audit.summarize(out)["missing_closes"] == 1
    full = rows(post, following(), None)
    assert full[0]["window"]["early_rearm"] == [68]
    assert audit.summarize(full)["counterexample"]


def test_scope_of_a_reservation_never_migrates_to_a_second_peak():
    x = sample()
    out = rows(following(), x, 0)
    # Original pre-roll replaced with a previous source cannot be accredited.
    assert "missing_preroll" in out[1]["window"]["failures"]
    assert out[1]["window"]["reservation"] == "blocked_ordinary"
    assert audit.summarize(out)["requests"]["reserved"] == 0


def test_ordinary_window_and_repeated_p12_are_audited_even_after_valid_rearm():
    x = sample()
    pulses = QUIET + (A,) + QUIET + (V, P) + QUIET + (V, P)
    item = replace(x, pulses=pulses, end=len(pulses), window=Window(24, 41, 10))
    out = rows(item, following(), None)
    assert out[0]["reservations"] == [50, 76]
    checks = audit.summarize(out)["checks"]
    assert checks == dict(
        early_rearms=1,
        overlapping_reservations=1,
        repeated_reservations=1,
        after_ordinary=1,
        lost_full=0,
    )


def test_preserve_margins_with_blank_activity_and_late_crossings():
    x, y = sample(), following()
    x = replace(x, pulses=x.pulses[:-3] + (Z, Q, Q))
    y = replace(y, pulses=(Q, P) + y.pulses[2:])
    out = rows(x, y, 0)
    assert out[0]["trimmed"] == [0, 2]
    assert out[1]["trimmed"] == [1, 0]
    assert out[1]["gap"] == 45
    assert out[0]["digital_blanks"] == 1
    assert audit.summarize(out)["gap_mismatches"] == 1


@pytest.mark.parametrize("target", audit.GAPS)
def test_exact_gap_without_padding_or_reorder_and_labels_are_not_gate_inputs(target):
    x, y = sample(), following()
    out = rows(x, y, target)
    assert out[1]["gap"] == (48 if target is None else target)
    flipped = rows(
        replace(x, request=False, window=None), replace(y, request=True), target
    )
    for a, b in zip(out, flipped, strict=True):
        assert a == b | {"window": a["window"], "request": a["request"]}


def test_schedules_are_reproducible_and_all_occurrences_explicit():
    banks = {"tune": [sample()], "guard": [following(), replace(following(), key="c")]}
    for first in audit.ORDERS:
        items = audit.schedule(banks, first)
        assert len(items) == 4 and items.count(sample()) == 2
        assert {e.key for e in items} == {"a", "b", "c"}
        assert (items[0] == sample()) is (first == "tune")
        assert items == audit.schedule({k: v[::-1] for k, v in banks.items()}, first)


def test_a_later_extra_overlapping_prior_ordinary_tail_never_counts_as_ready():
    # The first utterance contains a long quiet pause. The gate unlocks
    # before the ordinary tail is complete. The next crop itself is intact.
    old = Entry(
        "old", False, 24, 59, QUIET + (A,) + (V,) * 10 + QUIET * 2, Window(24, 58, 0)
    )
    y = sample()
    y = replace(y, pulses=(Q,) * 18 + (frame(rms=0.003),) + y.pulses[19:])
    out = rows(old, y, 6)
    assert out[0]["window"]["overlapping_reservations"] == [75]
    assert out[1]["window"]["reservation"] == "reserved"
    assert out[1]["window"]["failures"] == ["prior_overlap"]
    assert audit.summarize(out)["requests"]["trace_ready"] == 0
