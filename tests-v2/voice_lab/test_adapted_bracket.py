"""WT307 synthetic clock evidence. No models, real clocks or services."""

from copy import deepcopy

import pytest

from adapted_bracket import check
from experiment import Invalid
import journey_clock
from test_journey_join import answer, begin, error, event


T = 1_800_000_000_000


def _row(before=1500, after=1501, *, span=1, feed=1000):
    return dict(
        origin_ms=T,
        end_ms=T + span,
        offset_ms=-1000,
        events=[
            event("subscribe", True, None),
            event("feed_end", dict(end_before_us=before, end_after_us=after), feed),
        ],
    )


def _live(name, us, ms):
    return event(name, dict(id="synthetic", room="room", emitted_ms=ms, value={}), us)


def _measure(row):
    saved = deepcopy(row)
    result = check(row)
    assert saved == row
    flags = set()
    journey_clock._events(row, set(), flags)
    assert result["subscribe"] == 1
    assert result["timed"] == len(row["events"]) - 1
    assert sum(result[k] for k in ("before", "uncertain", "after")) == result["timed"]
    assert result["has_after"] is bool(result["after"])
    assert result["has_uncertain"] is bool(result["uncertain"])
    for flag, count in (
        ("trace_outside_run", "historical_excess"),
        ("event_outside_run", "emitted_outside"),
    ):
        assert result[flag] is (flag in flags) is bool(result[count])
    return result


def test_ties_on_both_edges_and_distinct_historical_and_emission_boundaries():
    row = _row()
    row["events"] += [
        _live("wake", 1499, T - 1),
        _live("turn", 1500, T),
        _live("tts", 1501, T + 1),
        _live("turn", 1502, T + 2),
        event("audio_error", 14, 1999),
        event("cancel", "synthetic", 2000),
        event("play_end", dict(error=1), 2000),
    ]
    assert _measure(row) == dict(
        subscribe=1,
        timed=8,
        before=2,
        uncertain=2,
        after=4,
        historical_excess=2,
        emitted_outside=2,
        has_after=True,
        has_uncertain=True,
        trace_outside_run=True,
        event_outside_run=True,
    )


def test_equal_bounds_include_feed_and_all_records_at_same_microsecond():
    row = _row(1000, 1000)
    row["events"] += [event("excluded_mode", 2, 1000), _live("turn", 1000, T)]
    stats = _measure(row)
    assert stats["uncertain"] == 3
    assert stats["after"] == stats["before"] == 0


def test_definite_late_reception_can_precede_historical_threshold():
    row = _row()
    row["events"].append(_live("wake", 1999, T))
    stats = _measure(row)
    assert stats["after"] == 1 and not stats["trace_outside_run"]
    assert not stats["has_uncertain"]


def test_long_bracket_preserves_excess_even_when_order_cannot_be_proved():
    row = _row(1500, 90_000)
    row["events"].append(_live("turn", 2000, T))
    stats = _measure(row)
    assert stats["historical_excess"] == stats["uncertain"] == 1
    assert not stats["has_after"]


@pytest.mark.parametrize(
    "lo,hi",
    [
        (0, 0),
        (999, 999),
        (1000, 1000),
        (1234, 1999),
        (1999, 2000),
        (2500, 7555),
        (2**64 - 1, 2**64 - 1),
    ],
)
def test_exact_integer_envelope_including_sub_ms_and_large_values(lo, hi):
    minimum = lo // 1000
    maximum = (hi + 1 + 999) // 1000
    for span in (minimum, maximum):
        assert _measure(_row(lo, hi, span=span, feed=0))["timed"] == 1
    for span in (minimum - 1, maximum + 1):
        with pytest.raises(Invalid):
            check(_row(lo, hi, span=span, feed=0))


def _calls():
    row = _row(feed=1)
    row["events"][1:1] = [
        begin(),
        event("tail", dict(id="synthetic", room="room", epoch=0)),
    ]
    # The third request starts after feed_end. Its reference is index 4,
    # not the third RPC or the third timed entry.
    row["events"] += [
        begin("b"),
        dict(error(4), us=1500),
        event("tail_end", dict(start=2, state=1, error=None), 1501),
        dict(answer(1, text="synthetic sentinel"), us=1502),
    ]
    return row


def test_interleaved_replies_across_feed_marker_and_late_result_without_text():
    stats = _measure(_calls())
    assert (stats["before"], stats["uncertain"], stats["after"]) == (4, 2, 1)
    assert all(type(n) in (int, bool) for n in stats.values())


def test_rpc_failure_and_cancelled_wait_preserve_all_observations():
    row = _calls()
    row["events"][6]["body"].update(state=None, error=14)
    row["events"].pop()
    assert _measure(row)["timed"] == 6


@pytest.mark.parametrize(
    "index,start",
    [
        (5, None),
        (5, 3),
        (5, 2),
        (5, 5),
        (5, 6),
        (6, 1),
        (6, 0),
        (7, True),
        (7, 1.0),
        (7, 4),
    ],
)
def test_reply_reference_is_strictly_previous_unique_and_same_rpc(index, start):
    row = _calls()
    row["events"][index]["body"]["start"] = start
    with pytest.raises(Invalid, match="wt307_reference|fj_clock_tail_end"):
        check(row)


@pytest.mark.parametrize("index", [5, 6, 7])
def test_no_reply_can_complete_twice(index):
    row = _calls()
    row["events"].append(dict(row["events"][index], us=1600))
    with pytest.raises(Invalid, match="wt307_reference"):
        check(row)


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"end_before_us": 1500},
        {"end_after_us": 1500},
        dict(end_before_us=1500, end_after_us=1500, extra="sentinel"),
    ],
)
def test_exact_body_and_no_legacy_fallback(body):
    row = _row()
    row["events"][1]["body"] = body
    with pytest.raises(Invalid, match="wt307_body"):
        check(row)


@pytest.mark.parametrize("key", ["end_before_us", "end_after_us"])
@pytest.mark.parametrize("value", [None, True, 1500.0, -1, 2**64, "sentinel"])
def test_non_wire_bounds(key, value):
    row = _row()
    row["events"][1]["body"][key] = value
    with pytest.raises(Invalid, match="wt307_order"):
        check(row)


@pytest.mark.parametrize("before,after", [(999, 1501), (1501, 1500)])
def test_feed_must_precede_the_entire_ordered_bracket(before, after):
    with pytest.raises(Invalid, match="wt307_order"):
        check(_row(before, after))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.pop("events"),
        lambda r: r.update(events=tuple(r["events"])),
        lambda r: r.update(origin_ms=0),
        lambda r: r.update(origin_ms=True),
        lambda r: r.update(end_ms=T - 1),
        lambda r: r.update(end_ms=float(T + 1)),
        lambda r: r.update(origin_ms=2**63 - 1, end_ms=2**63),
        lambda r: r.update(offset_ms=True),
        lambda r: r["events"].pop(1),
        lambda r: r["events"].append(deepcopy(r["events"][1])),
        lambda r: r["events"].pop(0),
        lambda r: r["events"].reverse(),
        lambda r: r["events"].append(event("subscribe", True, None)),
        lambda r: r["events"][0].update(us=0),
        lambda r: r["events"][0].update(body=False),
        lambda r: r["events"][0].update(body=1),
        lambda r: r["events"][1].update(us=None),
        lambda r: r["events"][1].update(us=True),
        lambda r: r["events"][1].update(us=-1),
        lambda r: r["events"][1].update(extra="sentinel"),
        lambda r: r["events"].append(event("cancel", "sentinel", 999)),
        lambda r: r["events"].append(event("cancel", "sentinel", None)),
        lambda r: r["events"].append(event("cancel", "sentinel", 2**64)),
        lambda r: r["events"].append(event("sentinel", {}, 1000)),
        lambda r: r["events"].append(event("turn", {}, 1000)),
        lambda r: r["events"].append(_live("wake", 1000, True)),
        lambda r: r["events"].append(event("play_end", dict(error=True), 1000)),
        lambda r: r["events"].append(event("excluded_mode", 1, 1000)),
        lambda r: r["events"].append(event("audio_error", 0, 1000)),
        lambda r: r["events"].append(event("cancel", None, 1000)),
    ],
)
def test_impossible_trace_rejected_without_echo(mutation):
    row = _row()
    mutation(row)
    with pytest.raises(Invalid) as exc:
        check(row)
    assert "sentinel" not in str(exc.value)


def test_exact_trace_capacity_including_subscription_and_feed():
    row = _row()
    row["events"].extend(event("cancel", "synthetic", 2000) for _ in range(2046))
    assert _measure(row)["after"] == 2046
    row["events"].append(event("cancel", "synthetic", 2000))
    with pytest.raises(Invalid, match="fj_clock_run"):
        check(row)


def test_all_events_count_even_when_journey_clock_skips_non_command_publications():
    row = _row()
    row["events"] += [
        event("publication", dict(kind=2), 1500),
        event("play_end", dict(id="mock", completed=False, interrupted=True), 1501),
        event("publication", dict(kind=2), 2000),
    ]
    result = _measure(row)
    assert result["timed"] == 4
    assert result["uncertain"] == 2
    assert result["after"] == result["historical_excess"] == 1


@pytest.mark.parametrize(
    ("index", "updates", "reason"),
    [
        (1, {"extra": 1}, "wt307_asr"),
        (5, {"error": True}, "wt307_asr_end"),
        (5, {"error": 0}, "wt307_asr_end"),
        (5, {"state": None}, "wt307_asr_end"),
        (6, {"state": None}, "fj_clock_tail_end"),
        (6, {"error": 14}, "fj_clock_tail_end"),
        (7, {"error": 1}, "wt307_asr_end"),
    ],
)
def test_rpc_result_envelopes_are_not_interchangeable(index, updates, reason):
    row = _calls()
    row["events"][index]["body"].update(updates)
    with pytest.raises(Invalid, match=reason):
        check(row)
