"""WT307. Audit a parsed synthetic journey from 333d5f0a, without scoring it.

Trace times concern observation, not emission or execution. The new bracket
binds the end of observation, not the earlier feed marker. The original
journey_clock flags remain independent of that bracket.
"""

from bisect import bisect_left, bisect_right

from experiment import Invalid, require
import journey_clock as clock
import journey_join as rpc

_LIVE = ("turn", "wake", "tts")


def _structure(index, name, body, pending):
    # Trace::record returns rows.len() before insertion, including subscribe
    # and feed_end. Completions may interleave or never be recorded.
    if name in (*_LIVE, "publication", "feed_end"):
        return  # Only time is in scope here. RPC bodies are checked by journey_join.
    if name in ("asr", "tail"):
        if name == "asr":
            require(type(body) is dict and body.keys() == rpc.START, "wt307_asr")
        pending[index] = name + "_end"
    elif name in ("asr_end", "tail_end"):
        require(type(body) is dict, "wt307_reply")
        start = body.get("start")
        require(
            type(start) is int and pending.pop(start, None) == name,
            "wt307_reference",
        )
        # journey_clock already checks tail_end's nullable state/error pair.
        if name == "asr_end":
            if "error" in body:
                require(
                    body.keys() == {"start", "error"}
                    and type(body["error"]) is int
                    and 0 < body["error"] < len(rpc.CODES),
                    "wt307_asr_end",
                )
            else:
                require(body.keys() == rpc.END, "wt307_asr_end")
    elif name == "excluded_mode":
        require(
            type(body) is int and -(2**31) <= body < 2**31 and body != 1, "wt307_mode"
        )
    elif name == "audio_error":
        require(type(body) is int and 0 < body < len(rpc.CODES), "wt307_audio")
    elif name == "cancel":
        require(type(body) is str, "wt307_cancel")
    elif name == "play_end":
        require(
            type(body) is dict
            and (
                (
                    body.keys() == {"error"}
                    and type(body["error"]) is int
                    and 0 < body["error"] < len(rpc.CODES)
                )
                or (
                    body.keys() == {"id", "completed", "interrupted"}
                    and type(body["id"]) is str
                    and type(body["completed"]) is type(body["interrupted"]) is bool
                )
            ),
            "wt307_play",
        )
    else:
        raise Invalid("wt307_event")


def _check(row):
    require(type(row) is dict, "wt307_row")
    session, flags = set(), set()
    records = clock._events(row, session, flags)
    require("subscription" not in session, "wt307_subscription")
    require("unclocked_event" not in flags, "wt307_unclocked")
    origin, end = row["origin_ms"], row["end_ms"]
    require(end < 2**63, "wt307_civil")
    span = end - origin
    require(len(records["feed_end"]) == 1, "wt307_feed")
    _, marker = records["feed_end"][0]
    body = marker["body"]
    require(
        type(body) is dict and body.keys() == {"end_before_us", "end_after_us"},
        "wt307_body",
    )
    lower, upper = body["end_before_us"], body["end_after_us"]
    require(
        clock._unsigned(lower)
        and clock._unsigned(upper)
        and marker["us"] <= lower <= upper,
        "wt307_order",
    )
    # Both clocks floor their observations. ceil((upper + 1) / 1000)
    # is upper // 1000 + 1 even at an exact millisecond boundary.
    require(lower // 1000 <= span <= upper // 1000 + 1, "wt307_span")

    times, pending = [], {}
    emitted_outside = 0
    for index, event in enumerate(row["events"]):
        if index == 0:
            continue  # Exactly one untimed subscribe, validated above.
        name, body = event["event"], event["body"]
        _structure(index, name, body, pending)
        if name in _LIVE:
            emitted_outside += int(not origin <= body["emitted_ms"] <= end)
        times.append(event["us"])

    # Count every timed observation including feed_end. Equal microseconds
    # cannot be ordered against either edge of the sampled endpoint.
    before = bisect_left(times, lower)
    through = bisect_right(times, upper)
    return dict(
        subscribe=1,
        timed=len(times),
        before=before,
        uncertain=through - before,
        after=len(times) - through,
        historical_excess=len(times) - bisect_left(times, (span + 1) * 1000),
        emitted_outside=emitted_outside,
        has_after=through < len(times),
        has_uncertain=through > before,
        trace_outside_run="trace_outside_run" in flags,
        event_outside_run="event_outside_run" in flags,
    )


def check(row):
    """Return counts and flags only. The caller authenticates the producer."""
    try:
        return _check(row)
    except (TypeError, KeyError, ValueError, IndexError):
        raise Invalid("wt307_structure") from None
