"""FJ1-R. Bound the first command in the synthetic run, without granting permission.

The civil stamps in the event body and history use TestClock. Trace.us instead
times the local RPC at its two boundaries. Live events can be *received* late.
The turn and last receipt bound the age at resolution and dispatch. They do
not expose the internal checks, generation or instant of sending. Neither the
endpoint nor its private 2500 ms timer is in the trace. Never restart that
timer at publication or infer silence from the duration of a wait.
"""

from collections import defaultdict

import function_journey as fj
from experiment import Invalid, require
from journey_effects import _KINDS
from journey_effects_house import fields, string, uint

_AGE_MS = 10_000
_RPC_US = 2_600_000


def _unsigned(n):
    return uint(n) and n < 2**64


def _session(row, flags):
    """Validate only the evidence exposed by the synthetic subscriber and rig."""
    audio = row["audio"]
    for key in ("subscribers_at_start", "subscribers_at_stop"):
        require(_unsigned(audio[key]), "fj_clock_subscribers")
        if audio[key] != 1:
            flags.add(key)
    for key, value, ok in (
        ("consent_changed", row["consent_continuous"], True),
        ("drain_timeout", row["drain_timeout"], False),
        ("eof_timeout", audio["eof_timeout"], False),
    ):
        require(type(value) is bool, "fj_clock_session")
        if value != ok:
            flags.add(key)


def _events(row, session, clock):
    origin, end = row["origin_ms"], row["end_ms"]
    require(
        _unsigned(origin)
        and _unsigned(end)
        and 0 < origin <= end
        and type(row["offset_ms"]) is int
        and -(2**63) <= row["offset_ms"] < 2**63
        and type(row["events"]) is list
        and len(row["events"]) <= 2048,
        "fj_clock_run",
    )
    records = defaultdict(list)
    last = 0
    for i, event in enumerate(row["events"]):
        fields(event, "event us body")
        name, us, body = event["event"], event["us"], event["body"]
        require(string(name), "fj_clock_event")
        if us is None:
            if name != "subscribe":
                clock.add("unclocked_event")
        else:
            require(_unsigned(us) and last <= us, "fj_clock_order")
            last = us
            # Compare elapsed spans only, allowing the last fractional ms.
            # Trace.start precedes the origin sample, so excess means an
            # unproved envelope, not proof of processing after shutdown.
            if us >= 1000 * (end - origin + 1):
                clock.add("trace_outside_run")
        if name in ("turn", "wake", "tts"):
            fields(body, "id room emitted_ms value")
            require(_unsigned(body["emitted_ms"]), "fj_clock_live")
            if not origin <= body["emitted_ms"] <= end:
                clock.add("event_outside_run")
            if name == "turn":
                value = body["value"]
                require(type(value) is dict, "fj_clock_turn")
                if "admitted" not in value:  # failed or late action patch
                    continue
                require(
                    type(value["admitted"]) is bool
                    and all(string(body[k]) for k in ("id", "room"))
                    and string(value["kind"]),
                    "fj_clock_turn",
                )
        elif name == "publication":
            require(_unsigned(body["kind"]) and 1 <= body["kind"] <= 5, "fj_clock_kind")
            if body["kind"] not in _KINDS:
                continue
            require(
                string(body["id"])
                and string(body["room"])
                and _unsigned(body["capture_epoch"]),
                "fj_clock_publication",
            )
        elif name == "subscribe":
            require(type(body) is bool, "fj_clock_subscribe")
        elif name == "audio_error":
            session.add("audio_error")
        elif name == "tail":
            fields(body, "id room epoch")
            require(
                string(body["id"])
                and string(body["room"])
                and _unsigned(body["epoch"]),
                "fj_clock_tail",
            )
        elif name == "tail_end":
            fields(body, "start state error")
            state, error = body["state"], body["error"]
            require(
                _unsigned(body["start"])
                and (
                    (_unsigned(state) and state <= 2 and error is None)
                    or (state is None and _unsigned(error) and 1 <= error <= 16)
                ),
                "fj_clock_tail_end",
            )
        records[name].append((i, event))
    if records["subscribe"] != [(0, {"event": "subscribe", "us": None, "body": True})]:
        session.add("subscription")
    # A missing clock or an out-of-run event also defeats session coverage.
    session.update(clock)
    return records


def _stamp(row, pub, key, flags):
    native, translated = pub[key], pub["test_" + key]
    require(
        _unsigned(native)
        and _unsigned(translated)
        and (
            native == translated == 0
            or (
                native > 0
                and translated > 0
                and native + row["offset_ms"] == translated
            )
        ),
        "fj_clock_translation",
    )
    if not native:
        flags.add("missing_" + key)
        return None
    if not row["origin_ms"] <= translated <= row["end_ms"]:
        flags.add("source_outside_run")
    return translated


def _bind(row, records, clock, session):
    pubs, turns = records["publication"], records["turn"]
    if not pubs:
        clock.add("no_command")
        return None, None
    pos, event = pubs[0]
    pub = event["body"]
    captured = _stamp(row, pub, "captured_ms", clock)
    bound = _stamp(row, pub, "bound_ms", clock)
    if captured is not None and bound is not None:
        require(bound <= captured, "fj_clock_bound")
    if len(pubs) > 1 or len(turns) > 1:
        clock.add("multiple_commands")
    if not turns:
        clock.add("no_turn")
        return captured, None
    i, turn_event = turns[0]
    turn = turn_event["body"]
    if not (
        pos < i
        and pub["id"] == turn["id"]
        and pub["room"] == turn["room"]
        and _KINDS[pub["kind"]] == turn["value"]["kind"]
    ):
        clock.add("turn_unbound")
        return captured, None
    if turn["value"].get("reason") == "stale_voice_stream":
        session.add("stale_voice_stream")
    return captured, turn


def _tail(records, turn, required):
    starts, ends = records["tail"], records["tail_end"]
    if not starts and not ends:
        return ("missing" if required else "not_required"), None
    if len(starts) != 1 or len(ends) > 1 or not records["publication"]:
        return "unbound", None
    p, publication = records["publication"][0]
    i, start = starts[0]
    pub, request = publication["body"], start["body"]
    if not (
        p < i
        and pub["id"] == request["id"]
        and pub["room"] == request["room"]
        and pub["capture_epoch"] == request["epoch"]
    ):
        return "unbound", None
    if not ends:
        return "incomplete", None
    j, finish = ends[0]
    reply = finish["body"]
    if not (i < j and reply["start"] == i and turn and j < records["turn"][0][0]):
        return "unbound", None
    if start["us"] is None or finish["us"] is None:
        return "incomplete", None
    us = finish["us"] - start["us"]
    if (
        us > _RPC_US
        or reply["error"] == 4
        or turn["value"].get("reason") == "speech_tail_expired"
    ):
        return "expired", us
    if reply["error"] is not None:
        return "error", us
    return ("unknown", "quiet", "continued")[reply["state"]], us


def _ages(row, captured, turn, needs_receipt, bounded, flags):
    roots = row["history"]["roots"]
    require(type(roots) is list, "fj_clock_history")
    times = [root["at"] for root in roots]
    require(all(map(_unsigned, times)), "fj_clock_receipt")
    if needs_receipt and not times:
        flags.add("no_receipt")
    if any(not row["origin_ms"] <= t <= row["end_ms"] for t in times):
        flags.add("receipt_outside_run")
    if turn and any(t < turn["emitted_ms"] for t in times):
        flags.add("receipt_before_turn")

    def age(label, at):
        if captured is None or at is None:
            return None
        if at < captured:
            flags.add(label + "_before_capture")
            return None
        elapsed = at - captured
        if bounded and elapsed >= _AGE_MS:
            flags.add(label + "_expired")
        return elapsed

    return age("turn", turn["emitted_ms"] if turn else None), age(
        "receipt", max(times, default=None)
    )


def check(case: dict, row: dict) -> dict:
    """Return independent evidence flags. Missing observations never earn credit.

    Queries and controls need no tail unless a device attempt was observed.
    Check all calls, even on controls. A quiet RPC does not refresh clock_ok.
    Denial, absence and interrupted calls remain observations. Corrupt wire
    types, inconsistent translations and impossible trace order raise Invalid.
    """
    return _check(case, row, fj.oracle)


def _check(case, row, oracle):
    try:
        require(
            row["schema"] == "nexa-synthetic-journey-r1"
            and row["case"]["id"] == case["id"],
            "fj_clock_case",
        )
        expected = oracle(case, row["case"]["initial"])
        session, clock = set(), set()
        _session(row, session)
        records = _events(row, session, clock)
        captured, turn = _bind(row, records, clock, session)
        attempted = bool(row.get("house", {}).get("posts"))
        required = bool(
            expected["tail_checked"] or row["history"]["roots"] or attempted
        )
        tail, duration = _tail(records, turn, required)
        age_turn, age_receipt = _ages(
            row,
            captured,
            turn,
            bool(expected["posts"]) or attempted,
            tail != "not_required",
            clock,
        )
        tail_ok = tail in ("quiet", "not_required")
        reasons = clock | session
        if not tail_ok:
            reasons.add("tail_" + tail)
        return dict(
            clock_ok=not clock,
            tail_ok=tail_ok,
            session_ok=not session,
            tail=tail,
            age_turn_ms=age_turn,
            age_receipt_ms=age_receipt,
            tail_us=duration,
            reasons=sorted(reasons),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        raise Invalid("fj_clock_malformed") from None
