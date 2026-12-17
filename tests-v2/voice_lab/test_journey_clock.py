"""Synthetic clock records only. No capture, speech, network or fixture files."""

import json

import pytest

import function_journey as fj
from experiment import Invalid
from journey_clock import check
from test_boundary_trace import _manifest

T = 1_800_000_000_000
ROOM = "escritorio"
ID = "synthetic-do-not-print"
KINDS = {
    1: "UTTERANCE_KIND_COMMAND",
    4: "UTTERANCE_KIND_RECOVERED_COMMAND",
    5: "UTTERANCE_KIND_MULTI_RATE_WAKE",
}


@pytest.fixture(scope="module")
def cases():
    return {
        c["expected"]: c | fj._annotation(c)
        for split in fj.SPLITS
        for c in _manifest(split)
    }


def _event(name, us, body):
    return dict(event=name, us=us, body=body)


def _live(name, us, emitted_ms, **value):
    return _event(name, us, dict(id=ID, room=ROOM, emitted_ms=emitted_ms, value=value))


def _row(case, kind=1, offset=-1_000_000):
    expected = fj.oracle(case)
    pub = dict(
        id=ID,
        room=ROOM,
        kind=kind,
        capture_epoch=0,
        captured_ms=T + 1000 - offset,
        test_captured_ms=T + 1000,
        bound_ms=T + 100 - offset,
        test_bound_ms=T + 100,
    )
    events = [
        _event("subscribe", None, True),
        _event("publication", 1_500_000, dict(kind=2)),
        _event("publication", 1_800_000, pub),
    ]
    if expected["tail_checked"]:
        events += [
            _event("tail", 2_000_000, dict(id=ID, room=ROOM, epoch=0)),
            _live("wake", 2_100_000, T + 1850),
            _event("tail_end", 3_800_219, dict(start=3, state=1, error=None)),
        ]
    # The listener can lag even the completion of the action. Never subtract
    # reception.us from civil dates or include that lag in the RPC duration.
    events += [
        _event("feed_end", 11_000_000, None),
        _live("turn", 12_500_321, T + 4900, admitted=True, kind=KINDS[kind]),
        _live("tts", 12_500_321, T + 5400, status="started"),
    ]
    roots = [dict(request_id="voice-a", at=T + 5200)] if expected["posts"] else []
    return dict(
        schema="nexa-synthetic-journey-r1",
        case=dict(id=case["id"], initial=case["initial"]),
        origin_ms=T,
        end_ms=T + 14_000,
        offset_ms=offset,
        consent_continuous=True,
        drain_timeout=False,
        audio=dict(subscribers_at_start=1, subscribers_at_stop=1, eof_timeout=False),
        events=events,
        history=dict(roots=roots, receipts=expected["receipts"]),
    )


@pytest.fixture
def action(cases):
    return cases["off"], _row(cases["off"])


@pytest.mark.parametrize("kind,offset", [(1, -1234), (4, 0), (5, 1234)])
def test_separate_clocks_and_late_status(cases, kind, offset):
    case = cases["room_off"]
    row = _row(case, kind, offset)
    row["events"].append(_live("turn", 13_500_000, T + 5300, status="action_recorded"))
    result = check(case, row)
    assert result == dict(
        clock_ok=True,
        session_ok=True,
        tail_ok=True,
        tail="quiet",
        age_turn_ms=3900,
        age_receipt_ms=4200,
        tail_us=1_800_219,
        reasons=[],
    )
    assert ID not in json.dumps(result)


@pytest.mark.parametrize("label", ["time", "temperature", "state", "none"])
def test_no_acoustic_gate_required_for_a_query_or_control(cases, label):
    row = _row(cases[label])
    row["events"][-2]["body"]["emitted_ms"] = T + 11_100
    row["events"].pop()
    if label == "none":
        row["events"][-1]["body"]["value"]["admitted"] = False
    result = check(cases[label], row)
    assert result["tail"] == "not_required" and result["tail_ok"]
    assert result["clock_ok"] and result["age_turn_ms"] == 10_100
    assert result["age_receipt_ms"] is result["tail_us"] is None


@pytest.mark.parametrize("label", ["ask_scene", "ask_climate"])
@pytest.mark.parametrize("age", [9999, 10000])
def test_expiry_counts_from_activation_and_not_from_audio_start(cases, label, age):
    row = _row(cases[label])
    row["events"].pop()
    row["events"][-1]["body"]["emitted_ms"] = T + 1000 + age
    result = check(cases[label], row)
    assert result["tail"] == "quiet" and result["tail_ok"]
    assert result["age_turn_ms"] == age and result["age_receipt_ms"] is None
    assert result["clock_ok"] == (age < 10000)
    assert result["reasons"] == ([] if age < 10000 else ["turn_expired"])
    del row["events"][3:6]
    result = check(cases[label], row)
    assert not result["tail_ok"] and result["tail"] == "missing"


@pytest.mark.parametrize("age", [9999, 10000])
def test_latest_receipt_not_iteration_order(action, age):
    case, row = action
    row["events"].pop()
    row["history"]["roots"].insert(0, dict(request_id="voice-b", at=T + 1000 + age))
    row["history"]["receipts"] *= 2
    result = check(case, row)
    assert result["age_turn_ms"] == 3900 and result["age_receipt_ms"] == age
    assert result["clock_ok"] == (age < 10000)
    assert result["reasons"] == ([] if age < 10000 else ["receipt_expired"])


@pytest.mark.parametrize("elapsed", [0, 2_500_001, 2_600_000, 2_600_001])
def test_rpc_duration_not_hidden_endpoint_deadline(action, elapsed):
    case, row = action
    events = row["events"]
    events[4]["us"] = events[3]["us"]
    events[5]["us"] = events[3]["us"] + elapsed
    result = check(case, row)
    assert result["tail_us"] == elapsed
    assert result["tail_ok"] == (elapsed <= 2_600_000)
    assert result["tail"] == ("quiet" if result["tail_ok"] else "expired")


@pytest.mark.parametrize(
    "state,error,expected",
    [
        (0, None, "unknown"),
        (2, None, "continued"),
        (None, 14, "error"),
        (None, 4, "expired"),
    ],
)
def test_negative_answers_remain_observed(action, state, error, expected):
    case, row = action
    row["events"][5]["body"].update(state=state, error=error)
    row["events"][-2]["body"]["value"]["admitted"] = False
    row["history"] = dict(roots=[], receipts=[])
    result = check(case, row)
    assert not result["tail_ok"] and result["tail"] == expected
    assert "tail_" + expected in result["reasons"] and "no_receipt" in result["reasons"]
    assert not result["clock_ok"] and result["age_receipt_ms"] is None


@pytest.mark.parametrize("field", ["captured_ms", "bound_ms"])
def test_preserved_sentinel_is_missing_not_forged(action, field):
    case, row = action
    pub = row["events"][2]["body"]
    pub[field] = pub["test_" + field] = 0
    result = check(case, row)
    assert result["reasons"] == ["missing_" + field]
    assert not result["clock_ok"]
    if field == "captured_ms":
        assert result["age_turn_ms"] is result["age_receipt_ms"] is None
    else:
        assert result["age_turn_ms"] == 3900


@pytest.mark.parametrize(
    "field", ["captured_ms", "bound_ms", "test_captured_ms", "test_bound_ms"]
)
@pytest.mark.parametrize("value", [0, True, 101, -1, 2**64])
def test_invalid_translation_fails_closed(action, field, value):
    case, row = action
    row["events"][2]["body"][field] = value
    with pytest.raises(Invalid, match="^fj_clock_translation$"):
        check(case, row)


def test_valid_shift_cannot_rescue_reversed_bounds(action):
    case, row = action
    pub = row["events"][2]["body"]
    pub.update(
        bound_ms=pub["captured_ms"] + 1, test_bound_ms=pub["test_captured_ms"] + 1
    )
    with pytest.raises(Invalid, match="^fj_clock_bound$"):
        check(case, row)


@pytest.mark.parametrize(
    "field,value", [("epoch", 1), ("id", "another"), ("room", "hall"), ("start", 4)]
)
def test_tail_requires_its_own_publication_and_index(action, field, value):
    case, row = action
    row["events"][5 if field == "start" else 3]["body"][field] = value
    result = check(case, row)
    assert result["tail"] == "unbound" and result["tail_us"] is None
    assert not result["tail_ok"] and result["clock_ok"]


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "duplicate_end",
        "missing_end",
        "missing_start",
        "after_turn",
        "no_rpc_clock",
    ],
)
def test_incomplete_extra_and_out_of_sequence_tail(action, mutation):
    case, row = action
    events = row["events"]
    if mutation == "duplicate":
        events.insert(3, events[3])
        events[6]["body"]["start"] = 4
    elif mutation == "duplicate_end":
        events.insert(5, events[5])
    elif mutation == "missing_end":
        del events[5]
    elif mutation == "missing_start":
        del events[3]
    elif mutation == "after_turn":
        events[5]["us"] = events[-2]["us"]
        events.insert(-1, events.pop(5))
    else:
        events[3]["us"] = None
    result = check(case, row)
    assert result["tail"] == (
        "incomplete" if mutation in ("missing_end", "no_rpc_clock") else "unbound"
    )
    assert not result["tail_ok"] and result["tail_us"] is None


@pytest.mark.parametrize(
    "field,value", [("room", "living"), ("id", "retry"), ("kind", KINDS[4])]
)
def test_a_later_matching_turn_cannot_repair_the_first(action, field, value):
    case, row = action
    turn = row["events"][-2]
    row["events"].insert(
        -2, _live("turn", turn["us"], T + 4800, kind=KINDS[1], admitted=False)
    )
    first = row["events"][-3]["body"]
    (first["value"] if field == "kind" else first)[field] = value
    result = check(case, row)
    assert not result["clock_ok"] and "turn_unbound" in result["reasons"]
    assert "multiple_commands" in result["reasons"]
    assert not result["tail_ok"] and result["age_turn_ms"] is None


def test_absent_commands_and_missing_admission_are_not_malformed(action):
    case, row = action
    row["history"] = dict(roots=[], receipts=[])
    row["events"][3:] = [_live("turn", 2_000_000, T + 1900, status="failed")]
    result = check(case, row)
    assert not result["clock_ok"] and "no_turn" in result["reasons"]
    row["events"][2:] = [_event("publication", 2_000_000, dict(kind=3))]
    result = check(case, row)
    assert not result["clock_ok"] and "no_command" in result["reasons"]
    assert result["age_turn_ms"] is result["age_receipt_ms"] is None
    assert result["session_ok"] and result["tail"] == "missing"


@pytest.mark.parametrize(
    "mode", ["late", "nonambient", "missing", "repeated", "audio_error"]
)
def test_single_initial_ambient_subscription(action, mode):
    case, row = action
    events = row["events"]
    if mode == "missing":
        del events[0]
        events[4]["body"]["start"] -= 1
    elif mode == "late":
        events[0]["us"] = 0
    elif mode == "nonambient":
        events[0]["body"] = False
    elif mode == "repeated":
        events.append(_event("subscribe", 13_000_000, True))
    else:
        events.append(_event("audio_error", 13_000_000, 14))
    result = check(case, row)
    assert not result["session_ok"] and result["clock_ok"] and result["tail_ok"]
    assert result["reasons"] == [
        "audio_error" if mode == "audio_error" else "subscription"
    ]


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("subscribers_at_start", 2, "subscribers_at_start"),
        ("subscribers_at_stop", 0, "subscribers_at_stop"),
        ("consent_continuous", False, "consent_changed"),
        ("drain_timeout", True, "drain_timeout"),
        ("eof_timeout", True, "eof_timeout"),
    ],
)
def test_both_edges_and_both_timeouts(action, key, value, reason):
    case, row = action
    (row if key in row else row["audio"])[key] = value
    result = check(case, row)
    assert not result["session_ok"] and result["reasons"] == [reason]


@pytest.mark.parametrize(
    "last_us,ok", [(14_000_999, True), (14_001_000, False), (None, False)]
)
def test_event_envelope_does_not_round_away_full_missing_ms(action, last_us, ok):
    case, row = action
    row["events"][-1]["us"] = last_us
    result = check(case, row)
    assert result["session_ok"] is result["clock_ok"] is ok
    assert result["tail_us"] == 1_800_219 and result["age_turn_ms"] == 3900
    if not ok:
        assert result["reasons"] == [
            "unclocked_event" if last_us is None else "trace_outside_run"
        ]


@pytest.mark.parametrize("which", ["wake", "turn", "tts"])
def test_live_event_civil_time_outside_run_fails_even_at_valid_reception(action, which):
    case, row = action
    event = next(e for e in row["events"] if e["event"] == which)
    event["body"]["emitted_ms"] = row["end_ms"] + 1
    result = check(case, row)
    assert not result["session_ok"] and not result["clock_ok"]
    assert "event_outside_run" in result["reasons"]


@pytest.mark.parametrize(
    "time,code",
    [
        (T + 4800, "receipt_before_turn"),
        (T - 1, "receipt_outside_run"),
        (T + 14_001, "receipt_outside_run"),
    ],
)
def test_impossible_receipt_time_not_repaired_by_a_later_valid_receipt(
    action, time, code
):
    case, row = action
    row["history"]["roots"].append(dict(request_id="voice-c", at=time))
    row["history"]["receipts"] *= 2
    result = check(case, row)
    assert not result["clock_ok"] and code in result["reasons"]


def test_future_capture_and_pre_run_source_are_both_unproved(action):
    case, row = action
    pub = row["events"][2]["body"]
    pub.update(
        test_captured_ms=T + 5800,
        captured_ms=T + 5800 - row["offset_ms"],
        test_bound_ms=T - 1,
        bound_ms=T - 1 - row["offset_ms"],
    )
    result = check(case, row)
    assert result["age_turn_ms"] is result["age_receipt_ms"] is None
    assert not result["clock_ok"]
    assert result["reasons"] == [
        "receipt_before_capture",
        "source_outside_run",
        "turn_before_capture",
    ]


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("stale_voice_stream", "stale_voice_stream"),
        ("speech_tail_expired", "tail_expired"),
    ],
)
def test_an_explicit_veto_after_quiet_survives_the_observable_time_bound(
    cases, reason, expected
):
    case = cases["ask_scene"]
    row = _row(case)
    row["events"][-2]["body"]["value"].update(reason=reason, admitted=False)
    result = check(case, row)
    assert result["clock_ok"] and result["reasons"] == [expected]
    assert not (result["session_ok"] and result["tail_ok"])


def test_an_unreceipted_attempt_on_a_control_is_not_exempt(cases):
    case = cases["none"]
    row = _row(case)
    row["house"] = dict(posts=[dict(path="mock")])
    result = check(case, row)
    assert not result["tail_ok"] and result["tail"] == "missing"
    assert not result["clock_ok"] and "no_receipt" in result["reasons"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(offset_ms=False),
        lambda r: r.update(offset_ms=2**63),
        lambda r: r.update(consent_continuous=1),
        lambda r: r["audio"].update(subscribers_at_start=True),
        lambda r: r["events"][0].update(body=1),
        lambda r: r["events"][1].update(us=1.0),
        lambda r: r["events"][2].update(us=1_499_999),
        lambda r: r["events"][2]["body"].update(capture_epoch=False),
        lambda r: r["events"][3]["body"].update(epoch=False),
        lambda r: r["events"][5]["body"].update(state=True),
        lambda r: r["events"][5]["body"].update(state=3),
        lambda r: r["events"][5]["body"].update(state=None),
        lambda r: r["events"][5]["body"].update(error=4),
        lambda r: r["events"][5]["body"].update(state=None, error=0),
        lambda r: r["events"][5]["body"].update(start=3.0),
        lambda r: r["events"][5]["body"].update(private_note=ID),
        lambda r: r["history"]["roots"][0].update(at=True),
        lambda r: r["case"].update(id=ID),
    ],
)
def test_inconsistent_wire_rejected_without_echo(action, mutation):
    case, row = action
    mutation(row)
    with pytest.raises(Invalid) as error:
        check(case, row)
    assert ID not in str(error.value)


def test_publication_retry_never_replaces_first_evidence(action):
    case, row = action
    events = row["events"]
    first = dict(
        events[2]["body"], id="first-without-clock", captured_ms=0, test_captured_ms=0
    )
    events.insert(2, _event("publication", 1_700_000, first))
    events[6]["body"]["start"] = 4  # valid RPC for the retry only
    result = check(case, row)
    assert not result["clock_ok"] and not result["tail_ok"]
    assert (
        result["age_turn_ms"] is result["age_receipt_ms"] is result["tail_us"] is None
    )
    assert result["reasons"] == [
        "missing_captured_ms",
        "multiple_commands",
        "tail_unbound",
        "turn_unbound",
    ]
