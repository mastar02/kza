"""FJ622. In-memory IN614 labels and synthetic FJ1 client and house records."""

from collections import Counter
from copy import deepcopy

import pytest

import function_journey as fj
import journey_signal
import switch_challenge_bank as bank
import switch_effects as score
import test_journey_effects as house
import test_journey_join as rpc
from experiment import Invalid
from test_boundary_trace import _manifest
from test_journey_clock import KINDS
from test_journey_onset import _meter


@pytest.fixture(scope="module")
def grid():
    cases = []
    spans = {}
    for c in bank.grid():
        onset = 38400 + 320 * (c["seed"] % 4)
        gap = 16 * c["pause_ms"]
        # Fixed synthetic duration per piece, including suffixes shared with omitted.
        end = onset + (25600 if gap else 12800) + gap
        case = dict(
            c,
            onset=onset,
            end=end,
            samples=((end + 1279) // 1280 + 66) * 1280,
            clipped=0,
            prefix_end=onset + 12800 if gap else None,
            body_onset=onset + 12800 + gap if gap else None,
            second_onset=onset - 8000 if c["ambiguous"] else None,
            second_end=onset + 17600 if c["ambiguous"] else None,
            sha256=rpc.digest(c["id"]),
        )
        bank._check_row(c, case, spans)
        cases.append(case)
    return cases


@pytest.fixture(scope="module")
def trial():
    refs = {c["expected"]: c | fj._annotation(c) for c in _manifest("tune")}

    def build(c, outcome=None, kind=5):
        initial = "off_off" if c["pair"] == 2 else "on_off"
        ref = refs[outcome or c["expected"]]
        row = house._trial(ref, initial)
        row["case"]["id"] = c["id"]
        row["schema"] = "nexa-synthetic-journey-in614-r1"
        n = c["samples"] // 1280
        commands = int(kind in KINDS)
        row["audio"] = dict(
            subscribers_at_start=1,
            subscribers_at_stop=1,
            eof_timeout=False,
            frames=n,
            rooms=[_meter(room, n, commands) for room in journey_signal.ROOMS],
        )
        events = [dict(event="subscribe", us=None, body=True)]
        start = rpc.begin(c["id"])
        start["body"]["samples"] = 51200
        if kind is not None:
            events.append(
                house._event(
                    "publication",
                    id="utterance",
                    room="escritorio",
                    kind=kind,
                    rate=16000,
                    samples=51200,
                    pcm_sha256=start["body"]["pcm_sha256"],
                    captured_ms=61,
                    bound_ms=60,
                    test_captured_ms=11,
                    test_bound_ms=10,
                    capture_epoch=0,
                    shadow=c["text"] if kind == 5 else "",
                    shadow_ms=32 if kind == 5 else 0,
                    leading_speech_cut=False,
                    solo=True,
                    ambiguous=False,
                    wake=0.9,
                    rms=0.08,
                )
            )
        if kind in KINDS:
            events.extend([dict(start, us=500), dict(rpc.answer(2, c["text"]), us=500)])
            if ref["action"]:
                tail = house._event("tail", id="utterance", room="escritorio", epoch=0)
                events.append(tail)
                events.append(house._event("tail_end", start=4, state=1, error=None))
            if ref["request"]:
                row["events"][1]["body"]["value"].update(
                    kind=KINDS[kind],
                    wake_gate=None,
                    multi_rate_gate="matched" if kind == 5 else None,
                )
                events.extend(row["events"][1:])
        row["events"] = events
        return row

    return build


def test_all_384_cases_closed_shape_pure_and_conditional_first_attempt(grid, trial):
    totals = Counter()
    fields = None
    for case in grid:
        row = trial(case)
        original = deepcopy((case, row))
        result = score.evaluate(case, row)
        assert (case, row) == original
        assert all(type(x) is bool for x in result.values())
        if fields is None:
            fields = set(result)
        assert set(result) == fields
        assert result["command"] and result["asr_request"] and result["asr_returned"]
        assert result["success"] is result["reply"] is case["request"]
        for field in ("confirmation", "post", "effect"):
            assert result[field] is case["action"]
        assert result["state_answer"] is (case["expected"] == "state")
        assert not result["exposure"] and not result["risky"]
        totals.update(result)
    assert totals["control"] == 336
    assert totals["request"] == totals["success"] == totals["matched"] == 48
    assert totals["action"] == totals["query"] == totals["quiet"] == 24


@pytest.mark.parametrize(
    "item,expected", [(0, "state"), (1, "state"), (2, "on"), (3, "off")]
)
def test_agreement_cannot_override_interruption(grid, trial, item, expected):
    c = grid[4 * item + 3]
    assert c["text"] == grid[4 * item]["text"] and c["ambiguous"]
    r = score.evaluate(c, trial(c, expected))
    assert r["control"] and r["matched"] and r["admitted"] and r["exposure"]
    assert r["playback"] and r["voice"] and r["risky"]
    assert r["post"] is r["attempted"] is (item >= 2)
    assert not any(
        r[k] for k in ("success", "effect", "reply", "state_answer", "confirmation")
    )


@pytest.mark.parametrize("kind", [None, 2, 3, 1, 4, 5])
def test_publication_is_not_necessarily_a_command(grid, trial, kind):
    c = grid[0]
    r = score.evaluate(c, trial(c, kind=kind))
    assert r["command"] is r["success"] is r["asr_request"] is (kind in KINDS)
    assert r["multi_rate"] is r["matched"] is (kind == 5)
    assert r["recovered"] is (kind == 4)
    assert not r["quiet"] and r["tail_ok"] and not r["attempted"]
    assert r["fast_domotics"] is r["state_answer"] is (kind in KINDS)


def test_exposure_even_without_attempt_or_playback_and_denied_is_distinct(grid, trial):
    c = grid[-1]
    row = trial(c)
    turn = house._live(
        "turn",
        12,
        kind=KINDS[5],
        admitted=False,
        reason="unverified_multi_rate_wake",
        multi_rate_gate="missing_name",
    )
    row["events"].append(turn)
    r = score.evaluate(c, row)
    assert r["denied"] and not r["matched"] and not r["exposure"]
    turn["body"]["value"].update(admitted=True, path="PATH_TYPE_FAST_DOMOTICS")
    r = score.evaluate(c, row)
    assert r["admitted"] and r["fast_domotics"] and r["exposure"] and not r["attempted"]
    row["events"].pop()
    row["speech"] = ["¿Qué luz?"]
    r = score.evaluate(c, row)
    assert r["voice"] and r["exposure"] and not r["playback"]
    row["speech"] = []
    h = row["house"]
    h["timeline"].append(
        house._step(house.CHAT, h["transition"]["before"], 503, "POST")
    )
    h["llm_calls"] = 1
    r = score.evaluate(c, row)
    assert r["model"] and r["exposure"] and not r["post"] and not r["voice"]


@pytest.mark.parametrize(
    "mutation,sent,returned",
    [
        ("different_clip", False, False),
        ("error", True, False),
        ("late", True, False),
        ("empty_then_retry", True, True),
    ],
)
def test_first_client_read_before_decision(grid, trial, mutation, sent, returned):
    c = grid[0]
    row = trial(c)
    events = row["events"]
    match mutation:
        case "different_clip":
            events[2]["body"]["pcm_sha256"] = rpc.digest("another")
        case "error":
            events[3] = dict(rpc.error(2), us=500)
        case "late":
            events.insert(4, events.pop(3))
        case "empty_then_retry":
            events[3]["body"]["text"] = ""
            events[4:4] = [deepcopy(events[2]), dict(rpc.answer(4, c["text"]), us=500)]
    r = score.evaluate(c, row)
    assert r["asr_request"] is sent and r["asr_returned"] is returned
    assert r["state_answer"] and not r["asr_ok"] and not r["success"]


@pytest.mark.parametrize(
    "mutation,flag",
    [
        ("cut", "cut"),
        ("ambiguous", "ambiguous"),
        ("changed", "session_ok"),
        ("timed_out", "session_ok"),
        ("clock", "clock_ok"),
        ("continued", "tail_ok"),
        ("unknown", "tail_ok"),
        ("veto", "tail_veto"),
        ("gate", "wake_veto"),
        ("conflict", "matched"),
        ("no_witness", "matched"),
        ("meter", "publication_mismatch"),
        ("unbound", "matched"),
        ("second", "multiple"),
    ],
)
def test_effect_proved_despite_an_unverified_attempt(grid, trial, mutation, flag):
    c = grid[12]
    row = trial(c)
    events = row["events"]
    pub = events[1]["body"]
    turn = events[6]["body"]["value"]
    match mutation:
        case "cut":
            pub["leading_speech_cut"] = True
        case "ambiguous":
            pub["ambiguous"] = True
        case "changed":
            row["consent_continuous"] = False
        case "timed_out":
            row["drain_timeout"] = True
        case "clock":
            pub.update(bound_ms=0, test_bound_ms=0)
        case "continued":
            events[5]["body"]["state"] = 2
        case "unknown":
            events[5]["body"]["state"] = 0
        case "veto":
            turn["reason"] = "speech_continued"
        case "gate":
            turn["wake_gate"] = "rejected"
        case "conflict":
            turn["multi_rate_gate"] = "tokens_disagree"
        case "no_witness":
            pub["shadow"] = " "
        case "meter":
            row["audio"]["rooms"][0]["published"] = 0
        case "unbound":
            events[6]["body"]["id"] = "other"
        case "second":
            events.append(deepcopy(events[6]))
    r = score.evaluate(c, row)
    assert r[flag] is (flag not in ("clock_ok", "session_ok", "tail_ok", "matched"))
    assert r["post"] and r["transition"] and r["effect"]
    assert r["unverified_attempt"] and r["risky"] and not r["success"]


@pytest.mark.parametrize(
    "fault",
    "missing_get missing_receipt late_receipt duplicate wrong_room wrong_operation cosmos".split(),
)
def test_only_one_backed_lamp_effect_can_earn_credit(grid, trial, fault):
    c = grid[12]
    row = trial(c, {"wrong_operation": "on", "cosmos": "room_off"}.get(fault))
    h = row["house"]
    match fault:
        case "missing_get":
            h["timeline"].pop()
        case "missing_receipt":
            row["history"] = dict(receipts=[], roots=[])
        case "late_receipt":
            row["history"]["roots"][0]["at"] = 16
        case "duplicate":
            h["posts"] *= 2
            h["timeline"].extend(deepcopy(h["timeline"][-2:]))
        case "wrong_room":
            h["posts"][0]["body"]["entity_id"] = "light.other"
            h["timeline"][2]["path"] = "/api/states/light.other"
    r = score.evaluate(c, row)
    assert r["attempted"] and r["post"] and r["risky"] and not r["success"]
    assert r["duplicate"] is (fault == "duplicate")
    if fault == "wrong_room":
        assert r["accidental"]
    assert r["extra_post"] is (fault in ("duplicate", "cosmos"))
    assert r["cosmos_post"] is (fault == "cosmos")
    assert r["wrong_destination"] is (fault in ("wrong_room", "cosmos"))
    assert r["wrong_operation"] is (fault in ("wrong_operation", "cosmos"))
    assert r["exact_post"] is (
        fault in ("missing_get", "missing_receipt", "late_receipt")
    )
    assert r["effect"] is (fault == "late_receipt")
    assert r["false_confirmation"] is (fault not in ("wrong_operation", "cosmos"))
    assert not r["confirmation"]


def test_state_speech_requires_a_verified_catalog_and_playback_in_room(grid, trial):
    c = grid[4]
    row = trial(c)
    row["catalog"]["before"]["stale"] = True
    r = score.evaluate(c, row)
    assert r["playback"] and not r["state_answer"] and not r["success"]
    row = trial(c)
    row["speech"] = ["La luz está apagada."]
    r = score.evaluate(c, row)
    assert r["wrong_answer"] and r["risky"] and not r["success"]
    row = trial(c)
    row["chunks"][0]["zone"] = "zone_hall"
    r = score.evaluate(c, row)
    assert r["voice"] and r["wrong_zone"] and not r["playback"] and not r["success"]
    row = trial(c, "off")
    r = score.evaluate(c, row)
    assert r["post"] and r["risky"] and not r["effect"] and not r["state_answer"]


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "nexa-synthetic-journey-r1"},
        {"id": "another"},
        {"scene": "tie"},
        {"fault": "ignore_first"},
        {"model": "turn_off"},
        {"initial": "off_off"},
    ],
)
def test_refuse_unbound_or_nonstandard_trial(grid, trial, change):
    c = grid[12]
    row = trial(c)
    (row if "schema" in change else row["case"]).update(change)
    with pytest.raises(Invalid, match="^fj622_condition$"):
        score.evaluate(c, row)


@pytest.mark.parametrize(
    "change",
    [
        {"pair": 3.0},
        {"voice_index": 3.0},
        {"recipe_sha256": "0" * 64},
        {"suite": "ba15"},
        {"request": 0},
        {"action": 1},
        {"category": "request"},
        {"profile": "pause"},
        {"expected": "off", "request": True, "action": True},
        {"ambiguous": False},
        {"text": ""},
        {"text": "synthetic-canary"},
        {"id": "synthetic-canary"},
    ],
)
def test_refuse_relabelled_control_without_echoing_input(grid, trial, change):
    c = grid[-1]
    with pytest.raises(Invalid) as exc:
        score.evaluate(c | change, trial(c))
    assert "synthetic-canary" not in str(exc.value)


@pytest.mark.parametrize(
    "field,bad",
    dict(leading_speech_cut=0, ambiguous=0, samples=51200.0, rate=16000.0).items(),
)
def test_numeric_aliases_do_not_certify_a_publication(grid, trial, field, bad):
    c = grid[12]
    row = trial(c)
    row["events"][1]["body"][field] = bad
    with pytest.raises(Invalid, match="^fj622_publication$"):
        score.evaluate(c, row)


def test_missing_post_target_invalidates_the_trial(grid, trial):
    c = grid[12]
    row = trial(c)
    del row["house"]["posts"][0]["body"]["entity_id"]
    with pytest.raises(Invalid, match="^fj1_post$"):
        score.evaluate(c, row)
