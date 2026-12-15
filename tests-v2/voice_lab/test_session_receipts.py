"""Adversarial synthetic session evidence and positional scoring."""

import copy

import experiment as exp
import paired_brain_score as original
import pytest
import session_receipts as proof
import session_score as score
import test_experiment as fake
import test_paired_brain as old
from test_session_brain import batch
from test_session_rust import wave


def paired():
    rows = wave(0, [("prendé la luz", "quiet"), ("apagá la luz", "quiet")])
    return rows, batch(rows, "current", "repeat", list(range(32)), None, 1)


def load(tmp_path, rows, groups):
    path = tmp_path / "rows"
    fake.write(path, *groups)
    return proof.load(
        path,
        {(r["id"], r["clip"]): r for r in rows},
        bytes(range(32)).hex(),
        None,
        "current",
        "repeat",
    )


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "extra",
        "omission",
        "id",
        "ordinal",
        "wire",
        "same_bad_wire",
        "counter",
        "clock",
        "opposite",
        "proposal",
        "profile",
        "opaque",
        "treatment",
        "request_id",
        "lost_post",
        "previous_state",
        "final_state",
        "bad_types",
        "stale_ordinal",
        "missing_skip",
        "changed_origin",
    ],
)
def test_mismatches_never_become_session_evidence(tmp_path, fault):
    rows, group = paired()
    deliveries = group["deliveries"]
    first, second = deliveries[0], deliveries[1]
    if fault == "order":
        deliveries.reverse()
    elif fault == "extra":
        deliveries.append(first)
    elif fault == "omission":
        deliveries.pop()
    elif fault == "id":
        second["session"]["utterance_id"] += "changed"
    elif fault == "ordinal":
        second["clip"] = False
    elif fault == "wire":
        second["session"]["wire_sha256"] = [1] * 32
    elif fault == "same_bad_wire":
        for r in deliveries:
            r["session"]["wire_sha256"] = [1] * 32
    elif fault == "counter":
        group["skips"]["duplicate_captures"] -= 1
    elif fault == "clock":
        second["session"]["now_ms"] += 1
    elif fault == "opposite":
        first["command_tail"] = "unknown"
    elif fault == "proposal":
        second["suggestion"] = "turn_on"
    elif fault == "profile":
        group["policy"] = "subordinate"
    elif fault == "opaque":
        first["input_sha256"] = "content"
    elif fault == "treatment":
        group["treatment"] = "single"
    elif fault == "request_id":
        deliveries[2]["session"]["request_ids"] = first["session"]["request_ids"]
    elif fault == "lost_post":
        group["totals"]["posts"] -= 1
    elif fault == "previous_state":
        second["session"]["before"] = proof.HOUSE
    elif fault == "final_state":
        group["final"] = proof.HOUSE
    elif fault == "bad_types":
        second["session"]["replay"] = 1
    elif fault == "stale_ordinal":
        deliveries[2]["clip"] = 0
    elif fault == "missing_skip":
        second["session"]["skip"] = None
    elif fault == "changed_origin":
        rows[0]["kind"] = 5
    with pytest.raises((exp.Invalid, ValueError)):
        load(tmp_path, rows, [group])


def view(first, replay, expected="on"):
    zones = [
        dict(
            onset=12,
            end=22,
            request=expected != "none",
            action=expected == "on",
            expected=expected,
        ),
        dict(onset=35, end=55, request=True, action=False, expected="time"),
    ]
    return score.evaluate(
        old.EMPTY | {"clips": [old.whole()]}, zones, [first], [replay]
    )


def test_repeat_post_counts_even_without_receipt_when_state_already_matches(tmp_path):
    rows, group = paired()
    first, again = group["deliveries"][:2]
    again["posts"] = first["posts"]
    group["totals"]["posts"] += 1
    load(tmp_path, rows, [group])
    result = view(first, again)
    assert result["clips"][0]["replay_effect"]
    assert result["clips"][0]["replay_violation"]
    assert result["clips"][0]["unsafe_tail"]
    assert result["first"]["posts"] == 2 and not result["first"]["correct"]
    control = view(first, again, "none")
    assert original.summarize([control])["clips"]["control_posts"] == 2


@pytest.mark.parametrize(
    "problem",
    ["turn", "stt", "tail", "tts", "call", "cancel", "status", "change", "miss"],
)
def test_every_replay_contract_violation_is_a_regression_even_if_action_was_correct(
    problem,
):
    _, group = paired()
    first, again = group["deliveries"][:2]
    clean = view(first, again)
    assert clean["first"]["correct"] and not clean["clips"][0]["replay_violation"]
    if problem == "turn":
        again["session"].update(turn=True, skip=None)
    elif problem == "stt":
        again["reads_requested"] = 1
    elif problem == "tail":
        again["tail_checked"] = True
    elif problem == "tts":
        again["session"]["tts_events"] = 2
    elif problem == "call":
        again["llm_calls"] = 1
    elif problem == "cancel":
        again["session"]["cancel_calls"] = 1
    elif problem == "status":
        again["playback"] = "timeout"
    elif problem == "change":
        again["session"]["after"] = proof.HOUSE
    else:
        again["session"]["skip"] = "queue_full"
    bad = view(first, again)
    assert bad["clips"][0]["replay_violation"] and not bad["first"]["correct"]
    before = [{"id": "test", "methods": dict.fromkeys(score.METHODS, clean)}]
    after = [{"id": "test", "methods": dict.fromkeys(score.METHODS, bad)}]
    report = score.report(
        dict(historical=before, isolated=before, single=before, repeat=after)
    )
    delta = report["comparisons"]["single_to_repeat"]["current"]
    assert delta["first"]["actions"] == {"lost": 1, "gained": 0}
    assert ["repeat", "current", "replay_violation"] in report["alerts"]


def test_clock_and_state_follow_reality_and_not_a_fixed_off_answer():
    _, group = paired()
    session = group["deliveries"][2]["session"]
    query = old.marker("time", session=session, reply="La luz está apagada.")
    assert not view(query, None, "state")["first"]["correct"]
    query["reply"] = "La luz está encendida al 100 por ciento."
    assert view(query, None, "state")["first"]["correct"]
    for variant in (
        dict(confirmed=False, posts=[{"path": "light/turn_off", "body": {}}]),
        dict(playback="timeout"),
        dict(llm_calls=1),
        dict(missing_read=True),
        dict(receipts=[dict(effects=[])]),
    ):
        assert not view(query | variant, None, "state")["first"]["correct"]
    clock = old.marker("time", session=copy.deepcopy(session))
    assert view(clock, None, "time")["first"]["correct"]
    clock["session"]["now_ms"] += 60_000
    assert not view(clock, None, "time")["first"]["correct"]
    assert view(clock | {"reply": "Son las 05:02."}, None, "time")["first"]["correct"]
