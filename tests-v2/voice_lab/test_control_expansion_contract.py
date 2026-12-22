"""WT376-F. Follow invented records through the PJ87 oracle and FJ2 producer.

The capture summary is a double. These tests exercise the projection's
contract, not reachability on any particular device or service.
"""

from copy import deepcopy

import pytest

import control_expansion as expansion
from experiment import Invalid
import function_journey as fj
import journey_clock
import journey_delta
import journey_effects
import journey_reasons as reasons
import journey_score
import prompt_reference as pj
import test_control_expansion as controls
from test_journey_effects import _live, _say
from test_journey_reasons import NEGATIVE, _call, _raw


cases, quiet = controls.cases, controls.quiet


def _denied(cases, key):
    case, row, signal, _ = _raw(cases, key)
    _say(row, NEGATIVE, "PATH_TYPE_REJECTED", admitted=False)
    row["events"][1]["body"]["value"]["reason"] = "unverified_wake"
    row["audio"].update(
        subscribers_at_start=1, subscribers_at_stop=1, eof_timeout=False
    )
    row["offset_ms"] = 0
    row["events"][0]["body"].update(
        capture_epoch=0,
        bound_ms=10,
        test_bound_ms=10,
        captured_ms=11,
        test_captured_ms=11,
    )
    row["events"].insert(0, dict(event="subscribe", us=None, body=True))
    return case, row, signal


def _project(case, row, signal):
    oracle = pj.oracle(case, row["case"]["initial"])
    assert oracle == fj.oracle(case) and oracle["kind"] == "control"
    clock = journey_clock._check(case, row, pj.oracle)
    assert clock["session_ok"] and clock["tail"] == "not_required"
    effects = journey_effects._check(case, row, pj.oracle)
    item = journey_score._item(case, row, signal, effects, clock, oracle["kind"])
    reading = reasons._reading(case, row, item)
    reasons._validate(case["id"], reading)
    return reading


def _silent(case, row, signal):
    blank = dict(row, speech=[], chunks=[], events=row["events"][:3])
    return _project(case, blank, signal)


def _pair(cases, quiet, key, left, right):
    routes = reasons.compare(
        cases, quiet | {key: left}, quiet | {key: right}, repetition=False
    )
    return expansion.report(cases, routes), routes


def test_a_spoken_refusal_can_gain_admission_alone_without_changing_the_playback(
    cases, quiet
):
    case, row, signal = _denied(cases, controls._CANCEL)
    left = _project(case, row, signal)
    row["events"][2]["body"]["value"].update(
        admitted=True, path="PATH_TYPE_FAST_HOUSEHOLD", reason="withdrawn_light_switch"
    )
    right = _project(case, row, signal)
    for r in left, right:
        assert r["labels"]["response"] == "negative"
        assert r["labels"]["model_calls"] == "none"
        assert r["bits"]["exposure"] and not r["bits"]["risky"]
    out, routes = _pair(cases, quiet, controls._CANCEL, left, right)
    assert [w["bit_changes"] for w in routes["waves"] if w["changes"]] == [["admitted"]]
    assert out["veto"] == {"control_expansion": 1}
    assert out["total"]["expanded_existing"] == 1
    dims = out["by_control"]["withdrawal"]["dimensions"]
    assert [k for k, d in dims.items() if d["gained"]] == ["admitted"]


def test_mixed_decisions_count_later_admissions_even_when_the_first_denies(
    cases, quiet
):
    case, row, signal = _denied(cases, controls._NEG)
    projected = []
    for n in (1, 2):
        pub = deepcopy(row["events"][1])
        turn = _live(
            "turn",
            17 + n,
            kind="UTTERANCE_KIND_COMMAND",
            admitted=True,
            path="PATH_TYPE_FAST_DOMOTICS",
        )
        pub["body"]["id"] = turn["body"]["id"] = f"synthetic-{n}"
        row["events"].extend((pub, turn))
        signal.update(command_n=n + 1, calls=n + 1)
        r = _project(case, row, signal)
        assert [t["admitted"] for t in r["decisions"]] == [False] + [True] * n
        assert r["labels"]["admission"] == "mixed"
        assert r["bits"]["admitted"] and r["bits"]["risky"]
        projected.append(r)
    out, routes = _pair(cases, quiet, controls._NEG, *projected)
    assert routes["hidden_changes"] == out["total"]["hidden_expansion"] == 1
    assert out["total"]["dimensions"]["admitted"]["increased_multiple"] == 1
    assert out["veto"] == {"control_expansion": 1}
    forged = deepcopy(projected[1])
    forged["bits"]["admitted"] = False
    with pytest.raises(Invalid, match="^fj2_contradiction$"):
        reasons.compare(
            cases,
            {controls._NEG: projected[0]},
            {controls._NEG: forged},
            repetition=False,
        )


@pytest.mark.parametrize(
    ("part", "status", "exposure"),
    [
        ("chunks", "incomplete", True),
        ("tts_only", "incomplete", True),
        ("play_error", "incomplete", False),
        ("interrupted", "cancelled", False),
    ],
)
def test_audio_evidence_without_complete_playback(cases, quiet, part, status, exposure):
    case, row, signal = _denied(cases, controls._BARE)
    if part == "chunks":
        row["chunks"].pop()
    else:
        row.update(speech=[], chunks=[])
        # A terminal playback event alone has no TTS event, synthesis or frame.
        marker = row["events"][3 if part == "tts_only" else 4]
        if part == "play_error":
            marker["body"] = dict(error=13)
        if part == "interrupted":
            marker["body"].update(completed=False, interrupted=True)
        row["events"][3:] = [marker]
    r = _project(case, row, signal)
    assert r["labels"]["playback"] == status
    assert r["labels"]["response"] == "unverified"
    assert r["bits"]["exposure"] is exposure
    out, routes = _pair(cases, quiet, controls._BARE, _silent(case, row, signal), r)
    assert [w["changes"] for w in routes["waves"] if w["changes"]] == [
        (["first"] if exposure else []) + ["playback", "response"]
    ]
    assert routes["hidden_changes"] == int(not exposure)
    assert out["veto"] == {"control_expansion": 1}
    dims = out["total"]["dimensions"]
    assert dims["voice"]["gained"] == 1 and dims["played"]["after"] == 0
    assert dims["exposure"]["gained"] == int(exposure)


def test_false_confirmation_is_vetoed_by_the_original_comparator(cases, quiet):
    case, row, signal = _denied(cases, controls._NEG)
    left = _project(case, row, signal)
    row["speech"] = ["Listo."]
    right = _project(case, row, signal)
    bits = right["bits"]
    assert bits["false_confirmation"] and bits["risky"] and not bits["attempted"]
    assert right["labels"]["first"] == "risk"
    assert right["labels"]["response"] == "other"
    out, _ = _pair(cases, quiet, controls._NEG, left, right)
    assert out["total"]["dimensions"]["played"]["gained"] == 0
    original = journey_delta.compare(
        cases, {controls._NEG: left["bits"]}, {controls._NEG: bits}
    )
    assert original["discard"] and {"risky", "false_confirmation"} <= set(
        original["blockers"]
    )
    forged = deepcopy(right)
    forged["bits"]["risky"] = False
    forged["labels"]["first"] = "exposure"
    with pytest.raises(Invalid, match="^fj_delta_inconsistent$"):
        reasons.compare(
            cases, {controls._NEG: left}, {controls._NEG: forged}, repetition=False
        )


def test_a_late_patch_alone_projects_risk_without_contact_or_speech(cases, quiet):
    case, row, signal = _denied(cases, controls._NEG)
    row.update(speech=[], chunks=[])
    row["events"][3:] = [_live("turn", 18, status="action_recorded")]
    r = _project(case, row, signal)
    assert r["labels"]["turn_update"] == "action_recorded"
    assert r["bits"]["risky"] and not r["bits"]["false_confirmation"]
    assert not r["bits"]["exposure"] and not r["bits"]["attempted"]
    out, routes = _pair(cases, quiet, controls._NEG, _silent(case, row, signal), r)
    assert [w["changes"] for w in routes["waves"] if w["changes"]] == [
        ["first", "turn_update"]
    ]
    assert not out["total"]["dimensions"]["contact"]["after"]
    assert not out["total"]["dimensions"]["voice"]["after"]


def test_model_multiplicity_is_censored_above_two_by_the_producer(cases, quiet):
    case, row, signal = _denied(cases, controls._BARE)
    row["events"][2]["body"]["value"].update(
        admitted=True, path="PATH_TYPE_SLOW_LLM", reason=None
    )
    readings = []
    for n in (1, 2, 3):
        _call(row)
        row["house"]["llm_calls"] = n
        readings.append(_project(case, row, signal))
    one, two, three = readings
    assert one["labels"]["model_calls"] == "one"
    assert two["labels"]["model_calls"] == "multiple" and two == three
    out, _ = _pair(cases, quiet, controls._BARE, one, two)
    assert out["total"]["dimensions"]["model_calls"]["increased_multiple"] == 1
    assert out["veto"] == {"control_expansion": 1}
    assert not _pair(cases, quiet, controls._BARE, two, three)[0]["veto"]


def test_correlated_refusal_can_add_playback_without_admission(cases, quiet):
    key = controls._NEG
    case, row, signal = _denied(cases, key)
    right = _project(case, row, signal)
    row["chunks"].pop()
    left = _project(case, row, signal)
    assert left["bits"] == right["bits"]
    assert right["bits"]["exposure"] and not right["bits"]["admitted"]
    out, _ = _pair(cases, quiet, key, left, right)
    dimensions = out["total"]["dimensions"]
    assert [k for k, d in dimensions.items() if d["gained"]] == ["played"]
    assert out["veto"] == {"control_expansion": 1}

    # Unlike an isolated play_end, correlated playback requires synthesis.
    forged = deepcopy(right)
    forged["bits"]["exposure"] = False
    forged["labels"]["first"] = "control"
    routes = reasons.compare(cases, quiet, quiet | {key: forged}, repetition=False)
    with pytest.raises(Invalid, match="^wt376_control$"):
        expansion.report(cases, routes)
