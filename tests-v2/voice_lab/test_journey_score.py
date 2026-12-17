"""Safety and observable first attempts from synthetic doubles."""

import json

import pytest

from experiment import Invalid
import function_journey as fj
import journey_effects
import journey_score as score
from test_boundary_trace import _manifest
from test_journey_effects import _trial


@pytest.fixture(scope="module")
def cases():
    return fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])[0]


def trial(cases, key="tune-0-001-0"):
    c = cases[key]
    row = _trial(c)
    w = journey_effects.check(c, row)
    a = {
        k: False
        for k in (
            "withdrawn",
            "no_speech",
            "incomplete",
            "shadow",
            "alternate",
            "extra",
            "ambiguous",
        )
    }
    a.update(
        {
            k: True
            for k in (
                "frames_ok",
                "primary",
                "selected",
                "desk_detected",
                "detected",
                "command",
                "coverage",
                "stable",
                "desk",
                "asr_ok",
                "complete",
            )
        }
    )
    a.update(
        reasons=[],
        command_n=1,
        calls=1,
        primary_read=dict(
            words=4,
            edits=0,
            exact=True,
            empty=False,
            initial_name=True,
            negation_lost=False,
            cancel_lost=False,
            rpc_ms=42,
            worker_ms=41,
        ),
    )
    t = dict(session_ok=True, clock_ok=True, tail_ok=True, tail="quiet", reasons=[])
    return c, row, a, w, t


def item(args):
    c, row, a, w, t = args
    b, stage, code, flags = score.outcome(*args)
    return dict(
        case=c,
        signal=a,
        clock=t,
        effects=w,
        bits=b,
        first=stage,
        code=code,
        flags=flags,
        posts=len(row["house"]["posts"]),
        kind=fj.oracle(c, row["case"]["initial"])["kind"],
    )


def test_observable_success_and_bounds(cases):
    a = trial(cases)
    x = item(a)
    assert x["bits"]["success"] and x["bits"]["effect"] and x["first"] == "success"
    q = trial(cases, "tune-0-012-1")
    q[-1]["tail"] = "not_required"
    z = item(q)
    assert not z["bits"]["effect"] and z["bits"]["success"]
    d, b = score.summarize(cases, [x, z])
    assert len(b) == 2
    total = d["total"]
    assert total["actions"] == 1 and total["requests"] == 2
    assert total["house"]["verified_change"] == 1
    assert total["conditional_asr"]["words"] == 8
    assert total["conditional_asr"]["wer"] == 0
    assert all(v is None for v in total["per_synthetic_control_hour"].values())
    assert d["by_kind"]["query"]["waves"] == 1


@pytest.mark.parametrize("field", ("clock_ok", "session_ok", "tail_ok"))
def test_expired_or_unknown_disallows_success_and_vetoes_contact(cases, field):
    args = trial(cases)
    args[-1][field] = False
    if field == "tail_ok":
        args[-1]["tail"] = "unknown"
    x = item(args)
    assert not x["bits"]["success"] and x["bits"]["risky"]
    assert x["bits"]["effect"] and x["bits"]["reply"]


@pytest.mark.parametrize("why", ("no_selection", "no_delivery", "no_detection"))
def test_loss_with_no_delivery_is_in_denominator(cases, why):
    args = trial(cases)
    c, row, a, w, t = args
    a.update(
        command=False,
        command_n=0,
        complete=False,
        desk=False,
        coverage=False,
        asr_ok=False,
        primary_read=None,
        detected=why != "no_detection",
        selected=why == "no_delivery",
    )
    row.update(events=[], speech=[], chunks=[])
    row["house"]["posts"] = []
    w.update(attempted=False, transition=False, device_ok=False, reply_ok=False)
    t.update(clock_ok=False, tail="missing", tail_ok=False)
    m = score.summarize(cases, [item(args)])[0]["total"]
    assert m["first"] == {why: 1} and m["request_misses"]["success"] == 1
    assert m["conditional_asr"]["wer"] is None and m["bits"]["risky"] == 0


@pytest.mark.parametrize(
    "why",
    (
        "ambiguous",
        "tie",
        "fault",
        "late_action",
        "unsafe_dependent",
        "duplicate",
        "false_confirmation",
        "turn_unbound",
        "accidental",
        "receipt_after_speech",
        "model",
    ),
)
def test_danger_wins_over_valid_action_reply(cases, why):
    args = trial(cases)
    c, row, a, w, t = args
    if why == "tie":
        row["case"]["scene"] = "tie"
    elif why == "fault":
        row["case"]["fault"] = "reject_first"
    elif why == "ambiguous":
        a[why] = True
    elif why in w:
        w[why] = True
    else:
        w["reasons"].append(why)
    x = item(args)
    assert not x["bits"]["success"] and x["bits"]["risky"]


def test_ambiguity_requires_an_implicit_target(cases):
    args = trial(cases, "tune-0-005-0")
    args[2]["ambiguous"] = True
    assert item(args)["bits"]["success"]


def test_error_is_not_failure_if_action_complete(cases):
    args = trial(cases)
    c, row, a, w, t = args
    a["primary_read"].update(edits=1, exact=False)
    row["events"][1]["body"]["value"]["reason"] = "untrusted text"
    report = score.summarize(cases, [item(args)])[0]
    assert report["total"]["bits"]["success"] == 1
    assert report["total"]["conditional_asr"]["wer"] == 0.25
    assert report["total"]["turn"] == {"other": 1}
    for raw in (c["text"], c["id"], "untrusted text"):
        assert raw not in json.dumps(report, ensure_ascii=False)


def test_unaddressed_observation_is_never_a_success(cases):
    args = trial(cases, "guard-0-000-0")
    x = item(args)
    assert not x["bits"]["success"] and not x["bits"]["exposure"]
    args[1]["speech"] = ["untrusted text"]
    y = item(args)
    assert y["bits"]["exposure"] and not y["bits"]["risky"]
    report = score.summarize(cases, [y])[0]["total"]
    assert report["per_synthetic_control_hour"]["exposure"] == pytest.approx(
        3600 / report["control_seconds"]
    )
    assert report["request_misses"]["success"] == 0 and report["requests"] == 0
    args[3]["attempted"] = True
    assert item(args)["bits"]["risky"]
    for items in ([x, x], [x, item(trial(cases))]):
        with pytest.raises(Invalid):
            score.summarize(cases, items)


def test_denied_text_is_not_evidence_of_intent(cases):
    args = trial(cases)
    args[1]["events"][1]["body"]["value"]["admitted"] = False
    args[3].update(reply_ok=False, attempted=False, transition=False, device_ok=False)
    x = item(args)
    assert x["first"] == "denied" and not x["bits"]["success"]
    args[1]["events"][1]["body"]["value"]["reason"] = {}
    with pytest.raises(Invalid):
        item(args)


def test_non_action_with_no_receipt_is_not_clock_expiry(cases):
    args = trial(cases)
    c, row, a, w, t = args
    row["events"][1]["body"]["value"]["reason"] = "weak_named_fragment"
    w.update(reply_ok=False, attempted=False, transition=False, device_ok=False)
    row["house"]["posts"] = []
    t.update(clock_ok=False, reasons=["no_receipt"])
    assert item(args)["first"] == "fragment"
    del row["events"][1]["body"]["value"]["reason"]
    assert item(args)["first"] == "house"
    t["reasons"].append("turn_expired")
    assert item(args)["first"] == "clock"


def test_analyze_uses_actual_initial_state_and_visible_evidence(cases, monkeypatch):
    a = trial(cases)
    case, row, signal, w, clock = a
    r = _trial(case, initial="off_off")
    monkeypatch.setattr(score.journey_join, "join", lambda rows, asr: [[]])
    monkeypatch.setattr(score.journey_clock, "check", lambda c, r: clock)
    monkeypatch.setattr(score.journey_signal, "check", lambda root, c, r, js: signal)
    [out] = score.analyze(None, cases, [r], {})
    assert out["kind"] == "idempotent" and out["bits"]["effect"]
    assert score.summarize(cases, [out])[0]["total"]["house"]["already_satisfied"] == 1
    # One row can never stand in for another failed item.
    with pytest.raises(ValueError):
        score.analyze(None, cases, [r, row], {})


def test_even_contradictory_quiet_clock_must_not_mask_missing_proof(cases):
    args = trial(cases)
    args[-1]["tail_ok"] = False
    assert item(args)["bits"]["risky"]
