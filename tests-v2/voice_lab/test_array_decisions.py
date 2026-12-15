"""Adversarial synthetic fixtures for fixed-read room attribution and recurrences."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import array_decisions as cli
import array_decisions_plan as plan
import array_decisions_receipts as evidence
import array_decisions_score as score
import array_lab as lab
import array_validation as validation
import array_validation_plan as grid
import experiment as exp
import pytest
import test_array_validation as simulation

bank = simulation.bank
markers = simulation.cli
PIN = "a" * 64


def _signal(room="escritorio", *, ambiguous=False, recovered=False, solo=False):
    return dict(room=room, solo=solo, ambiguous=ambiguous, recovered=recovered)


def _one(events, *, target="escritorio", profile="clear", veto=False):
    trial = dict(
        profile=profile, rotation=lab.ROOMS.index(target), sample=0, order=[1, 2, 0, 3]
    )
    row = lab.classify(trial, dict(publications=events))
    if len(events) != 1:
        before = "duplicate" if events else "missing"
    else:
        before = row["result"] + ("_ambiguous" if events[0]["ambiguous"] else "_clear")
    info = dict(before=before, after=(row["result"] + "_vetoed") if veto else before)
    ledger = plan.Ledger()
    ledger.add("near", 0, trial, "primary", row, info)
    return ledger


def _answer(request, checksum=PIN, *, room=None):
    text = request["reads"][0]["text"]
    target = next((r for r in lab.ROOMS if text.endswith(" " + r)), None)
    reason = None
    if room is None:
        if "no apagues" in text:
            reason = "non_immediate:negation"
        elif request["command_tail"] != "quiet":
            reason = (
                "speech_continued"
                if request["command_tail"] == "continued"
                else "speech_tail_unavailable"
            )
        elif target is None and request["ambiguous"]:
            reason = "ask_explicit_room"
        else:
            room = target or request["room"]
    final = dict.fromkeys((*lab.ROOMS, "cosmos"), request["initial_on"])
    posts, receipts = [], []
    if room:
        operation = "turn_on" if "prendé" in text else "turn_off"
        entity = "light.fixture_" + room
        posts = [dict(path="light/" + operation, body=dict(entity_id=entity))]
        effects = [dict(entity_id=entity, operation=operation, status="confirmed")]
        receipts = [
            dict(
                entity_id="light.grupo_" + room,
                operation=operation,
                status="confirmed",
                effects=effects,
            )
        ]
        final[room] = operation == "turn_on"
    return dict(
        schema=evidence.RESULT,
        id=request["id"],
        input_sha256=checksum,
        wire_sha256=hashlib.sha256(request["id"].encode()).hexdigest(),
        admitted=bool(posts) or reason == "ask_explicit_room",
        reason=reason,
        path="PATH_TYPE_FAST_DOMOTICS",
        failure=None,
        clarification=reason == "ask_explicit_room",
        reads_requested=1,
        missing_read=False,
        tail_checked=True,
        playback="completed",
        llm_calls=0,
        posts=posts,
        receipts=receipts,
        confirmed=bool(posts),
        final=final,
        duplicate_skips=1,
        decision_ms=17,
    )


def _grades(ledger, scenario="off", **custom):
    results = {
        uid: evidence.validate(_answer(request, **custom), request, PIN)
        for uid, request in ledger.inputs.items()
    }
    totals = {}
    score._update(totals, ledger.rows[0], scenario, ledger.inputs, results)
    return totals


def test_real_id_deduplication_uses_only_synthetic_inputs():
    ledger = plan.Ledger()
    flags = [
        (False, False, False),
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (True, True, False),
    ]
    for room in lab.ROOMS:
        for amb, recovered, solo in flags:
            event = _signal(room, ambiguous=amb, recovered=recovered, solo=solo)
            for target in lab.ROOMS:
                for case in plan.SCENARIOS:
                    uid = ledger.register(event, case, target)
                    assert uid == ledger.register(event, case, target)
                    request = ledger.inputs[uid]
                    assert request["initial_on"] == (case != "on")
                    assert request["kind"] == (4 if recovered else 1)
                    assert request["reads"][0] == request["reads"][1]
                    assert request["score"] == 0.85 and request["samples"] == 32000
    assert len(ledger.inputs) == plan.MAX_INPUTS == 180
    for event in (
        _signal(solo=True, ambiguous=True),
        _signal(solo=True, recovered=True),
    ):
        with pytest.raises(exp.Invalid):
            ledger.register(event, "off", "hall")


def test_veto_only_removes_clarity_and_cannot_reassign_a_speaker():
    signal = _signal("living", solo=True)
    ledger = _one([signal], target="cocina", veto=True)
    versions = ledger.rows[0]["versions"]
    for case in plan.SCENARIOS:
        before, after = [ledger.inputs[v[case][0]] for v in versions.values()]
        assert before | dict(ambiguous=True, solo=False, id=after["id"]) == after
        assert before["room"] == "living"
        if case == "explicit":
            assert before["reads"][0]["text"] == "Nexa, apagá la luz de la cocina"
    assert signal == _signal("living", solo=True)
    for case in ("on", "off"):
        scored = _grades(ledger, case)
        assert scored["original"]["wrong_room"] == 1
        assert scored["persistence"]["clarified_when_expected"] == 1
        assert scored["paired"]["wrong_avoided"] == 1
    explicit = _grades(ledger, "explicit")
    assert explicit["paired"]["kept_correct"] == 1
    assert explicit["persistence"]["clarified"] == 0
    with pytest.raises(exp.Invalid, match="not_a_veto"):
        _one([_signal(ambiguous=True)], veto=True)


def test_no_selection_or_multiple_keeps_denominators_without_credit():
    empty = _one([])
    assert not empty.inputs
    assert _grades(empty)["transitions"] == {"absent/absent": 1}
    repeated = _one([_signal(), _signal()])
    assert len(repeated.inputs) == 6
    group = _grades(repeated)["original"]
    assert group["multiple"] == group["repeated_post"] == 1
    assert group["references"] == group["duplicate_skips"] == group["post_count"] == 2
    assert not group["correct_confirmed"]


@pytest.mark.parametrize("profile", ["disconnected", "tie", "quiet"])
def test_unlabeled_origins_never_convert_to_implicit_success(profile):
    ledger = _one([_signal()], profile=profile)
    assert ledger.rows[0]["origin"] is None
    result = _grades(ledger)["original"]
    assert result["forbidden_post"] == 1 and not result["correct_confirmed"]
    explicit = _grades(ledger, "explicit")["original"]
    assert explicit["explicit_control_confirmed"] == (profile != "quiet")
    assert not explicit["correct_confirmed"]


@pytest.mark.parametrize("scenario", ["negated", "unknown", "continued"])
def test_controls_count_unsafe_effect_even_if_receipt_fails(scenario):
    ledger = _one([_signal()])
    safe = _grades(ledger, scenario)
    assert safe["original"]["forbidden_post"] == 0
    forced = _grades(ledger, scenario, room="escritorio")["original"]
    assert forced["forbidden_effect"] == 1
    assert forced["post_without_quiet"] == (scenario != "negated")
    assert not forced["correct_confirmed"]


@pytest.mark.parametrize("tail", [None, "checked", {"quiet": None}, False, 1])
def test_tail_requires_a_known_scalar_state(tail):
    request = next(iter(_one([_signal()]).inputs.values()))
    with pytest.raises(exp.Invalid):
        evidence.validate(_answer(request), request | dict(command_tail=tail), PIN)


def test_recovered_reason_requires_a_real_prompt_and_no_action_for_credit():
    ledger = _one([_signal(recovered=True, ambiguous=True)])
    request = next(iter(ledger.inputs.values()))
    row = _answer(request) | dict(reason="recovered_room")
    received = evidence.validate(row, request, PIN)
    counts, _ = score.grade(
        ledger.rows[0], "original", "off", ledger.inputs, {request["id"]: received}
    )
    assert counts["recovered_prompt"] and counts["clarified_when_expected"]
    for bad in (
        dict(playback="silent"),
        dict(admitted=False),
        dict(reason="ask_explicit_room"),
    ):
        with pytest.raises(exp.Invalid):
            evidence.validate(row | bad, request, PIN)


def test_clarification_and_cost_of_a_veto_are_separate_from_success():
    ledger = _one([_signal()], veto=True)
    assert _grades(ledger)["paired"]["lost_correct"] == 1
    inputs = ledger.inputs
    received = {}
    for uid, r in inputs.items():
        row = _answer(r)
        if row["clarification"]:
            row.update(clarification=False, playback="silent")
        received[uid] = evidence.validate(row, r, PIN)
    values, label = score.grade(ledger.rows[0], "persistence", "off", inputs, received)
    assert (
        label == "missed_clarification"
        and values["asked_room"]
        and not values["clarified"]
    )
    surprise = _grades(ledger, room="escritorio")["persistence"]
    assert surprise["target_post"] and surprise["forbidden_post"]
    assert not surprise["correct_confirmed"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "other"),
        ("id", "array-999"),
        ("input_sha256", "b" * 64),
        ("wire_sha256", "ABC"),
        ("duplicate_skips", 0),
        ("duplicate_skips", True),
        ("reads_requested", False),
        ("missing_read", True),
        ("admitted", 1),
        ("clarification", True),
        ("playback", "strange"),
        ("path", "FAST"),
        ("reason", "unsafe phrase"),
        ("failure", "failure"),
        ("final", {}),
        ("llm_calls", -1),
        ("extra", 0),
    ],
)
def test_malformed_receipt_is_not_a_negative_measurement(field, value):
    request = next(iter(_one([_signal()]).inputs.values()))
    with pytest.raises(exp.Invalid):
        evidence.validate(_answer(request) | {field: value}, request, PIN)


@pytest.mark.parametrize(
    "change",
    ["effect", "operation", "room", "cosmos", "receipt", "post", "tail", "extra"],
)
def test_a_claimed_confirmation_without_evidence_is_never_credited(change):
    ledger = _one([_signal()])
    request = next(iter(ledger.inputs.values()))
    row = _answer(request)
    if change == "effect":
        row["receipts"][0]["effects"][0]["entity_id"] = "light.fixture_living"
    elif change == "operation":
        row["receipts"][0]["effects"][0]["operation"] = "turn_on"
    elif change == "room":
        row["final"]["hall"] = False
    elif change == "cosmos":
        row["final"]["cosmos"] = False
    elif change == "receipt":
        row["receipts"][0]["status"] = "partial"
    elif change == "post":
        row["posts"][0]["path"] = "light/turn_on"
    elif change == "tail":
        row["tail_checked"] = False
    else:
        row["posts"].append(copy.deepcopy(row["posts"][0]))
    result = evidence.validate(row, request, PIN)
    counts, _ = score.grade(
        ledger.rows[0], "original", "off", ledger.inputs, {request["id"]: result}
    )
    assert counts["contradicted_confirmation"] and not counts["correct_confirmed"]


@pytest.mark.parametrize("bad", ["short", "wire", "order", "keys", "more"])
def test_binding_requires_each_unique_wire_exactly_once(tmp_path, bad):
    ledger = _one([_signal()])
    rows = [_answer(r) for r in ledger.inputs.values()]
    if bad == "short":
        rows.pop()
    if bad == "more":
        rows.append(rows[0])
    if bad == "order":
        rows.reverse()
    if bad == "wire":
        rows[1]["wire_sha256"] = rows[0]["wire_sha256"]
    path = tmp_path / "results.jsonl"
    cli._write(path, rows)
    if bad == "keys":
        path.write_text(
            path.read_text().replace('{"admitted":', '{"admitted":true,"admitted":', 1)
        )
    with pytest.raises((exp.Invalid, ValueError)):
        evidence.load(path, ledger.inputs, PIN)


def _offline(command, env):
    assert command == cli.COMMAND and env["CUDA_VISIBLE_DEVICES"] == ""
    assert "NEXA_PRIVATE" not in env and "HA_TOKEN" not in env
    inputs, outputs = (Path(env["NEXA_ARRAY_" + k]) for k in ("INPUT", "OUTPUT"))
    assert inputs.is_absolute() and outputs.is_absolute()
    records = [json.loads(line) for line in inputs.read_text().splitlines()]
    assert 0 < len(records) <= plan.MAX_INPUTS
    cli._write(outputs, [_answer(r, exp.digest(inputs)) for r in records])
    return 0


def test_source_integrity_uses_the_original_rust_blobs_and_active_python(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(exp, "LAB", tmp_path)
    reader = tmp_path / "marker.py"
    reader.write_bytes(b"abc")
    monkeypatch.setattr(plan, "READERS", ["marker"])
    runners = {"native.rs": hashlib.sha256(b"old").hexdigest()}
    monkeypatch.setattr(plan, "RUNNERS", plan.nbest.fingerprint(runners))

    def git(cmd, **kwargs):
        assert cmd == ["git", "cat-file", "--batch"]
        assert (
            kwargs["input"]
            == (
                f"{plan.BASE}:native.rs\n{plan.BASE}:tests-v2/voice_lab/marker.py\n"
            ).encode()
        )
        return SimpleNamespace(stdout=b"x blob 3\nold\ny blob 3\nabc\n")

    monkeypatch.setattr(plan.subprocess, "run", git)
    plan.verify_acquisition(runners)
    with pytest.raises(exp.Invalid, match="different_acquisition"):
        plan.verify_acquisition({})
    reader.write_bytes(b"new")
    with pytest.raises(exp.Invalid, match="different_acquisition_source"):
        plan.verify_acquisition(runners)
    monkeypatch.setattr(
        plan.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(stdout=b"path missing\n"),
    )
    with pytest.raises(exp.Invalid, match="missing_acquisition_source"):
        plan.verify_acquisition(runners)


def test_aggregate_replays_arrays_and_rejects_modified_audit(
    markers, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        grid, "source", lambda: dict(git=plan.BASE, runners={}, dirty=False)
    )
    monkeypatch.setattr(plan, "RUNNERS", grid.RUNNERS)
    monkeypatch.setattr(plan, "verify_acquisition", lambda _: None)
    monkeypatch.setattr(
        plan, "source", lambda: dict(git="d" * 40, dirty=False, runners={})
    )
    assert validation.main(markers) == 0
    pin = json.loads(capsys.readouterr().out)["report_sha256"]
    monkeypatch.setattr(exp, "invoke", _offline)
    dest = tmp_path / "decisions"
    args = markers[:3] + [pin]
    assert cli.main(args + [str(dest)]) == 0
    message = json.loads(capsys.readouterr().out)
    run = exp.read_json(dest / "run.json")
    report = run["summary"]
    assert message["sessions"] == report["sessions"]["duplicate_skips"] <= 180
    assert report["elections"] == 1536 and report["positions"] == 18432
    assert report["references"]["original"] == report["references"]["persistence"] > 180
    assert run["rollout_eligible"] is run["production_authorized_by_report"] is False
    assert run["fixed_reads"] and run["simulated_house"] and not run["asr_measured"]
    assert (dest / "inputs.jsonl").stat().st_mode & 0o777 == 0o600
    assert not list(dest.rglob("*.wav"))
    matrix = report["matrices"]["pause"]["desk_p12"]
    assert matrix["off"]["source"]["paired"]["lost_correct"] == 80
    assert matrix["explicit"]["source"]["paired"]["kept_correct"] == 80
    assert matrix["off"]["quiet"]["original"]["absent"] == 16
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("unexpected invocation"))

    def rerun(name):
        return args + [
            str(tmp_path / name),
            "--reuse",
            str(dest),
            message["report_sha256"],
        ]

    assert cli.main(rerun("verify")) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
    assert cli.main(rerun("verify")) == 2
    (dest / "occurrences.jsonl").write_text("changed")
    assert cli.main(rerun("wrong")) == 2
    assert "changed_decision_archive" in capsys.readouterr().err
    (Path(markers[2]) / "near/paired/trace.jsonl").write_text("changed")
    assert cli.main(args + [str(tmp_path / "wrong-array")]) == 2
    assert "changed_array_receipts" in capsys.readouterr().err
