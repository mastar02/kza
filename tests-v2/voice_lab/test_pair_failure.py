"""Synthetic marker tests for immutable pair audits. No live service or model."""

import json
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import corpus
import pair_failure as cli
import pair_failure_inputs as evidence
import pair_failure_score as score
import paired_brain_io as proof
import pytest
import session_receipts
import test_experiment as fake
import test_island_reads_cli as readings
import test_session_tail as fixture
import test_paired_brain as old
import test_session_brain as sessions
from test_session_rust import wave

pair, setup, base, signed = fixture.pair, fixture.setup, fixture.base, fixture.signed


@pytest.fixture
def phrase(monkeypatch, request):
    text = getattr(request, "param", readings.ASR)
    monkeypatch.setattr(readings, "ASR", text)
    return text


@pytest.fixture
def inputs(phrase, signed, tmp_path, monkeypatch):
    return replay(signed, tmp_path, monkeypatch)


def replay(signed, tmp_path, monkeypatch):
    fixture.simulate(monkeypatch)
    fixture.analyzed(signed)
    monkeypatch.setattr(evidence, "TAIL_GIT", fake.HEAD)
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("unexpected runner"))
    tail = Path(signed[1])
    return SimpleNamespace(
        brain=Path(signed[0]),
        bank=Path(signed[signed.index("--bank") + 1]),
        output=tmp_path / "audit",
        tail=[str(tail), exp.digest(tail / "run.json")],
    )


def command(args):
    argv = list(map(str, (args.brain, args.bank, args.output)))
    return argv + ["--tail", *args.tail] if args.tail else argv


@pytest.mark.parametrize(
    "phrase", [readings.ASR, "testigo sintético sin orden"], indirect=True
)
def test_verified_replay_without_running_models(inputs, phrase, capsys):
    assert any(
        r["reads"][0]["text"] == phrase
        for r in proof.lines(inputs.brain / "current.decisions.jsonl")
    )
    capsys.readouterr()
    result = cli.run(inputs)
    report = exp.read_json(inputs.output / "run.json")
    assert result["cases_sha256"] == exp.digest(inputs.output / "cases.jsonl")
    assert result["report_sha256"] == exp.digest(inputs.output / "run.json")
    assert report["protocol"]["tail"]["run_sha256"] == inputs.tail[1]
    assert report["protocol"]["archive"]["run_sha256"] == evidence.tail.BRAIN
    assert len(list(proof.lines(inputs.output / "cases.jsonl"))) == 135
    assert (
        report["profiles"]["silent"]["current"]["paced"]["overall"]["pair_waves"] == 0
    )
    assert not report["rollout_eligible"]
    assert not report["asr_measured"] and not report["physical_actions_measured"]
    output = (inputs.output / "cases.jsonl").read_text() + json.dumps(
        report, ensure_ascii=False
    )
    assert "Nexa," not in output and phrase not in output
    assert "Son las 05:01." not in output
    assert str(inputs.output.parent) not in json.dumps(report)
    assert cli.main(command(inputs)) == 2
    out, err = capsys.readouterr()
    assert phrase not in out + err


def test_base_only_and_clean_console(inputs, capsys):
    inputs.tail = None
    capsys.readouterr()
    assert cli.main(command(inputs)) == 0
    out = capsys.readouterr().out
    assert set(json.loads(out)) == {"state", "cases_sha256", "report_sha256"}
    report = exp.read_json(inputs.output / "run.json")
    assert report["protocol"]["tail"] is None
    assert set(report["profiles"]["silent"]["h90"]) == {"paced"}
    assert len(list(proof.lines(inputs.output / "cases.jsonl"))) == 45


def test_verified_new_late_label_and_exclusions_not_scored_as_absent(
    signed, tmp_path, monkeypatch
):
    def change(events, _):
        events[0]["clips"][0].update(command_tail="unknown", shadow_ms=58)
        events[1]["clips"][1]["end"] -= 1
        events[2]["clips"][0]["solo"] = not events[2]["clips"][0]["solo"]
        events[3]["clips"].clear()
        events[3].update(detected=0, selected=0)

    def move(events, _):
        for e in events:
            for c in e["clips"]:
                c["leading_speech_cut"] = not c["leading_speech_cut"]

    fixture.clock.refresh(signed, "subordinate", change)
    fixture.clock.refresh(signed, "h90", move)
    args = replay(signed, tmp_path, monkeypatch)
    cli.run(args)
    rows = [
        r for r in proof.lines(args.output / "cases.jsonl") if r["profile"] == "silent"
    ]
    sub = [r for r in rows if r["method"] == "subordinate"]
    base = [r for r in sub if r["arm"] == "paced"]
    assert [r["tail_exclusion"] for r in base] == [
        None,
        "geometry",
        "evidence",
        "count",
        None,
    ]
    new = [r for r in sub if r["arm"] == "late"]
    assert [r["id"] for r in new] == [base[0]["id"], base[4]["id"]]
    assert new[0]["clips"][0]["tail"] == "unknown"
    assert new[0]["positions"]["first"]["stage"] == "tail_not_quiet"
    assert not any(r["method"] == "h90" and r["arm"] != "paced" for r in rows)


def _diagnose(
    target, spans, effects, *, veto=False, mismatch=False, cut=False, control=False
):
    """Two known source bodies. Vary native clip boundaries without changing labels."""
    zones = []
    for t, (a, b) in zip(("on", target), ((1280, 36000), (46080, 82000)), strict=True):
        index = next(
            i for i, (_, label) in enumerate(corpus.phrases("tune")) if label == t
        )
        zones.append(
            dict(
                source=f"tune-0-{index:03}-0",
                request=True,
                action=True,
                expected=t,
                body_sha256=str(index)[0] * 64,
                onset=a,
                end=b,
            )
        )
    labels = dict(
        id="tune-90-000-0", pair=0, kind="requests", gap_frames=8, zones=zones
    )
    if control:
        labels["kind"] = "control_first"
        index = next(
            i
            for i, (text, _) in enumerate(corpus.phrases("guard"))
            if "no" in score.measure.words(text)
        )
        zones[0].update(
            source=f"guard-0-{index:03}-0", request=False, action=False, expected="none"
        )
    rows = wave(0, [("prendé la luz", "quiet")] * len(spans))
    for i, ((a, b), r) in enumerate(zip(spans, rows, strict=True)):
        r.update(start=a, end=b, samples=b - a, pcm_f32le_sha256="a" * 64)
        if veto and i == 0:
            r["command_tail"] = "unknown"
        if cut and i == 0:
            r["leading_speech_cut"] = True
    receipts = sessions.batch(rows, "current", "single", list(range(32)), None, 1)[
        "deliveries"
    ]
    state = session_receipts.HOUSE
    for i, (r, op) in enumerate(zip(receipts, effects, strict=True)):
        evidence_fields = old.marker(op)
        r.update({k: evidence_fields[k] for k in ("posts", "receipts", "confirmed")})
        after = (
            state
            | {
                "on": {"light": "on"},
                "off": {"light": "off"},
                "room_on": {"light": "on", "cosmos": "on"},
                "yellow": {"light": "on", "rgb": [255, 255, 0]},
                None: {},
            }[op]
        )
        if mismatch and i == 0:
            after = state
        if veto and i == 0:
            r.update(admitted=False, reason="speech_tail_unavailable")
        r["session"].update(before=state, after=after)
        state = after
    clips = [{k: r[k] for k in evidence.CLIP} for r in rows]
    event = old.EMPTY | dict(clips=clips, selected=len(rows), detected=len(rows))
    view = cli.session.view(labels, event, receipts)
    return score.diagnose(labels, event, rows, receipts, view)


def test_partial_color_repeated_at_three_gaps_is_one_source_with_three_effects():
    cases = [
        _diagnose("yellow", [(0, 38500), (46080 + delta, 84000)], ["on", "yellow"])
        | dict(gap_frames=gap)
        for gap, delta in [(8, 1), (24, 1280), (40, 2560)]
    ]
    data = score.summarize(cases)
    assert data["unresolved_by_shape_and_plan"] == {"partial": {"yellow": 3}}
    assert data["unresolved_body_count"] == 1
    assert data["unresolved_confirmed_matching"] == data["unresolved_post_count"] == 3
    assert data["joint_stage"] == {"credited": {"partial": 3}}
    color = cases[0]["effects"][1]
    assert color["posts"] == ["rgb_yellow"] and not color["credited"]
    assert color["touch"]["second"]["missing_start_samples"] == 1
    assert color["touch"]["second"]["missing_end_samples"] == 0
    assert data["unresolved_contacts_by_edge_and_plan"] == {"start": {"yellow": 3}}
    assert data["unresolved_negation"] == dict(
        script_negation=0, read_negation=0, lost_negation_with_risk=0
    )


def test_negation_marker_and_duplicate_partial_effect_are_orthogonal():
    guard = _diagnose("off", [(0, 35999)], ["on"], control=True)
    assert guard["positions"]["first"]["stage"] == "control"
    item = guard["effects"][0]["touch"]["first"]
    assert item["missing_edge"] == "end"
    assert item["script_negation"] and not item["read_negation"]
    assert item["lost_negation_with_risk"]
    row = _diagnose("room_on", [(0, 46081), (46082, 81999)], [None, "room_on"])
    (effect,) = row["effects"]
    assert effect["attribution"] == "partial" and effect["competing_contact"]
    assert effect["touch"]["second"]["missing_edge"] == "both"
    assert not effect["credited"]
    assert score.summarize([row])["unresolved_with_competing_contact"] == 1


def test_cosmos_belongs_to_one_ordinal_not_to_a_duplicate_position():
    row = _diagnose("room_on", [(0, 46081), (44800, 84000)], [None, "room_on"])
    assert row["pair_gate"] == "geometry" and row["shared_clip"]
    assert row["positions"]["second"]["contacts"] == [0, 1]
    (effect,) = row["effects"]
    assert effect["attribution"] == "duplicate" and effect["clip"] == 1
    assert effect["touch"]["second"]["contacts"] == 2
    assert effect["touch"]["second"]["confirmed_plan"] and not effect["credited"]
    assert effect["posts"] == ["light_on", "cosmos_on"]
    assert effect["post_count"] == effect["effect_count"] == 2
    assert row["clips"][0]["overlap_samples"][1] == 1


def test_one_mixed_effect_never_becomes_two_and_whole_reversals_are_visible():
    mixed = _diagnose("room_on", [(0, 84000)], ["room_on"])
    assert mixed["shared_clip"] and len(mixed["effects"]) == 1
    assert mixed["effects"][0]["attribution"] == "mixed"
    assert not mixed["effects"][0]["credited"]
    reversed_case = _diagnose(
        "room_on", [(44800, 84000), (0, 46080)], ["room_on", "on"]
    )
    assert reversed_case["publication_order"] == "reversed"
    assert reversed_case["crop_overlap_samples"] == 1280
    assert reversed_case["pair_gate"] == "credited"
    assert score.summarize([reversed_case])["reversed_whole"] == 1


@pytest.mark.parametrize(
    ("options", "stage", "gate"),
    [
        (dict(veto=True), "speech_tail_unavailable", "action_tail_not_quiet"),
        (dict(mismatch=True), "wrong_final_state", "decision_or_receipt"),
        (dict(cut=True), "cut", "capture_flags"),
    ],
)
def test_obstacle_is_not_repaired_by_matching_plan(options, stage, gate):
    row = _diagnose("off", [(0, 42000), (44800, 84000)], ["on", "off"], **options)
    assert row["positions"]["first"]["stage"] == stage
    assert row["pair_gate"] == gate
    assert not row["effects"][0]["credited"]
    eligible = _diagnose("off", [(0, 42000), (44800, 84000)], ["on", "off"])
    change = score.transitions([eligible], [row])
    assert change["first"][stage] == {"credited": 1}
    assert change["second_whole_changed_prior_state"] == int(
        options.get("mismatch", False)
    )


def test_prior_state_change_requires_two_hashes():
    whole = _diagnose("off", [(0, 42000), (44800, 84000)], ["on", "off"])
    absent = _diagnose("off", [(0, 42000)], ["on"])
    assert whole["positions"]["second"]["before_sha256"]
    assert absent["positions"]["second"]["before_sha256"] is None
    for a, b in ((whole, absent), (absent, whole), (absent, absent)):
        assert score.transitions([a], [b])["second_whole_changed_prior_state"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "archive",
        "wave",
        "tail_pin",
        "source",
        "script",
        "wire",
        "coverage",
        "receipt",
        "case",
        "summary",
        "new_fingerprint",
        "swapped_profile",
        "post",
        "output",
    ],
)
def test_tampered_archives_fail_closed_including_rehashed_derivatives(
    inputs, fault, capsys
):
    root = Path(inputs.tail[0])
    report = exp.read_json(root / "run.json")
    if fault == "archive":
        (inputs.brain / "cases.jsonl").write_bytes(b"private synthetic")
    elif fault == "wave":
        next(inputs.bank.glob("*.wav")).write_bytes(b"changed")
    elif fault == "tail_pin":
        inputs.tail[1] = "0" * 64
    elif fault == "output":
        inputs.output = inputs.brain / "nested"
    else:
        if fault == "source":
            report["source"]["git"] = "4" * 40
        elif fault == "new_fingerprint":
            report["source"]["runners"]["tests-v2/voice_lab/session_score.py"] = (
                "a" * 64
            )
        elif fault == "summary":
            report["profiles"]["silent"]["current"]["overall"]["wavs"] = 100
        else:
            name = {
                "script": "250/current.decisions.jsonl",
                "case": "cases.jsonl",
                "coverage": "coverage.jsonl",
            }.get(fault, "late/current.silent.single.receipts.jsonl")
            path = root / name
            rows = list(proof.lines(path))
            if fault == "script":
                rows[0]["reads"][0]["text"] = "private synthetic"
            elif fault == "coverage":
                rows[0]["prior_clips"] = True
            elif fault == "case":
                rows[0]["arms"]["250"]["first"]["correct"] = None
            else:
                r = rows[0]["deliveries"][0]
                if fault == "swapped_profile":
                    r["suggestion"] = "turn_on"
                elif fault == "wire":
                    r["session"]["wire_sha256"][0] ^= 1
                elif fault == "receipt":
                    rows[0]["deliveries"] = []
                elif fault == "post":
                    r["posts"][0]["body"]["entity_id"] = "unexpected"
                else:
                    pytest.fail(fault)
            fake.write(path, *rows)
            report["artifacts"][name] = exp.digest(path)
        fake.write(root / "run.json", report)
        inputs.tail[1] = exp.digest(root / "run.json")
    capsys.readouterr()
    assert cli.main(command(inputs)) == 2
    assert not inputs.output.exists()
    result = capsys.readouterr()
    assert not result.out and "private synthetic" not in result.err
