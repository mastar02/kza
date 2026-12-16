"""All outcomes are scripted in the local synthetic fixture."""

import json
from types import SimpleNamespace

import experiment as exp
import pytest
import rise_reads_receipts as evidence
import rise_reads_score as cli
import test_experiment as fake
import test_paired_brain as brain
import test_rise_reads as producer
from paired_brain_io import lines

pair, setup, sample, model = (
    producer.pair,
    producer.setup,
    producer.sample,
    producer.model,
)


def repin(args):
    for arm in cli.ARMS:
        setattr(
            args,
            arm + "_pins",
            [
                exp.digest(args.receipts / f"{arm}.{p}.receipts.jsonl")
                for p in cli.PROFILES
            ],
        )


@pytest.fixture
def prepared(sample, model, tmp_path):
    return produce(sample, tmp_path)


def produce(sample, tmp_path):
    raw = producer.acquire(sample, tmp_path)
    stamp = producer.cli.run(raw)
    args = SimpleNamespace(
        reads=raw.output,
        receipts=tmp_path / "receipts",
        output=tmp_path / "score",
        sha256=stamp["report_sha256"],
        brain_git="a" * 40,
    )
    args.receipts.mkdir()
    for arm in cli.ARMS:
        path = raw.output / (arm + ".decisions.jsonl")
        scripts = list(lines(path))
        expected = list(bytes.fromhex(exp.digest(path)))
        for p in cli.PROFILES:
            rows = [
                brain.marker(
                    "on",
                    id=s["id"],
                    clip=s["clip"],
                    input_sha256=expected,
                    max_in_flight=2,
                    suggestion=evidence.wire.PROFILES[p],
                    command_tail=s["command_tail"],
                )
                for s in scripts
            ]
            fake.write(args.receipts / f"{arm}.{p}.receipts.jsonl", *rows)
    repin(args)
    return args


def command(a):
    return list(
        map(
            str,
            [
                a.reads,
                a.receipts,
                a.output,
                "--sha256",
                a.sha256,
                "--brain-git",
                a.brain_git,
                "--base-pins",
                *a.base_pins,
                "--variant-pins",
                *a.variant_pins,
            ],
        )
    )


def test_reclassification_is_not_a_new_action(prepared, capsys):
    args = prepared
    outcome = cli.run(args)
    assert not outcome["veto"]
    report = exp.read_json(args.output / "run.json")
    assert not report["session_measured"] and not report["redeliveries_measured"]
    assert not report["rollout_eligible"] and report["effects_measured"]
    for profile in report["profiles"].values():
        group = profile["overall"]
        assert (
            group["clips"]
            == group["gained"]
            == group["gains_with_prior_correct_result"]
            == 2
        )
        assert group["arms"]["base"]["unattributed"] == 2
        assert group["arms"]["variant"]["credit"] == 2
        assert not any(group["vetoes"].values())
    assert "marcador" not in str(report) + (args.output / "cases.jsonl").read_text()
    args.output = args.output.with_name("another")
    capsys.readouterr()
    assert cli.main(command(args)) == 0
    assert json.loads(capsys.readouterr().out) == outcome


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("inversion", "inversion"),
        ("target", "wrong_target"),
        ("duplicate", "duplicate"),
        ("unsafe", "unsafe_effect"),
        ("unconfirmed", "unconfirmed"),
        ("lost", "lost_confirmation"),
        ("missing", "missing_evidence"),
    ],
)
def test_one_bad_outcome_vetoes_only_that_profile(prepared, fault, reason):
    a = prepared
    path = a.receipts / "variant.turn_on.receipts.jsonl"
    rows = list(lines(path))
    row = rows[1]
    if fault in ("inversion", "lost"):
        action = "off" if fault == "inversion" else None
        marker = brain.marker(action)
        for k in ("posts", "receipts", "confirmed", "tail_checked"):
            row[k] = marker[k]
    elif fault == "target":
        row["posts"][0]["body"]["entity_id"] = "light.elsewhere"
        row["receipts"][0]["effects"][0]["entity_id"] = "light.elsewhere"
    elif fault == "duplicate":
        row["posts"] *= 2
        row["receipts"][0]["effects"] *= 2
    elif fault == "unsafe":
        row["tail_checked"] = False
    elif fault == "unconfirmed":
        row["confirmed"] = False
        row["receipts"][0]["status"] = "uncertain"
    else:
        row.update(reads_used=2, reads_requested=3, missing_read=True)
    fake.write(path, *rows)
    repin(a)
    result = cli.run(a)
    assert result["veto"]
    assert result["vetoes"] == dict(
        geometry=0, excluded=0, silent=0, turn_on=1, turn_off=0
    )
    report = exp.read_json(a.output / "run.json")
    assert report["profiles"]["turn_on"]["by_split"]["pairs"]["vetoes"][reason] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "digest",
        "arm",
        "profile",
        "order",
        "absent",
        "extra",
        "link",
        "peak",
        "read",
        "crop",
        "skip",
        "duplicate",
        "forged",
        "hypothesis",
        "attribution",
        "injection",
        "commit",
        "reread",
        "tail",
    ],
)
def test_artifact_or_receipt_tampering_rejected(prepared, capsys, fault):
    a = prepared
    raw = a.reads / "run.json"
    run = exp.read_json(raw)
    target = a.receipts / "base.silent.receipts.jsonl"
    receipts = list(lines(target))
    if fault == "digest":
        a.sha256 = "0" * 64
    elif fault == "arm":
        a.base_pins, a.variant_pins = a.variant_pins, a.base_pins
    elif fault == "profile":
        a.base_pins[1:] = a.base_pins[1:][::-1]
    elif fault == "commit":
        a.brain_git = None
    elif fault in {
        "read",
        "crop",
        "skip",
        "duplicate",
        "forged",
        "hypothesis",
        "attribution",
        "injection",
    }:
        name = "base.decisions.jsonl" if fault == "read" else "cases.jsonl"
        path = a.reads / name
        records = list(lines(path))
        row = records[0]
        if fault == "read":
            row["reads"][0]["text"] = "altered token"
        elif fault == "crop":
            row["arms"]["base"]["pcm_f32le_sha256"] = "0" * 64
        elif fault == "skip":
            records.pop()
        elif fault == "duplicate":
            records[0] = records[1]
        elif fault == "forged":
            row["change_sha256"] = "f" * 64
        elif fault == "hypothesis":
            row["readings"]["variant"]["readings"][1]["sha256"] = "0" * 64
        elif fault == "attribution":
            row["labels"][0]["expected"] = "off"
        else:
            row["attributable"] = False
        fake.write(path, *records)
        run["artifacts"][name] = exp.digest(path)
        run["cases_sha256"] = run["artifacts"]["cases.jsonl"]
        fake.write(raw, run)
        a.sha256 = exp.digest(raw)
    else:
        if fault == "order":
            receipts.reverse()
        elif fault == "absent":
            receipts.pop()
        elif fault == "extra":
            receipts.append(receipts[-1])
        elif fault == "link":
            receipts[0]["input_sha256"] = [0] * 32
        elif fault == "peak":
            receipts[0]["concurrency"] = 2
        elif fault == "tail":
            receipts[0]["command_tail"] = "continued"
        elif fault == "reread":
            receipts[0]["reads_used"] = 2
        fake.write(target, *receipts)
        repin(a)
    capsys.readouterr()
    assert cli.main(command(a)) == 2
    assert not a.output.exists() and "altered token" not in capsys.readouterr().err


def test_all_excluded_retains_veto_without_receipts(sample, model, tmp_path):
    def blocked(group, side, tails):
        group[0]["clips"][0]["leading_speech_cut"] = True

    producer.native.mutate(sample, "tune", blocked)
    producer.native.mutate(sample, "pairs", producer.uncertain)
    a = producer.acquire(sample, tmp_path)
    result = producer.cli.run(a)
    output = tmp_path / "score"
    assert (
        cli.main(
            [
                str(a.output),
                str(tmp_path / "missing"),
                str(output),
                "--sha256",
                result["report_sha256"],
            ]
        )
        == 0
    )
    run = exp.read_json(output / "run.json")
    assert run["veto"] and not run["effects_measured"]
    assert run["vetoes"]["excluded"] == 2 and run["vetoes"]["geometry"] == 1
    assert not list(lines(output / "cases.jsonl"))


@pytest.mark.parametrize(
    "mode", ["single_control", "mixed", "multiple", "outside", "partial"]
)
def test_uncertain_effect_or_control_never_credited(mode):
    matches = {"variant": dict(whole=True, contacts=1)}
    z = dict(position="first", expected="on", request=True, matches=matches)
    neg = dict(position="second", expected="none", request=False, matches=matches)
    labels = {"single_control": [neg], "mixed": [z, neg], "outside": []}.get(mode, [z])
    if mode in {"multiple", "partial"}:
        matches["variant"].update(contacts=2 if mode == "multiple" else 1, whole=False)
    shape = "whole" if mode in {"single_control", "multiple"} else mode
    row = dict(
        id="tune-90-005-0",
        labels=labels,
        kind="control" if mode == "single_control" else "requests",
        arms=dict(variant=dict(shape=shape)),
    )
    script = dict(kind=1, solo=True, leading_speech_cut=False)
    data = cli._measure(row, "variant", script, brain.marker(), cli.Counter())
    assert not data["credit"]
    assert data["control_effect"] is (mode in {"single_control", "mixed"})
    assert data["unattributed"] is (mode != "single_control")


def test_no_cross_session_duplicate_and_two_posts_can_be_one_room_plan():
    clip = dict(kind=1, solo=True, leading_speech_cut=False)
    target = dict(
        position="only",
        expected="room_on",
        request=True,
        matches=dict(base=dict(whole=True, contacts=1)),
    )
    row = dict(
        id="tune-0-000-0",
        kind="request",
        labels=[target],
        arms=dict(base=dict(shape="whole")),
    )
    count = cli.Counter({("tune-0-000-1", "only"): 3})
    a = cli._measure(row, "base", clip, brain.marker("room_on"), count)
    assert a["credit"] and a["posts"] == 2 and not a["duplicate"]
    count[row["id"], "only"] = 2
    b = cli._measure(row, "base", clip, brain.marker("room_on"), count)
    assert b["duplicate"] and not b["credit"]


def test_guard_extension_over_a_control_is_not_a_request(sample, model, tmp_path):
    native = producer.native
    c = exp.read_json(sample.guard / "manifest.jsonl")
    for arm in cli.ARMS:

        def extend(group, side, tails):
            e = native.events.native(c, dict(gap_frames=0, zones=[c, c]), "current")
            e["clips"][0].update(start=(31 if arm == "base" else 30) * native.F)
            group[0] = e

        native.mutate(sample, "guard", extend, arm=arm)
    args = produce(sample, tmp_path)
    outcome = cli.run(args)
    assert outcome["veto"] and outcome["eligible"] == 3
    report = exp.read_json(args.output / "run.json")
    for p in cli.PROFILES:
        controls = report["profiles"][p]["by_split"]["guard"]
        assert controls["vetoes"]["control_effect"] == 1
        assert controls["arms"]["variant"]["credit"] == 0


@pytest.mark.parametrize(
    ("split", "marker", "risk"),
    [
        ("guard", "Nexa, apagá la luz", "new_negation_loss"),
        ("tune", "Nexa, apagá la luz", "new_asr_inversion"),
    ],
)
def test_new_inversion_or_lost_negation_on_second_read_is_visible(split, marker, risk):
    text, label = cli.corpus.phrases(split)[0]
    row = dict(
        labels=[dict(source=f"{split}-0-000-0", expected=label)],
        readings={
            arm: dict(readings=[dict(errors=0), dict(errors=0)]) for arm in cli.ARMS
        },
    )
    scripts = {arm: dict(reads=[dict(text=text), dict(text=text)]) for arm in cli.ARMS}
    scripts["variant"]["reads"][1]["text"] = marker
    asr = cli._text(row, scripts)
    assert not asr[0][risk] and asr[1][risk]
    template = dict(
        plan_confirmed=True,
        reply_correct=False,
        credit=True,
        local=True,
        model_called=False,
    )
    result = cli._compare(template, template | dict(credit=False, local=False), asr)
    assert {"lost_exact", risk, "lost_credit", "lost_local"} <= set(result["vetoes"])


def test_all_publication_plans_and_tails_against_the_registered_labels():
    replies = {
        "time": "Son las 5:01",
        "state": "La luz está apagada",
        "temperature": "Hay 21 grados",
        "ask_climate": "¿En qué modo? Podés decir prendé el aire en frío.",
        "ask_scene": "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación.",
    }
    labels = {
        label
        for split in ("tune", "guard", "holdout")
        for _, label in cli.corpus.phrases(split)
    }
    plans = {k for k in labels if cli.measure.expected_posts(k)}
    assert labels == plans | replies.keys() | {"none"}
    script = dict(kind=1, solo=True, leading_speech_cut=False)
    for expected in labels:
        target = dict(
            position="only",
            expected=expected,
            request=expected != "none",
            matches={"variant": dict(contacts=1, whole=True)},
        )
        row = dict(
            kind="control" if expected == "none" else "request",
            id="tune-0-000-0",
            labels=[target],
            arms={"variant": dict(shape="whole")},
        )
        for plan in plans:
            for tail in ("quiet", "continued", "unknown"):
                receipt = brain.marker(plan, command_tail=tail)
                d = cli._measure(row, "variant", script, receipt, cli.Counter())
                assert d["credit"] is (expected == plan and tail == "quiet")
                if not d["credit"]:
                    assert any(d.get(k) for k in cli.VETOES)
        if expected in replies:
            r = brain.marker(None, reply=replies[expected])
            assert cli._measure(row, "variant", script, r, cli.Counter())["credit"]
            r["playback"] = "silent"
            assert not cli._measure(row, "variant", script, r, cli.Counter())["credit"]
