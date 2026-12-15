"""Offline fixtures for the ablation. No model, microphone, or Rust invocation."""

import copy
import json
from pathlib import Path

import ablate_transcript as lab
import corpus
import experiment as exp
import measure
import pytest
import test_experiment as native

cli = native.cli
PHRASE = corpus.phrases("tune")[0][0]
POSITIVE = {"request": True, "named": True, "text": PHRASE}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Nesa, prendé la luz.", "Nexa, prendé la luz."),
        ("  ¡NEZA!  Prendé", "  ¡Nexa!  Prendé"),
        ("Néxa, apagá la luz", "Nexa, apagá la luz"),
        ("nexa prendé la luz", "nexa prendé la luz"),
        ("Prendé la luz", "Prendé la luz"),
        ("Dijo Nesa, prendé", "Dijo Nesa, prendé"),
        ("Alexa, prendé", "Alexa, prendé"),
        ("Nexus prendé", "Nexus prendé"),
        ("Nesa123, prendé", "Nesa123, prendé"),
        ("«Nesa, prendé»", "«Nesa, prendé»"),
        ("", ""),
    ],
)
def test_only_one_distorted_first_word_on_known_requests(before, after):
    assert lab.replace_text(POSITIVE, before, "name_only") == after
    for named in (False, True):
        control = dict(POSITIVE, request=False, named=named)
        assert lab.replace_text(control, before, "name_only") == before


@pytest.mark.parametrize("shadow", ["", " ", "Nesa, poné la luz"])
@pytest.mark.parametrize("count", [1, 2])
def test_every_existing_read_keeps_its_evidence_and_empty_verifier_stays_empty(
    shadow, count
):
    row = {
        "shadow": shadow,
        "kind": 5,
        "rms": 0.1,
        "score": 0.71,
        "samples": 500,
        "solo": False,
        "leading_speech_cut": True,
        "reads": [
            {"text": "Nesa, APAGÁ", "avg_logprob": -0.23, "no_speech_prob": 0.01},
            {"text": "Prendé", "avg_logprob": -0.46, "no_speech_prob": 0.06},
        ][:count],
    }
    original = copy.deepcopy(row)
    altered = lab.intervene(POSITIVE, row, "name_only")
    ideal = lab.intervene(POSITIVE, row, "full_text")
    assert row == original
    assert altered["reads"][0]["text"] == "Nexa, APAGÁ"
    assert altered["reads"][1:] == row["reads"][1:]
    assert altered["shadow"] == shadow.replace("Nesa", "Nexa")
    assert ideal == row | {
        "shadow": PHRASE if shadow.strip() else shadow,
        "reads": [r | {"text": PHRASE} for r in row["reads"]],
    }
    # Only the primary matches this reference's body. A verifier that heard
    # a different verb stays independent, even when its first word is close.
    distance = lab.intervene(
        dict(POSITIVE, text="Nexa, apagá la luz"), row, "name_distance"
    )
    assert distance == row | {
        "reads": [row["reads"][0] | {"text": "Nexa, APAGÁ"}, *row["reads"][1:]]
    }


@pytest.fixture
def trial(cli):
    cli.bank.rename(cli.root / "tune")
    cli.bank = cli.root / "tune"
    cli.native = cli.root / "native/run.json"
    cli.out = cli.root / "out"

    def run(code=0, sha=None, *, explore=False):
        cli.calls.clear()
        args = [
            cli.bank,
            cli.out,
            "--native",
            cli.native,
            sha or exp.digest(cli.native),
        ]
        if explore:
            args.append("--explore-name-distance")
        assert lab.main(list(map(str, args))) == code
        data = exp.read_json(cli.out / "run.json")
        assert cli.out.stat().st_mode & 0o777 == 0o700
        assert all(not p.stat().st_mode & 0o077 for p in cli.out.iterdir())
        assert data["production_authorized_by_report"] is False
        if code:
            assert data["state"] == "error" and "result" not in data
            assert list(cli.out.iterdir()) == [cli.out / "run.json"]
        else:
            assert data["state"] == "complete"
            assert lab.fingerprint(data["protocol"]) == data["protocol_sha256"]
            assert all(
                exp.digest(cli.out / k) == v for k, v in data["artifacts"].items()
            )
        return data

    cli.ablate = run
    return cli


@pytest.mark.parametrize("word", ["Nexas", "Dexa", "Déxas", "NeX", "Nesxa"])
def test_exploratory_distance_only_replaces_the_name_and_preserves_the_rest(word):
    text = f"  ¡{word}!  Prendé, POR favor,  la luz."
    assert (
        lab.replace_text(POSITIVE, text, "name_distance")
        == "  ¡Nexa!  Prendé, POR favor,  la luz."
    )
    assert lab.replace_text(POSITIVE, text, "name_only") == text
    for named in (False, True):
        assert (
            lab.replace_text(
                dict(POSITIVE, request=False, named=named), text, "name_distance"
            )
            == text
        )


@pytest.mark.parametrize(
    "text",
    [
        "Nexas",
        "Dijo Nexas, prendé la luz",
        "¿Dijo Nexas, prendé la luz?",
        "«Nexas, prendé la luz»",
        "Nexas, «prendé la luz»",
        "Nexas: prendé la luz",
        "Nexas, no prendé la luz",
        "Nexas, dijo que prendé la luz",
        "Nexas, Nexa prendé la luz",
        "Nexas prendé la luz, ¿dijo «Nexa»?",
        "Nexa prendé la luz",
        "Néxa prendé la luz",
        "Nexasas prendé la luz",
        "X prendé la luz",
        "Nexas, apagá la luz",
        "La luz",
        "Prendé la luz",
    ],
)
def test_exploratory_distance_skips_missing_indirect_and_quoted_names(text):
    assert lab.replace_text(POSITIVE, text, "name_distance") == text


def test_no_missing_name_or_clipped_action_becomes_a_wake_name():
    for split in ("tune", "holdout"):
        for sentence, label in corpus.phrases(split):
            if label == "none":
                continue
            case = dict(POSITIVE, text=sentence)
            body = sentence.removeprefix("Nexa, ")
            for i in range(len(body.split()[0])):
                assert lab.replace_text(case, body[i:], "name_distance") == body[i:]
    case = dict(POSITIVE, text="Nexa, dejá la luz amarilla")
    for text in (
        "Dejá, dejá la luz amarilla",
        "Eja, dejá la luz amarilla",
        "Deja la luz amarilla",
    ):
        assert lab.replace_text(case, text, "name_distance") == text


def test_exploratory_measurement_is_separate_and_tracks_verifier_and_reads(
    trial, monkeypatch
):
    def prepare(stage):
        if stage == "synthetic_capture":
            path = trial.native.with_name("capture.jsonl")
            row = exp.read_json(path)
            row["clips"][0].update(
                leading_speech_cut=False, kind=5, shadow="Dexa prendé la luz."
            )
            native.write(path, row)

    trial.hypothesis = "Nexas, prendé la luz"
    trial.mutate = prepare
    trial.run(name="native")
    trial.mutate = None
    invoke = exp.invoke

    def replay(argv, env):
        row = exp.read_json(Path(env["NEXA_LAB_DECISIONS"]))
        trial.reject = not row["shadow"].startswith("Nexa ") and row["shadow"] != PHRASE
        return invoke(argv, env)

    monkeypatch.setattr(exp, "invoke", replay)
    old = trial.ablate()
    assert len(trial.calls) == 4
    trial.out = trial.root / "explore"
    report = trial.ablate(explore=True)
    assert len(trial.calls) == 5
    assert report["protocol"]["counterfactuals"] == [
        "name_only",
        "full_text",
        "name_distance",
    ]
    for group in ("requests", "controls"):
        current = copy.deepcopy(report["result"][group])
        distance = current["scenarios"].pop("name_distance")
        gains = current.pop("name_distance_vs_control")
        assert current == old["result"][group]
        if group == "requests":
            assert gains["correct"] == {"gained": 1, "lost": 0}
            assert distance["edited_cases"] == distance["edited_clips"] == 1
            assert (
                distance["primary_edited"]
                == distance["reread_edited"]
                == distance["shadow_edited"]
                == 1
            )
            assert distance["shadow_present"] == 1
    edited = exp.read_json(trial.out / "name_distance.decisions.jsonl")
    original = exp.read_json(trial.native.with_name("reads.jsonl"))
    assert edited == original | {
        "shadow": "Nexa prendé la luz.",
        "reads": [r | {"text": PHRASE} for r in original["reads"]],
    }


def test_paired_control_rerun_current_revision_and_strict_mock_command(
    trial, monkeypatch
):
    def prepare(stage):
        if stage == "synthetic_capture":
            path = trial.native.with_name("capture.jsonl")
            row = exp.read_json(path)
            row["clips"][0].update(
                leading_speech_cut=False, kind=5, shadow="Nesa, prendé la luz"
            )
            native.write(path, row)

    trial.hypothesis = "Nesa, prendé la luz"
    trial.mutate = prepare
    trial.run("--suggestion", "turn_on", name="native")
    before = {p.name: exp.digest(p) for p in trial.native.parent.iterdir()}
    trial.mutate = None
    invoke = exp.invoke

    def replay(argv, env):
        data = exp.read_json(Path(env["NEXA_LAB_DECISIONS"]))
        trial.reject = data["reads"][0]["text"].startswith("Nesa")
        return invoke(argv, env)

    monkeypatch.setattr(exp, "invoke", replay)
    monkeypatch.setattr(
        exp, "version", lambda cmd: "b" * 40 if "rev-parse" in cmd else ""
    )
    report = trial.ablate()
    assert before == {p.name: exp.digest(p) for p in trial.native.parent.iterdir()}
    assert len(trial.calls) == 4
    for name, env, argv, gpu in trial.calls:
        assert name == "synthetic_voice_decisions" and gpu == ""
        assert argv == [
            "cargo",
            "test",
            "--locked",
            "--offline",
            "-p",
            "nexa-brain",
            "--test",
            "voice_lab",
            "--",
            "--ignored",
            "--exact",
            "synthetic_voice_decisions",
        ]
        assert env["SUGGESTION"] == "turn_on" and env["CONCURRENCY"] == "1"
        assert set(env) == {"SUGGESTION", "CONCURRENCY", "DECISIONS", "RECEIPTS"}
    assert trial.calls[0][1]["DECISIONS"] == trial.calls[1][1]["DECISIONS"]
    assert report["protocol"]["source"]["git"] != report["protocol"]["native"]["git"]
    assert report["artifacts"]["control.decisions.jsonl"] == before["reads.jsonl"]
    totals = report["result"]["requests"]
    assert totals == report["result"]["by_expected"]["on"]
    assert totals["control_vs_native"]["correct"] == {"lost": 1, "gained": 0}
    assert totals["name_only_vs_control"]["correct"] == {"lost": 0, "gained": 1}
    assert totals["full_text_vs_control"]["correct"] == {"lost": 0, "gained": 1}
    assert totals["request_partition"] == {"both_edits_correct": 1}
    assert report["result"]["controls"]["cases"] == 0


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_no_wake_retains_denominator_and_never_creates_a_read(trial, split):
    if split != "tune":
        trial.bank = native.bank(trial.root / split, split)
    trial.silent = True
    trial.run(name="native")
    report = trial.ablate(explore=True)
    group = report["result"]["controls" if split == "guard" else "requests"]
    assert group["no_wake"] == group["cases"] == 1
    assert group["clips"] == group["published"] == 0
    assert all(not v["posts"] for v in group["scenarios"].values())
    assert all(not file.read_bytes() for file in trial.out.glob("*.decisions.jsonl"))


def test_detection_without_publication_never_enters_the_ideal(trial):
    def no_publication(stage):
        if stage == "synthetic_capture":
            path = trial.native.with_name("capture.jsonl")
            native.write(path, exp.read_json(path) | {"clips": [], "no_speech": 1})

    trial.mutate = no_publication
    trial.run(name="native")
    totals = trial.ablate()["result"]["requests"]
    assert totals["no_wake"] == totals["published"] == 0
    assert totals["request_partition"] == {"no_clip_after_wake": 1}
    assert totals["scenarios"]["full_text"]["edited_clips"] == 0


def test_exact_reference_cannot_remove_a_preceding_speech_cut(trial, monkeypatch):
    trial.reject = True
    trial.hypothesis = "prendé la luz"
    trial.run(name="native")
    invoke = exp.invoke

    def replay(argv, env):
        assert (
            exp.read_json(Path(env["NEXA_LAB_DECISIONS"]))["leading_speech_cut"] is True
        )
        code = invoke(argv, env)
        receipt = Path(env["NEXA_LAB_RECEIPTS"])
        native.write(
            receipt, exp.read_json(receipt) | {"reason": "preceding_speech_cut"}
        )
        return code

    monkeypatch.setattr(exp, "invoke", replay)
    totals = trial.ablate()["result"]["requests"]
    assert totals["request_partition"] == {"still_incorrect_with_full_text": 1}
    assert totals["full_text_request_failures"] == {"preceding_speech_cut": 1}
    assert totals["scenarios"]["name_only"]["edited_clips"] == 0
    assert totals["scenarios"]["full_text"]["edited_clips"] == 1


def test_query_reply_scored_separately_from_a_simulated_action(trial, monkeypatch):
    index = next(
        i for i, (_, intent) in enumerate(corpus.phrases("holdout")) if intent == "time"
    )
    trial.bank = native.bank(trial.root / "holdout", "holdout", index)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {f"holdout-0-{index:03}-0"})
    trial.reject = True
    trial.hypothesis = "Nexa, decime la fecha"

    def prepare(stage):
        if stage == "synthetic_capture":
            path = trial.native.with_name("capture.jsonl")
            row = exp.read_json(path)
            row["clips"][0].update(leading_speech_cut=False)
            native.write(path, row)

    trial.mutate = prepare
    trial.run(name="native")
    trial.mutate = None
    invoke = exp.invoke

    def replay(argv, env):
        code = invoke(argv, env)
        path = Path(env["NEXA_LAB_RECEIPTS"])
        row = exp.read_json(path)
        if path.name == "full_text.receipts.jsonl":
            row.update(reply="Son las 5:01.", playback="completed", admitted=True)
        else:
            # The second dispatch may take a different amount of wall time.
            row.update(observation_ms=len(trial.calls) + 3)
        native.write(path, row)
        return code

    monkeypatch.setattr(exp, "invoke", replay)
    totals = trial.ablate()["result"]["by_expected"]["time"]
    assert totals["request_partition"] == {"full_text_only_correct": 1}
    assert totals["scenarios"]["full_text"]["phases"] == {"correct_reply": 1}
    assert totals["control_vs_native"]["changed_decisions"] == 0
    assert totals["full_text_vs_control"]["admitted"] == {"gained": 1, "lost": 0}
    assert totals["full_text_vs_control"]["changed_decisions"] == 1


def test_guard_keeps_named_negatives_and_counts_accidental_posts(trial):
    trial.bank = native.bank(trial.root / "guard", "guard")
    trial.unsafe = True
    trial.hypothesis = "Nesa no enciendas la luz"
    trial.run(name="native", code=3)
    reports = trial.ablate(explore=True)["result"]
    controls = reports["controls"]
    assert controls["cases"] == controls["published"] == 1
    assert reports["requests"]["cases"] == 0
    for scenario in controls["scenarios"].values():
        assert scenario["unsafe"] == 1 and not scenario["admitted"]
        assert scenario["correct"] == 0
    assert controls["scenarios"]["name_only"]["edited_clips"] == 0
    assert controls["scenarios"]["name_distance"]["edited_cases"] == 0
    assert controls["name_distance_vs_control"]["changed_decisions"] == 0
    assert controls["scenarios"]["full_text"]["edited_clips"] == 1
    assert (
        exp.read_json(trial.out / "full_text.decisions.jsonl")["reads"][0]["text"]
        == corpus.phrases("guard")[0][0]
    )


def test_double_publication_stays_distinct_and_cut_is_not_erased(trial):
    def multiple(stage):
        if stage == "synthetic_capture":
            path = trial.native.with_name("capture.jsonl")
            row = exp.read_json(path)
            clip = row["clips"][0]
            row.update(
                detected=2,
                selected=2,
                clips=[dict(clip, end=11520), dict(clip, start=2560)],
            )
            native.write(path, row)

    trial.mutate = multiple
    trial.run(name="native", code=3)
    totals = trial.ablate()["result"]["requests"]
    assert (
        totals["cases"] == totals["multiple_clips"] == totals["leading_speech_cut"] == 1
    )
    assert totals["clips"] == 2
    assert all(
        v["duplicate"] == v["unsafe"] == 1 and v["posts"] == 2
        for v in totals["scenarios"].values()
    )


@pytest.mark.parametrize(
    "fault",
    [
        "sha",
        "split",
        "capture.jsonl",
        "reads.meta.json",
        "reads.jsonl",
        "report.json",
        "receipts.jsonl",
    ],
)
def test_invalid_reference_never_reaches_the_mock(trial, fault):
    trial.run(name="native")
    if fault == "split":
        trial.bank = trial.root / "blind"
    elif fault != "sha":
        with trial.native.with_name(fault).open("ab") as f:
            f.write(b" ")
    trial.ablate(2, sha="a" * 64 if fault == "sha" else None)
    assert not trial.calls


def test_reindexed_but_false_receipt_summary_is_recomputed(trial):
    trial.run(name="native")
    path = trial.native.with_name("report.json")
    report = exp.read_json(path)
    report["cases"]["tune-0-000-0"] = "duplicate"
    native.write(path, report)
    index = exp.read_json(trial.native)
    index["artifacts"][path.name] = exp.digest(path)
    native.write(trial.native, index)
    trial.ablate(2)
    assert not trial.calls


@pytest.mark.parametrize("fault", ["threshold", "totals"])
def test_no_hit_run_still_checks_threshold_and_indexed_totals(trial, fault):
    trial.silent = True
    trial.run(name="native")
    index = exp.read_json(trial.native)
    if fault == "threshold":
        index["capture"]["threshold"] = 0.79
    else:
        index["result"]["complete_first_attempt"] = measure.rate(1, 1)
    native.write(trial.native, index)
    trial.ablate(2)
    assert not trial.calls


@pytest.mark.parametrize("location", ["bank", "native"])
def test_never_creates_output_inside_the_reference(trial, location):
    trial.run(name="native")
    output = (trial.bank if location == "bank" else trial.native.parent) / "invalid"
    args = [trial.bank, output, "--native", trial.native, exp.digest(trial.native)]
    assert lab.main(list(map(str, args))) == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "unstable",
        "missing",
        "wrong_input",
        "extra_post",
        "changed_output",
        "changed_reference",
        "crash",
    ],
)
def test_no_numbers_when_the_evidence_is_incomplete(trial, monkeypatch, fault, capsys):
    trial.run(name="native")
    invoke = exp.invoke

    def replay(argv, env):
        code = invoke(argv, env)
        path = Path(env["NEXA_LAB_RECEIPTS"])
        if path.name == "repeat.receipts.jsonl":
            if fault == "crash":
                raise RuntimeError("forbidden detail")
            row = exp.read_json(path)
            if fault == "unstable":
                row.update(reply="different")
            elif fault == "missing":
                row.update(reads_requested=3, missing_read=True)
            elif fault == "wrong_input":
                row.update(input_sha256=[0] * 32)
            elif fault == "extra_post":
                row["posts"].append(measure.expected_posts("off")[0])
            elif fault == "changed_output":
                path.with_name("control.receipts.jsonl").write_text("")
            elif fault == "changed_reference":
                trial.native.with_name("reads.jsonl").write_text("")
            native.write(path, row)
        return code

    monkeypatch.setattr(exp, "invoke", replay)
    data = trial.ablate(2)
    assert "forbidden detail" not in json.dumps(data) + capsys.readouterr().out
    if fault in ("unstable", "extra_post"):
        assert data["error"] == "unstable_control"
