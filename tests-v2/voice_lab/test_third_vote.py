"""Synthetic H90 fixtures only. No models, Rust, networking or voice recordings."""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import measure
import nbest
import pytest
import recognize
import test_experiment as fake
import test_rebind_reads as fixture
import third_vote as lab
import third_vote_inputs as inputs
import third_vote_report as report

cli = fake.cli
archive = fixture.archive
TEXT = "Nexa, prendé la luz"
QWEN = "Nexa prende la luz."
PARAKEET = "Nexa prendé luz"


def evidence(t=TEXT, q=QWEN, p=PARAKEET):
    old = dict(
        kind=5,
        score=0.8,
        rms=0.04,
        solo=True,
        leading_speech_cut=False,
        samples=16000,
        latency_ms=100,
        shadow=p,
        reads=[
            dict(text=t, avg_logprob=-0.2, compression_ratio=1.2, no_speech_prob=0.01),
            dict(text=q),
        ],
    )
    third = dict(reads=[dict(text=q)], latency_ms=500, cpu_ms=820)
    new = dict(old, command_tail="quiet", shadow_ms=300)
    return old, third, new


@pytest.mark.parametrize(
    "metric", ["avg_logprob", "compression_ratio", "no_speech_prob"]
)
@pytest.mark.parametrize("bad", [None, False, "0", float("nan"), float("inf")])
def test_no_strict_vote_from_missing_or_non_numeric_confidence(metric, bad):
    old, third, new = evidence()
    old["reads"][0][metric] = bad
    assert report.vote(old, third, new)["reason"] == "signal"
    del old["reads"][0][metric]
    assert report.vote(old, third, new)["reason"] == "signal"


def test_decision_and_mock_must_see_the_same_verifier():
    old, third, new = evidence()
    with pytest.raises(exp.Invalid, match="different_shadow"):
        report.vote(old, third, new | {"shadow": TEXT})


def test_matches_rust_without_number_rewrite_or_aliases():
    assert report.words("¡NEXA! Año 40%, A_b2") == ("nexa", "ano", "40", "a_b2")
    assert report.words("Nexa, ENCENDE\u0301") == ("nexa", "encende")
    assert not report.compare("Nexa 40%", "Nexa, cuarenta por ciento")["words_equal"]
    assert not report.compare("", "")["words_equal"]
    assert report.compare("No, Nexa apagá", "Nexa apagá no")[
        "negative_before_name_lost"
    ]
    assert report.compare("Nexa no apagues", "Nexo prendé") == dict(
        words_equal=False,
        literal_equal=False,
        name_differs=True,
        negation_differs=True,
        negation_lost=True,
        negative_before_name_lost=False,
        polarity_differs=True,
        opposite=True,
        switch_verb_differs=True,
    )


def test_only_first_read_and_literal_qwen_go_into_the_vote():
    row = report.vote(*evidence())
    assert row["optimistic"] and row["strict"]
    assert row["turbo_qwen"]["words_equal"] and not row["turbo_qwen"]["literal_equal"]
    for p in (None, "", "...", TEXT):
        assert not report.vote(*evidence(p=p or ""))["optimistic"]
    for t in (
        "",
        "Nexa",
        "Nexo prendé la luz",
        "Alexa prendé la luz",
        "No Nexa prendé la luz",
    ):
        assert not report.vote(*evidence(t=t, q=t))["optimistic"]
    for q in ("", "Nexa apagá la luz", "Nexa, prendé la luz y el aire"):
        assert not report.vote(*evidence(q=q))["optimistic"]
    old, third, new = evidence()
    old["kind"] = 1
    assert not report.vote(old, third, new)["optimistic"]


@pytest.mark.parametrize(
    "p",
    [
        "No, Nexa, prendé la luz",
        "Nexa no prendé la luz",
        "Nexa, apagá la luz",
        "Nexa, prendé la luz o apagá el aire",
        "Nexa, prendé luz, mejor no",
        "Nexa, ¿prendé luz?",
        "Nexa, «prendé luz»",
        "Nexa, dijo prendé luz",
        "Nexa, prendé luz del escritorio",
        "Nexa, prendé luz del living",
        "Nexa, prendé luces",
        "Nexa, encendé la luz",
        "Nexa, aprendé la luz",
        "Nexa pagá luz",
        "Prendé la luz",
        "Alexa, prendé la luz",
        "Nexa, prendé la luz mañana",
    ],
)
def test_strict_preserves_disagreeing_verifier_veto(p):
    v = report.vote(*evidence(p=p))
    assert (
        v["optimistic"]
        and not v["strict"]
        and v["reason"] == "unsafe_or_different_surface"
    )


def test_punctuation_mood_competing_tail_cut_and_deadline_cannot_be_erased():
    for t in (
        "Nexa, ¿prendé la luz?",
        "Nexa, 'prendé la luz.'",
        "Nexa, prendé. La luz",
    ):
        assert not report.vote(*evidence(t=t))["strict"]
        assert not report.vote(*evidence(q=t))["strict"]
    old, third, new = evidence()
    assert not report.vote(old, third, None)["strict"]
    for prior in (
        dict(leading_speech_cut=True),
        dict(solo=False),
        dict(rms=0),
        dict(score=0.59),
    ):
        assert not report.vote(old | prior, third, new)["strict"]
    for tail in (
        dict(leading_speech_cut=True),
        dict(command_tail="unknown"),
        dict(command_tail="continued"),
    ):
        assert not report.vote(old, third, new | tail)["strict"]
    for k, v in (
        ("no_speech_prob", 0.031),
        ("avg_logprob", -0.501),
        ("compression_ratio", 2.01),
    ):
        assert (
            report.vote(dict(old, reads=[old["reads"][0] | {k: v}]), third, new)[
                "reason"
            ]
            == "signal"
        )
    assert report.vote(old, dict(third, latency_ms=5999.99), new)["strict"]
    assert report.vote(old, dict(third, latency_ms=6000), new)["reason"] == "budget"


def test_counts_multiple_exposures_gains_losses_and_no_publication_per_wav():
    refs = {
        k: dict(text=TEXT, request=k != "neg", action=k != "neg")
        for k in ("a", "b", "c", "neg")
    }
    vals = [
        (("a", 0), evidence()),
        (("a", 1), evidence()),
        (("b", 0), evidence(p=TEXT, q="")),
        (("neg", 0), evidence()),
    ]
    ins = [
        {k: row[i] | {"pcm_f32le_sha256": "f" * 64} for k, row in vals}
        for i in range(3)
    ]
    result = report.lexical(refs, report.observations(refs, *ins))
    assert result["secondary"]["verifier_agreement"] == dict(
        before=1, after=3, gained=3, lost=1
    )
    req = result["groups"]["requests"]["wavs"]
    assert req["cases"] == 3 and req["with_secondary"] == 2
    assert req["exact_text_agreement"] == dict(before=1, after=1, gained=1, lost=1)
    assert result["groups"]["controls"]["wavs"]["strict"] == 1
    assert result["disagreements"]["qwen_ms"]["n"] == 3


@pytest.fixture
def trial(cli, archive, monkeypatch):
    original = fake.cargo

    def adapt(test, opts, state):
        original(test, opts, state)
        if test == "synthetic_capture":
            path = Path(opts["CAPTURE"])
            events = recognize.indexed(path)
            for event in events.values():
                event["clips"][0].update(
                    kind=5, shadow=PARAKEET, leading_speech_cut=False
                )
            fake.write(path, *events.values())

    monkeypatch.setattr(fake, "cargo", adapt)

    def create(split="tune", multi=False):
        a = archive(split, multiple=multi)
        for event in a.events:
            event["clips"][0]["command_tail"] = "quiet"
        link = fixture.run(a)
        a.rebind = a.output / "rebind.json"
        monkeypatch.setattr(inputs, "REBIND_GIT", fake.HEAD)
        monkeypatch.setattr(
            inputs, "REBIND_RUNNERS", nbest.fingerprint(link["source"]["runners"])
        )
        monkeypatch.setattr(inputs, "THIRD_GIT", fake.HEAD)
        monkeypatch.setattr(inputs.rate, "H90_GIT", fake.HEAD)
        monkeypatch.setitem(inputs.COUNTS, split, link["clips"])
        runner = exp.digest(exp.LAB / "experiment.py")
        monkeypatch.setitem(
            inputs.ctc_crops.RUNNERS, runner, exp.digest(exp.LAB / "measure.py")
        )
        monkeypatch.setattr(nbest, "PINS", dict.fromkeys(nbest.PINS, a.package_version))
        monkeypatch.setattr(nbest, "version", lambda _: a.package_version)

        def read(path, dtype):
            assert dtype == "float32"
            with wave.open(str(path), "rb") as f:
                return fake.Signal([0.0] * f.getnframes()), 16000

        monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
        a.inventory = a.root / "model.sha256"
        a.model = a.assets / "candidates" / inputs.MODEL
        a.inventory.write_text(
            "".join(
                f"{exp.digest(p)}  {p.relative_to(a.model)}\n"
                for p in sorted(a.model.rglob("*"))
                if p.is_file()
            )
        )
        monkeypatch.setattr(inputs, "MODEL_SHA", exp.digest(a.inventory))
        a.qwen = a.root / "third.jsonl"
        a.meta = a.qwen.with_suffix(".meta.json")
        fake.python_child(
            list(
                map(
                    str,
                    [
                        "python",
                        str(exp.LAB / "recognize.py"),
                        a.bank,
                        a.assets,
                        a.qwen,
                        "--engine",
                        "qwen3",
                        "--capture",
                        a.index.with_name("capture.jsonl"),
                        "--cpu-threads",
                        "2",
                        "--frozen",
                    ],
                )
            ),
            {},
            a,
        )
        rows = measure.rows_by_clip(a.qwen)
        for r in rows.values():
            r["reads"] = [dict(model_id=inputs.MODEL, text=QWEN)]
        fake.write(a.qwen, *rows.values())
        return a

    return create


def argv(a, output="report", rebind=True, receipts=()):
    args = [
        a.root / output,
        "--bank",
        a.bank,
        "--assets",
        a.assets,
        "--model",
        a.inventory,
        exp.digest(a.inventory),
        "--native",
        a.index,
        exp.digest(a.index),
        "--third",
        a.qwen,
        exp.digest(a.qwen),
        a.meta,
        exp.digest(a.meta),
    ]
    if rebind:
        args.extend(["--rebind", a.rebind, exp.digest(a.rebind), a.capture])
    if receipts:
        args.append("--receipts")
        for p in receipts:
            args.extend([p, exp.digest(p)])
    return list(map(str, args))


def invoke(args, code=0):
    folder = Path(args[0])
    status = lab.main(args)
    run = exp.read_json(folder / "run.json")
    assert status == code, run
    assert (
        run["production_authorized_by_report"]
        is run["executed_actions"]
        is run["measured_asr"]
        is False
    )
    assert not folder.stat().st_mode & 0o077
    assert all(not path.stat().st_mode & 0o077 for path in folder.iterdir())
    if code:
        assert set(folder.iterdir()) == {folder / "run.json"} and "lexical" not in run
    return run


def test_paired_paths_require_bound_evidence_and_only_shadow_changes(trial):
    a = trial()
    lexical = invoke(argv(a, "text", rebind=False))
    assert "synthetic_only" not in lexical and "simulation" not in lexical
    assert set(lexical["artifacts"]) == {"votes.jsonl"}
    report = invoke(argv(a))
    assert all(
        type(count) is int
        for count in report["lexical"]["secondary"]["turbo_qwen"].values()
    )
    original = exp.read_json(a.output / "reads.jsonl")
    for arm in ("optimistic", "strict"):
        rows = exp.read_json(a.root / "report" / (arm + ".synthetic.jsonl"))
        assert rows == dict(original, shadow=QWEN)
        assert rows["reads"][0]["text"] == TEXT and rows["command_tail"] == "quiet"
        assert report["synthetic_only"]["changes"][arm] == 1
    assert not a.calls


def receipts(a):
    accepted = []
    for arm in inputs.ARMS:
        source = (
            a.output / "reads.jsonl"
            if arm == "control"
            else a.root / "report" / (arm + ".synthetic.jsonl")
        )
        dest = a.root / (arm + ".receipts.jsonl")
        a.reject = arm == "control"
        fake.cargo(
            "synthetic_voice_decisions",
            dict(DECISIONS=source, RECEIPTS=dest, CONCURRENCY=1),
            a,
        )
        rows = measure.rows_by_clip(dest)
        values = measure.rows_by_clip(source)
        for key, r in rows.items():
            r.update(
                command_tail=values[key]["command_tail"], tail_checked=bool(r["posts"])
            )
        fake.write(dest, *rows.values())
        accepted.append(dest)
    return accepted


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_mock_comparison_is_independent_of_text_agreement_and_rechecks_negatives(
    trial, split
):
    a = trial(split)
    invoke(argv(a))
    files = receipts(a)
    result = invoke(argv(a, "paired", receipts=files))
    metrics = result["simulation"]
    assert not metrics["optimistic"]["eligible_for_more_lab_tests"]
    if split == "guard":
        assert metrics["strict"]["new_control_exposures"] == 1
        assert not metrics["strict"]["eligible_for_more_lab_tests"]
    elif split == "tune":
        assert metrics["strict"]["requests"] == dict(
            before=0, after=1, gained=1, lost=0
        )
        assert metrics["strict"]["eligible_for_more_lab_tests"]
    assert not a.calls


@pytest.mark.parametrize(
    "fault",
    [
        "input",
        "calls",
        "active_tail",
        "tail",
        "duplicate",
        "unknown",
        "proposal",
        "missing_read",
    ],
)
def test_cannot_credit_mismatched_or_unsafe_receipts(trial, fault):
    a = trial()
    invoke(argv(a))
    files = receipts(a)
    row = exp.read_json(files[-1])
    if fault == "input":
        row["input_sha256"] = exp.read_json(files[0])["input_sha256"]
    elif fault == "calls":
        row["llm_calls"] = 1
    elif fault == "active_tail":
        row["tail_checked"] = False
    elif fault == "tail":
        row["command_tail"] = "continued"
    elif fault == "duplicate":
        row["posts"] *= 2
    elif fault == "unknown":
        row["id"] = "guard-0-001-0"
    elif fault == "proposal":
        row["suggestion"] = "turn_on"
    else:
        row["missing_read"] = True
    fake.write(files[-1], row)
    blocked = fault in ("calls", "active_tail", "duplicate")
    run = invoke(argv(a, "paired", receipts=files), 0 if blocked else 2)
    if blocked:
        assert not run["simulation"]["strict"]["eligible_for_more_lab_tests"]


@pytest.mark.parametrize(
    "fault",
    [
        "native",
        "manifest",
        "model",
        "model_inventory",
        "tokenizer",
        "extra_token",
        "meta",
        "capture",
        "runner",
        "packages",
        "source",
        "cpu_threads",
        "prompt",
        "latency",
        "read",
        "confidence",
        "role",
        "role_type",
        "coordinates",
        "ordered",
        "duplicates",
        "pcm",
        "labels",
        "envelope",
        "rebind",
        "cache",
        "changed_bound",
        "new_shadow",
    ],
)
def test_fail_closed_on_tampering_even_with_a_fresh_observation_hash(trial, fault):
    a = trial(multi=True)
    if fault == "native":
        fake.write(
            a.index,
            exp.read_json(a.index) | {"capture": inputs.rate.H90 | {"threshold": 0.5}},
        )
    elif fault == "manifest":
        with (a.bank / "manifest.jsonl").open("ab") as f:
            f.write(b" ")
    elif fault in ("model", "model_inventory", "tokenizer", "extra_token"):
        p = {
            "model": a.model / "encoder.int8.onnx",
            "model_inventory": a.inventory,
            "tokenizer": a.model / "tokenizer/vocab.json",
            "extra_token": a.model / "tokenizer/extra",
        }[fault]
        p.write_bytes(b"changed")
    elif fault in (
        "meta",
        "capture",
        "runner",
        "packages",
        "source",
        "cpu_threads",
        "prompt",
    ):
        meta = exp.read_json(a.meta)
        if fault == "cpu_threads":
            meta["options"]["cpu_threads"] = 2.0
        elif fault == "prompt":
            meta["options"]["prompt"] = "synthetic"
        else:
            key = {"source": "git", "meta": "mode"}.get(fault, fault)
            meta[key] = "changed"
        fake.write(a.meta, meta)
    elif fault in ("rebind", "cache", "changed_bound", "new_shadow"):
        link = exp.read_json(a.rebind)
        if fault == "rebind":
            link["source"]["runners"].clear()
        elif fault == "cache":
            a.sidecar.write_bytes(b"bad")
        elif fault == "changed_bound":
            rows = measure.rows_by_clip(a.output / "reads.jsonl")
            next(iter(rows.values()))["reads"][0]["text"] = "Nexa"
            fake.write(a.output / "reads.jsonl", *rows.values())
            link["reads_sha256"] = exp.digest(a.output / "reads.jsonl")
        else:
            a.events[0]["clips"][0]["shadow"] = "Nexa"
            fake.write(a.capture, *a.events)
            link["capture_sha256"] = exp.digest(a.capture)
            fake.write(a.sidecar, a.report | {"capture_sha256": link["capture_sha256"]})
            link["cache_report_sha256"] = exp.digest(a.sidecar)
        fake.write(a.rebind, link)
    else:
        rows = list(measure.rows_by_clip(a.qwen).values())
        first = rows[0]
        if fault == "read":
            first["reads"] *= 2
        elif fault == "confidence":
            first["reads"][0]["avg_logprob"] = -0.1
        elif fault == "role":
            first["reads"][0]["model_id"] = "turbo"
        elif fault == "role_type":
            first["clip"] = False
        elif fault == "ordered":
            rows.reverse()
        elif fault == "duplicates":
            rows.append(first)
        elif fault == "coordinates":
            first["start"] += 1
        elif fault == "pcm":
            first["pcm_f32le_sha256"] = "0" * 64
        elif fault == "latency":
            first["latency_ms"] = True
        elif fault == "labels":
            first["admitted"] = True
        else:
            first["command_tail"] = "quiet"
        fake.write(a.qwen, *rows)
    invoke(argv(a), 2)
    assert not a.calls


def test_wrong_pin_and_denied_bank_rejected_before_loading_corpus(trial, monkeypatch):
    a = trial()
    paths = argv(a)
    paths[paths.index("--third") + 2] = "a" * 64
    assert invoke(paths, 2)["error"] == "invalid_pin"
    paths = argv(a, "denied")
    paths[paths.index("--bank") + 1] = str(a.root / "blind")
    monkeypatch.setattr(
        inputs.exp,
        "digest",
        lambda _p: pytest.fail("denied split should not be opened"),
    )
    assert invoke(paths, 2)["error"] == "unsupported_bank"


def test_verified_multi_publications_never_collapse_or_transfer_tail_flags(trial):
    a = trial(multi=True)
    result = invoke(argv(a))
    assert result["clips"] == 4 and result["lexical"]["secondary"]["wavs"] == 2
    strict = measure.rows_by_clip(a.root / "report" / "strict.synthetic.jsonl")
    for (_, i), r in strict.items():
        assert (r["shadow"], r["command_tail"]) == (
            (QWEN, "quiet") if i == 0 else ("fixture", "continued")
        )


def test_identical_inputs_cannot_explain_a_gain_or_loss(trial):
    a = trial()
    row = exp.read_json(a.qwen)
    row["reads"][0]["text"] = "Nexa, no prendas la luz"
    fake.write(a.qwen, row)
    lexical = invoke(argv(a))
    assert lexical["synthetic_only"]["changes"] == {"optimistic": 0, "strict": 0}
    files = receipts(a)
    outcome = invoke(argv(a, "paired", receipts=files))["simulation"]["strict"]
    assert (
        outcome["changed_without_edit"] == 1
        and not outcome["eligible_for_more_lab_tests"]
    )


def test_changed_during_analysis_never_publishes_simulator_input(trial, monkeypatch):
    a = trial()
    old = report.lexical

    def late(*args):
        result = old(*args)
        with a.meta.open("ab") as dest:
            dest.write(b" ")
        return result

    monkeypatch.setattr(report, "lexical", late)
    invoke(argv(a), 2)
