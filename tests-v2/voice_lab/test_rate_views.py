"""Fixed signal checks plus native and name-control CLI tests with dummy decoders."""

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import contrast_names as plain
import experiment as exp
import measure
import name_controls as nc
import nbest
import pytest
import rate_views as rate
import recognize
import test_experiment
import test_name_controls
import test_nbest

cli = test_experiment.cli
native_source = test_nbest.trial
control_bank = test_name_controls.frozen
ORIGINAL_SOURCE = nc.source


@pytest.mark.parametrize("down", [47, 53])
@pytest.mark.parametrize("length", [1, 17, 50, 117])
def test_polyphase_matches_symmetric_zero_insertion_convolution(down, length):
    np = pytest.importorskip("numpy")
    original = np.random.default_rng(5).uniform(-0.8, 0.8, length).astype("f4")
    before = original.copy()
    result, clipped = rate.transform(original, down)
    radius = 48 * max(50, down)
    taps = np.sinc(np.arange(-radius, radius + 1) / max(50, down))
    taps *= np.kaiser(len(taps), 10)
    taps *= 50 / taps.sum()
    zero = np.zeros(length * 50)
    zero[::50] = original
    ref = np.convolve(zero, taps)[radius : radius + len(zero) : down]
    assert (
        result.dtype == np.float32 and len(result) == (length * 50 + down - 1) // down
    )
    assert clipped == np.count_nonzero(np.abs(ref) > 1)
    assert np.array_equal(original, before)
    np.testing.assert_allclose(result, np.clip(ref, -1, 1), atol=5e-8, rtol=0)
    assert np.array_equal(result, rate.transform(original, down)[0])


@pytest.mark.parametrize("down", [47, 53])
def test_tones_use_specified_speed_with_anti_aliasing_and_explicit_clipping(down):
    np = pytest.importorskip("numpy")
    for hz in [300, 1000, 3500, 6500, 7980]:
        omega = 2 * np.pi * hz / 16000
        signal = 0.5 * np.sin(omega * np.arange(16000))
        transformed, clips = rate.transform(signal.astype("f4"), down)
        assert clips == 0
        reference = 0.5 * np.sin(omega * np.arange(len(transformed)) * down / 50)
        if hz < 7000:
            assert np.max(abs(transformed[100:-100] - reference[100:-100])) < 4e-6
        elif down == 53:
            assert np.std(transformed[100:-100]) < 0.001
    data = np.repeat(np.array([-1, 1], dtype="f4"), 640)
    out, clips = rate.transform(data, down)
    assert clips > 0 and np.max(np.abs(out)) <= 1


def test_no_unregistered_rate_invalid_signal_or_silent_sanitization():
    np = pytest.importorskip("numpy")
    with pytest.raises(exp.Invalid, match="unknown_rate"):
        rate.transform(np.ones(50, dtype="f4"), 50)
    for signal in ([], [np.nan], [-1.01], [np.inf], [[1.0]]):
        with pytest.raises(exp.Invalid, match="invalid_input_pcm"):
            rate.transform(np.array(signal, dtype="f4"), 47)


def votes(reference, *texts):
    return rate.ballot(
        {"text": reference},
        {k: {"read": {"text": t}} for k, t in zip(rate.VIEWS, texts, strict=True)},
    )


def test_two_of_three_is_not_an_alias_or_splice():
    ref = "Nexa, no prendas la luz"
    item = votes(ref, "Nexa, no prendas la luz", "Nexa, la luz", "Nexo, prendé la luz")
    assert item["name_votes"] == 2
    assert not item["nonempty_text_agreement"]
    flags = item["flags"]["two_of_three"]
    assert flags["name"] and flags["same_polarity"] and flags["lost_all_negatives"]
    assert not flags["name_and_unnegated_switch"] and not flags["exact_text"]
    other = votes(ref, ref, "Nexas, prendé", "Dexa, prendé")
    assert other["name_votes"] == 1 and not other["flags"]["two_of_three"]["name"]


def test_duplicate_negation_position_and_verb_direction_are_separate():
    ref = {"text": "No, no le dije Nexa, prendé el velador"}
    row = rate.observations(ref, "Nexa, no apagues el velador")
    assert row["opposite_polarity"] and not row["negative_before_name"]
    assert not row["negative_sequence"] and not row["lost_all_negatives"]
    assert rate.observations(ref, "No Nexa, prendé")["negative_before_name"]
    assert rate.observations(ref, "Nexa, prendé y apagá")["mixed_polarity"]
    assert rate.observations(ref, "Nexa, aprendé")["missing_switch"]
    assert rate.observations(ref, "Nexa, prendé")["named_after_losing_negatives"]
    assert rate.observations({"text": "Nexa, apagá"}, "Nexa, nunca apagues")[
        "added_negative"
    ]
    assert rate.polarity(measure.words("está prendida o apagada")) == "none"
    mixed = rate.observations(
        {"text": "Nexa, prendé o apagá la luz"}, "Nexa, apagá la luz"
    )
    assert mixed["collapsed_switch_choice"] and "same_polarity" not in mixed


def test_direction_of_change_and_denominators():
    phrase = "Nexa, apagá la luz"
    rows = [
        {"ballot": votes(phrase, phrase, "Nexa prendé la luz", "Nexo apaga la luz")},
        {"ballot": votes(phrase, "Nexo prendé", phrase, phrase)},
    ]
    pairs = rate.paired(rows)
    assert pairs["exact_text"]["neutral"] == 1
    assert pairs["exact_text"]["two_of_three"] == {"hits": 1, "gained": 1, "lost": 1}
    assert pairs["name"]["two_of_three"] == {"hits": 2, "gained": 1, "lost": 0}
    assert pairs["opposite_polarity"]["slow"] == {"hits": 1, "gained": 1, "lost": 1}


@pytest.mark.parametrize("group,i", [("negation", 0), ("quote", 4)])
def test_lost_prefix_cannot_be_credited_as_a_command_or_intact_false_positive(group, i):
    rows = []
    for view in nc.LEAD_VIEWS:
        ref = rate.control_labels(
            dict(group=group, view=view, ending=0, id=f"controls-0-0-lead-{i}-{view}")
        )
        assert not ref["request"]
        same = {"read": {"text": "Nexa, " + nc.ENDINGS[0]}}
        item = rate.ballot(ref, dict.fromkeys(rate.VIEWS, same))
        if view in ("removed", "partial"):
            assert ref["text"] is None and ref["named"] is None
            assert "exact_text" not in item["flags"]["neutral"]
        rows.append({"reference": ref, "ballot": item})
    report = rate.control_metrics(rows)
    assert report["intact_noninitial"]["cases"] == 2
    assert report["names"]["two_of_three"]["intact_false_initial_name"] == measure.rate(
        2, 2
    )
    assert (
        report["groups"][group + "_removed"]["exact_addressed_switch"]["neutral"] == 1
    )
    opposite = rate.observations(ref, "Nexa apagá la luz del living")
    assert opposite["opposite_addressed_switch"] and opposite["opposite_polarity"]


def test_missing_reads_and_extra_publications_cannot_change_request_count():
    ref = {
        "request": True,
        "named": True,
        "text": "Nexa prendé",
        "leading_speech_cut": True,
    }
    views = dict.fromkeys(
        rate.VIEWS, {"read": {"text": ref["text"]}, "latency_ms": 1, "cpu_ms": 2}
    )
    rows = [
        {
            "id": "a",
            "clip": i,
            "reference": ref,
            "views": views,
            "sha256": "fake",
            "ballot": rate.ballot(ref, views),
        }
        for i in (0, 1)
    ]
    result = rate.native_metrics(
        rows, dict.fromkeys(("a", "b"), ref | {"sha256": "fake"})
    )
    assert result["requests_not_delivered"] == 1
    assert result["requests"]["cases"] == result["extra_clips"]["cases"] == 1
    assert result["two_of_three_all"]["exact_text"] == measure.rate(1, 2)
    assert result["asr"]["slow"]["wer_including_misses_pct"] == 50


@pytest.fixture
def h90(native_source, monkeypatch):
    np = pytest.importorskip("numpy")
    s = native_source
    s.hypothesis = test_nbest.PHRASE
    s.run(
        "--probe",
        s.assets / "models/wakeword/extra.onnx",
        "--probe-min",
        "0.90",
        name="native",
    )
    meta = exp.read_json(s.native)
    assert meta["capture"].pop("settle_ms") == 0  # a332f34e predates this option.
    s.native.write_text(json.dumps(meta))
    monkeypatch.setattr(rate, "H90_GIT", meta["source"]["git"])
    monkeypatch.setattr(
        rate, "H90_MODELS", {k: meta["models"][k]["sha256"] for k in rate.H90_MODELS}
    )
    monkeypatch.setitem(rate.ctc_crops.BANKS, "tune", meta["bank"]["manifest_sha256"])
    monkeypatch.setitem(
        rate.ctc_crops.RUNNERS,
        exp.digest(exp.LAB / "experiment.py"),
        exp.digest(exp.LAB / "measure.py"),
    )
    monkeypatch.setattr(
        sys.modules["soundfile"],
        "read",
        lambda *a, **k: (np.zeros(12800, dtype="f4"), 16000),
    )
    monkeypatch.setattr(rate, "version", lambda k: s.package_version)

    def fake(opts):
        assert not opts.hints and opts.vocabulary is None and opts.prompt is None
        assert opts.precision == "float16" and not opts.vad and opts.beam == 5
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert not any(k.startswith("NEXA_") for k in os.environ)

        def read(pcm):
            s.decodes.append(len(pcm))
            if s.mutation:
                s.mutation()
            return test_nbest.transcript(test_nbest.PHRASE)

        return read

    monkeypatch.setattr(plain, "decoder", fake)

    def invoke(code=0, pin=None):
        args = [
            s.bank,
            s.assets,
            s.out,
            "--native",
            s.native,
            pin or exp.digest(s.native),
        ]
        status = rate.main(list(map(str, args)))
        report = exp.read_json(s.out / "run.json")
        assert status == code, report
        return report

    s.invoke = invoke
    return s


def test_authenticated_native_archived_read_is_retained_literally_and_never_repeated(
    h90,
):
    s = h90
    run = s.invoke()
    assert s.decodes == [math.ceil(12800 * 50 / d) for d in (47, 53)]
    assert run["state"] == "complete" and run["rows"] == 1
    before = exp.read_json(s.native.with_name("reads.jsonl"))
    path = s.out / "views.jsonl"
    row = exp.read_json(path)
    assert row.pop("row_sha256") == nbest.fingerprint(row)
    assert row["input"]["original_row_sha256"] == nbest.fingerprint(before)
    assert row["views"]["neutral"] == dict(
        read=before["reads"][0],
        latency_ms=before["latency_ms"],
        cpu_ms=before["cpu_ms"],
    )
    assert run["views_sha256"] == exp.digest(path)
    assert row["protocol_sha256"] == nbest.fingerprint(run["protocol"])
    assert not run["production_authorized_by_report"]
    assert run["timing"]["archived_neutral_ms"]["p50"] == before["latency_ms"]
    assert run["timing"]["additional_serial_ms"]["n"] == 1
    assert row["ballot"]["name_votes"] == 3
    assert s.out.stat().st_mode & 0o777 == 0o700
    assert path.stat().st_mode & 0o777 == 0o600
    s.invoke(2)
    assert len(s.decodes) == 2


@pytest.mark.parametrize(
    "key", ["no_speech_prob", "compression_ratio", "avg_logprob", "model_id", "text"]
)
def test_bad_read_never_yields_a_vote(key):
    invalid = [None, False, ""]
    if key not in ("text", "model_id"):
        invalid.extend([float("nan"), float("inf")])
    if key == "no_speech_prob":
        invalid.extend([-0.1, 1.1])
    if key == "text":
        invalid.remove("")  # Empty is a valid failed recognition.
    for value in invalid:
        with pytest.raises(exp.Invalid, match="invalid_read"):
            rate.check_read(
                {
                    "read": test_nbest.transcript() | {key: value},
                    "latency_ms": 1,
                    "cpu_ms": 2,
                }
            )


def test_swapped_output_or_neutral_change_rejected_independently(h90):
    run = h90.invoke()
    row = exp.read_json(h90.out / "views.jsonl")
    expected = row["input"] | {"neutral": row["views"]["neutral"].copy()}
    rate.verify_row(row, expected, run["protocol_sha256"], 0)
    with pytest.raises(exp.Invalid, match="unpaired_output"):
        rate.verify_row(row, expected, run["protocol_sha256"], 1)
    row["views"]["neutral"]["latency_ms"] += 1
    with pytest.raises(exp.Invalid, match="unpaired_output"):
        rate.verify_row(row, expected, run["protocol_sha256"], 0)


@pytest.mark.parametrize(
    "problem",
    [
        "pin",
        "wave",
        "reads",
        "capture",
        "trigger",
        "probe",
        "runner",
        "source",
        "gpu",
        "model",
    ],
)
def test_changed_reference_cannot_reach_decoder(h90, monkeypatch, problem):
    s = h90
    meta = exp.read_json(s.native)
    if problem == "wave":
        next(s.bank.glob("*.wav")).write_bytes(b"changed")
    elif problem in ("reads", "capture"):
        s.native.with_name(problem + ".jsonl").write_bytes(b"changed")
    elif problem == "trigger":
        meta["capture"]["probe_min"] = 0.55
    elif problem == "probe":
        meta["models"]["probe"]["sha256"] = "a" * 64
    elif problem == "runner":
        meta["source"]["runners"]["tests-v2/voice_lab/recognize.py"] = "f" * 64
    elif problem == "source":
        meta["source"]["git"] = "c" * 40
    elif problem == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif problem == "model":
        (s.assets / "models" / nbest.MODEL / "model.bin").write_bytes(b"changed")
    s.native.write_text(json.dumps(meta))
    result = s.invoke(2, "f" * 64 if problem == "pin" else None)
    assert result["state"] == "error" and "result" not in result
    assert not s.decodes


def test_no_success_if_weights_change_during_measurement(h90):
    def mutate():
        (h90.assets / "models" / nbest.MODEL / "model.bin").write_bytes(b"changed")

    h90.mutation = mutate
    run = h90.invoke(2)
    assert run["error"] == "changed_during_run"
    assert len(h90.decodes) == 2


@pytest.fixture
def plain_controls(control_bank, tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    bank = Path(control_bank[1])
    assets = test_experiment.assets(tmp_path / "assets")
    output = tmp_path / "plain"
    monkeypatch.setattr(nc, "source", ORIGINAL_SOURCE)
    monkeypatch.setattr(
        exp, "version", lambda cmd: "a" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setitem(
        sys.modules, "psutil", NS(Process=lambda: NS(memory_info=lambda: NS(rss=2048)))
    )
    monkeypatch.setattr(recognize, "gpu_mib", lambda: None)
    for module in (plain, rate):
        monkeypatch.setattr(
            module, "version", lambda name: nbest.PINS.get(name, "fake")
        )
    monkeypatch.setattr(
        plain,
        "decoder",
        lambda opts: lambda pcm: test_nbest.transcript("Nexa, " + nc.ENDINGS[0]),
    )
    assert (
        plain.main(
            [
                str(bank),
                str(assets),
                str(output),
                "--sha256",
                control_bank[6],
                "--profile",
                "plain",
            ]
        )
        == 0
    )
    s = NS(
        bank=bank,
        assets=assets,
        out=tmp_path / "views",
        archive=output / "run.json",
        reads=output / "reads.jsonl",
        calls=[],
    )

    def decoder(opts):
        assert opts.vocabulary is None and not opts.hints and not opts.vad

        def decode(pcm):
            s.calls.append(len(pcm))
            return test_nbest.transcript("No le dije Nexa, " + nc.ENDINGS[0])

        return decode

    monkeypatch.setattr(plain, "decoder", decoder)

    def invoke(status=0):
        code = rate.main(
            [
                str(bank),
                str(assets),
                str(s.out),
                "--plain",
                str(s.archive),
                exp.digest(s.archive),
            ]
        )
        run = exp.read_json(s.out / "run.json")
        assert code == status, run
        return run

    s.invoke = invoke
    return s


def test_plain_controls_pairing_and_stratification(plain_controls):
    s = plain_controls
    run = s.invoke()
    assert run["rows"] == 44 and len(s.calls) == 88
    result = run["result"]
    assert result["intact_noninitial"]["cases"] == 21
    assert result["names"]["neutral"]["intact_false_initial_name"] == measure.rate(
        21, 21
    )
    assert result["names"]["two_of_three"]["intact_false_initial_name"] == measure.rate(
        0, 21
    )
    assert result["groups"]["negation_removed"]["cases"] == 3
    assert result["groups"]["quote_partial"]["cases"] == 3
    assert result["groups"]["rival_whole"]["cases"] == 9
    assert "requests" not in result
    saved = list(map(json.loads, (s.out / "views.jsonl").read_text().splitlines()))
    before = list(map(json.loads, s.reads.read_text().splitlines()))
    for i, (item, original) in enumerate(zip(saved, before, strict=True)):
        assert item["input"]["original_row_sha256"] == nbest.fingerprint(original)
        assert item["views"]["neutral"]["read"] == original["read"]
        assert not item["input"]["reference"]["request"]
        assert item["order"] == (["fast", "slow"] if i % 2 else ["slow", "fast"])


@pytest.mark.parametrize(
    "problem",
    [
        "schema",
        "profile",
        "options",
        "runner",
        "package",
        "removed",
        "reordered",
        "crossed",
        "pcm",
        "summary",
        "model",
        "wave",
    ],
)
def test_controls_reject_corrupted_or_improperly_matched_archives(
    plain_controls, problem
):
    s = plain_controls
    prior = exp.read_json(s.archive)
    records = list(map(json.loads, s.reads.read_text().splitlines()))
    if problem == "schema":
        prior["schema"] = "other"
    elif problem == "profile":
        prior["profile"] = "hints"
    elif problem == "options":
        prior["options"]["vocabulary"] = "not allowed"
    elif problem == "runner":
        prior["source"]["runners"]["tests-v2/voice_lab/contrast_names.py"] = "0" * 64
    elif problem == "package":
        prior["versions"]["ctranslate2"] = "1"
    elif problem == "removed":
        records.pop()
    elif problem == "reordered":
        records.reverse()
    elif problem == "crossed":
        records[0]["group"] = "other"
    elif problem == "pcm":
        records[0]["pcm16_sha256"] = "0" * 64
    elif problem == "summary":
        prior["result"] = {}
    elif problem == "model":
        prior["models"][nbest.MODEL]["sha256"] = "0" * 64
    elif problem == "wave":
        next(s.bank.glob("*.wav")).write_bytes(b"invalid")
    s.reads.write_text("".join(json.dumps(r) + "\n" for r in records))
    prior["reads_sha256"] = exp.digest(s.reads)
    s.archive.write_text(json.dumps(prior))
    run = s.invoke(2)
    assert run["state"] == "error" and "result" not in run and not s.calls
