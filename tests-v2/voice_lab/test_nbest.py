"""Synthetic GPU-free tests using the native CLI fixture and CT2 doubles."""

import json
import os
import sys
import wave
from dataclasses import dataclass
from types import SimpleNamespace as NS

import corpus
import experiment as exp
import measure
import nbest as nb
import pytest
import recognize
import test_experiment as native
from test_experiment import Signal, bank, write

cli = native.cli

PHRASE = corpus.phrases("tune")[0][0]
TEXTS = ["Nexo, prendé la luz", "Nexa, apagá la luz", PHRASE, PHRASE, "No, Nexa"]
TOKENIZER = NS(sot_sequence=(7, 8, 9), decode=lambda ids: TEXTS[ids[0]] if ids else "")


def result():
    return NS(
        sequences_ids=[[i, 99] for i in range(5)],
        scores=[-0.1, -0.100125, -0.2, -0.2, -0.7],
        no_speech_prob=0.03,
    )


def unpack():
    return nb.unpack(result(), TOKENIZER, 1)


def test_real_order_ties_and_score_units():
    hypotheses = unpack()["hypotheses"]
    assert [h["text"] for h in hypotheses] == TEXTS
    assert hypotheses[2]["token_ids_sha256"] != hypotheses[3]["token_ids_sha256"]
    assert hypotheses[1]["avg_logprob"] == pytest.approx(-0.100125 * 2 / 3)
    item = nb.classify(hypotheses, PHRASE)
    assert item["name_rank"] == 2 and item["phrase_rank"] == 3
    assert item["unique_normalized"] == 4
    assert item["name_margin"] == pytest.approx(-0.000125)
    assert item["name_gap"] == pytest.approx(0.000125)
    assert item["phrase_gap"] == pytest.approx(0.1)
    assert nb.distribution([None, item["name_margin"]])["p50"] == -0.000125
    assert nb.distribution([None])["p50"] is None


@pytest.mark.parametrize(
    "text",
    ["Nexas", "Nexia", "Anexa", "Alexa", "Nexo", "Nexus", "Neksa", "No, Nexa", ""],
)
def test_no_alias_or_later_mention(text):
    assert not nb.initial(text)
    assert nb.initial("¡NEXA!")


@pytest.mark.parametrize(
    "change",
    [
        dict(scores=[]),
        dict(sequences_ids=[]),
        dict(scores=[0, -1, -2, -1, -4]),
        dict(scores=[0, 0, 0, 0, float("nan")]),
        dict(scores=[float("inf")] * 5),
        dict(no_speech_prob=float("nan")),
        dict(sequences_ids=[[-1]] * 5),
    ],
)
def test_no_fabricated_hypotheses(change):
    raw = result()
    vars(raw).update(change)
    with pytest.raises(nb.Invalid):
        nb.unpack(raw, TOKENIZER, 1)


def test_probe_only_requests_more_hypotheses():
    responses = [result()]
    calls = []

    def generate(*args, **kwargs):
        calls.append((args, kwargs))
        return responses

    probe = nb.GenerateProbe(NS(generate=generate, is_multilingual=True), TOKENIZER)
    kwargs = dict(nb.GENERATE, max_length=448, suppress_tokens=[-1])
    prompt = [list(TOKENIZER.sot_sequence)]
    assert probe.is_multilingual
    assert probe.generate("encoder", prompt, **kwargs) is responses
    assert calls == [(("encoder", prompt), {**kwargs, "num_hypotheses": 5})]
    assert len(probe.windows) == 1
    assert probe.windows[0]["hypotheses"] == unpack()["hypotheses"]
    assert len(probe.windows[0]["generation_sha256"]) == 64
    with pytest.raises(nb.Invalid):
        probe.generate("encoder", [[77] + prompt[0]], **kwargs)
    for change in ({"num_hypotheses": 1}, {"beam_size": 3}, {"return_scores": False}):
        with pytest.raises(nb.Invalid):
            probe.generate("encoder", prompt, **(kwargs | change))
    assert len(calls) == 1


def test_actual_loader_uses_local_worker_unchanged(monkeypatch, tmp_path):
    @dataclass
    class Final:
        text: str

    calls = []

    def whisper(path, **kwargs):
        assert path == str(tmp_path / "models" / nb.MODEL)
        assert kwargs == dict(
            device="cuda",
            device_index=0,
            compute_type="float16",
            cpu_threads=2,
            local_files_only=True,
        )
        backend = NS(
            device="cuda",
            compute_type="float16",
            is_multilingual=True,
            generate=lambda *a, **kw: [result()],
        )
        return NS(model=backend, hf_tokenizer="hf")

    def tokenize(model, multi, language, task):
        assert (model, multi, language, task) == ("hf", True, "es", "transcribe")
        return TOKENIZER

    def transcribe(model, pcm, options, name):
        assert name == nb.MODEL
        assert vars(options) == dict(
            language="es",
            beam_size=5,
            vad_filter=False,
            initial_prompt=None,
            hotwords=None,
        )
        calls.append(pcm)
        for _ in range(pcm):
            model.model.generate(
                "encoder", [list(TOKENIZER.sot_sequence)], **nb.GENERATE
            )
        return Final("")  # Simulated downstream silence filtering.

    slot = NS(
        __file__=nb.exp.ROOT / nb.WORKER,
        TranscribeOptions=NS,
        transcribe_blocking=transcribe,
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=whisper))
    monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", NS(Tokenizer=tokenize))
    monkeypatch.setitem(sys.modules, "nexa_ml", NS(whisper_slot=slot))
    decode = nb.load_decoder(tmp_path, 2)
    _, double = decode(2)
    read, single = decode(1)
    assert len(double) == 2 and len(single) == 1
    assert read == {"text": ""}
    with pytest.raises(nb.Invalid, match="missing_generation"):
        decode(0)
    assert calls == [2, 1, 0]


def transcript(text=TEXTS[0]):
    return dict(
        text=text,
        avg_logprob=-0.2,
        no_speech_prob=0.01,
        compression_ratio=1.1,
        model_id=nb.MODEL,
    )


def test_oracle_does_not_promote_a_second_clip_or_splice_windows():
    cases = {
        k: dict(
            request=k in ("first", "lost", "multi"), named=k != "negative", text=PHRASE
        )
        for k in ("first", "lost", "multi", "named", "negative")
    }

    def observation(before=TEXTS[0], after=TEXTS[0], windows=1):
        return nb.observe(
            {},
            cases["first"],
            {"reads": [transcript(before)]},
            transcript(after),
            [unpack()] * windows,
            "protocol",
        )

    rows = {
        ("first", 0): observation(),
        ("first", 1): observation(),
        ("multi", 0): observation(windows=2),
        ("named", 0): observation(before="", after=""),
        ("negative", 0): observation(before="other"),
        ("negative", 1): observation(),
    }
    assert rows["multi", 0]["oracle"] is None
    assert rows["named", 0]["parity"]["text"]
    raw = nb.oracle(cases, rows, aligned=False)
    assert raw["requests"]["published"] == 2
    assert raw["requests"]["first_eligible"] == 1
    top = raw["requests"]["topk"]
    assert top["1"]["first_name"]["hits"] == 0
    assert top["2"]["first_name"]["hits"] == 1
    assert top["2"]["first_phrase"]["hits"] == 0
    assert top["5"]["first_phrase"]["hits"] == 1
    assert top["5"]["first_phrase_all"] == measure.rate(1, 3)
    assert raw["unnamed_controls"]["topk"]["5"]["first_name"] == measure.rate(1, 1)
    assert raw["named_nonorders"]["first_eligible"] == 1
    paired = nb.oracle(cases, rows, aligned=True)
    assert paired["named_nonorders"]["first_eligible"] == 0
    assert paired["unnamed_controls"]["first_eligible"] == 0
    assert paired["unnamed_controls"]["topk"]["5"]["any_clip_name"] == measure.rate(
        1, 1
    )


@pytest.fixture
def trial(cli, monkeypatch):
    """Exercise frozen_reference, real PCM reconstruction and all hashes in the CLI."""
    cli.bank.rename(cli.root / "tune")
    cli.bank = cli.root / "tune"
    cli.decodes = []
    cli.mutation = None

    def load(assets, threads):
        assert assets == cli.assets and threads == 2
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert not any(k.startswith("NEXA_") for k in os.environ)

        def decode(pcm):
            cli.decodes.append(len(pcm))
            if cli.mutation:
                cli.mutation()
            return transcript(), [unpack()]

        return decode

    def read(path, dtype):
        assert dtype == "float32"
        with wave.open(str(path), "rb") as f:
            assert not any(f.readframes(f.getnframes()))
            return Signal([0.0] * f.getnframes()), 16000

    monkeypatch.setitem(sys.modules, "soundfile", NS(read=read))
    monkeypatch.setattr(nb, "load_decoder", load)
    monkeypatch.setattr(nb, "version", lambda name: cli.package_version)
    monkeypatch.setattr(nb, "PINS", dict.fromkeys(nb.PINS, cli.package_version))
    monkeypatch.setattr(recognize, "gpu_mib", lambda: 1024)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    cli.native = cli.root / "native" / "run.json"
    cli.out = cli.root / "diagnostic"

    def run(code=0, sha=None):
        args = [
            cli.bank,
            cli.assets,
            cli.out,
            "--native",
            cli.native,
            sha or exp.digest(cli.native),
        ]
        assert nb.main(list(map(str, args))) == code
        assert cli.out.stat().st_mode & 0o777 == 0o700
        assert all(not p.stat().st_mode & 0o077 for p in cli.out.iterdir())
        return exp.read_json(cli.out / "run.json")

    cli.diagnose = run
    return cli


def test_native_multiple_crops_exact_pcm_and_top1_parity(trial):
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
            write(path, row)

    trial.mutate = multiple
    trial.hypothesis = TEXTS[0]
    trial.run(name="native", code=3)
    report = trial.diagnose()
    assert not report["production_authorized_by_report"]
    assert report["state"] == "complete"
    assert report["result"]["parity"]["text"] == measure.rate(2, 2)
    top = report["result"]["aligned_oracle"]["requests"]["topk"]
    assert top["2"]["first_name"] == measure.rate(1, 1)
    assert top["5"]["first_phrase"] == measure.rate(1, 1)
    assert report["result"]["extra_clips"] == 1
    assert trial.decodes == [11520, 10240]
    assert report["gpu_sample_max_mib"] == 1024
    assert report["protocol_sha256"] == nb.fingerprint(report["protocol"])
    assert report["protocol"]["native"]["run_sha256"] == exp.digest(trial.native)
    output = trial.out / "nbest.jsonl"
    assert report["artifacts"][output.name] == exp.digest(output)
    for row in measure.rows_by_clip(output).values():
        assert row.pop("row_sha256") == nb.fingerprint(row)
        assert row["protocol_sha256"] == report["protocol_sha256"]
        assert row["pcm_f32le_sha256"] == recognize.pcm_digest([0] * row["samples"])
        assert len(row["reads"]) == 1
        assert not {"admitted", "posts", "confirmed", "score"}.intersection(row)
    trial.diagnose(2)
    assert trial.decodes == [11520, 10240]


def test_unnamed_negative_remains_in_the_beam_comparison(trial, monkeypatch):
    index = next(
        i for i, pair in enumerate(corpus.phrases("guard")) if not nb.initial(pair[0])
    )
    trial.bank = bank(trial.root / "guard", "guard", index)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {f"guard-0-{index:03}-0"})
    trial.run(name="native")
    result = trial.diagnose()["result"]
    assert result["parity"]["text"]["hits"] == 0
    controls = result["raw_oracle"]["unnamed_controls"]
    assert controls["topk"]["1"]["first_name"] == measure.rate(0, 1)
    assert controls["topk"]["2"]["first_name"] == measure.rate(1, 1)
    assert result["aligned_oracle"]["unnamed_controls"]["first_eligible"] == 0


def test_missing_capture_is_not_a_negative_or_a_read(trial):
    trial.silent = True
    trial.run(name="native")
    run = trial.diagnose()
    assert run["load_ms"] is None and trial.decodes == []
    assert run["result"]["asr"]["no_read"] == 1
    assert run["result"]["parity"]["text"] == measure.rate(0, 0)
    top = run["result"]["raw_oracle"]["requests"]["topk"]["5"]
    assert top["first_name_all"] == measure.rate(0, 1)
    assert top["first_name"] == measure.rate(0, 0)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("gpu", "gpu_0_required"),
        ("pin", "native_sha256"),
        ("manifest", "unsupported_bank"),
        ("reads", "frozen_artifact_changed"),
        ("capture", "frozen_artifact_changed"),
        ("worker", "runner_mismatch"),
        ("package", "package_mismatch"),
        ("weights", "model_mismatch"),
        ("prompt", "decoder_mismatch"),
        ("beam", "decoder_mismatch"),
        ("engine", "decoder_mismatch"),
        ("pcm", "frozen_pcm_mismatch"),
        ("split", "unsupported_bank"),
    ],
)
def test_changed_or_unsupported_inputs_fail_before_ct2(
    trial, monkeypatch, change, reason
):
    opts = {"prompt": ["--hints"], "beam": ["--beam", "3"]}.get(change, [])
    trial.run(*opts, name="native", engine="large" if change == "engine" else "turbo")
    if change == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    if change == "manifest":
        with (trial.bank / "manifest.jsonl").open("a") as f:
            f.write(" ")
    if change in {"reads", "capture"}:
        with trial.native.with_name(change + ".jsonl").open("a") as f:
            f.write(" ")
    if change == "worker":
        current = exp.read_json(trial.native)
        current["source"]["runners"][nb.WORKER] = "1" * 64
        trial.native.write_text(json.dumps(current))
    if change == "package":
        monkeypatch.setattr(nb, "version", lambda _: "new")
    if change == "weights":
        (trial.assets / "models" / nb.MODEL / "tokenizer.json").write_text("changed")
    if change == "pcm":

        def fake_read(*args, **kwargs):
            return Signal([0.1] * 12800), 16000

        monkeypatch.setattr(sys.modules["soundfile"], "read", fake_read)
    if change == "split":
        trial.bank = trial.root / "unused"
    report = trial.diagnose(2, "0" * 64 if change == "pin" else None)
    assert report["error"] == reason
    assert trial.decodes == []
    assert "result" not in report


@pytest.mark.parametrize("change", ["model", "native", "runner", "exception"])
def test_recheck_source_and_inputs_on_completion_and_hide_errors(
    trial, monkeypatch, capsys, change
):
    trial.run(name="native")

    def alter():
        if change == "model":
            (trial.assets / "models" / nb.MODEL / "model.bin").write_text("modified")
        if change == "native":
            trial.native.write_text("{}")
        if change == "runner":
            source = nb.source()
            source["git"] = "f" * 40
            monkeypatch.setattr(nb, "source", lambda: source)
        if change == "exception":
            raise RuntimeError("uncontrolled error text")

    trial.mutation = alter
    report = trial.diagnose(2)
    assert trial.decodes == [12800]
    assert report["state"] == "error" and "result" not in report
    assert "uncontrolled error text" not in json.dumps(report) + str(
        capsys.readouterr()
    )


def test_no_fallback_to_second_read_or_weighted_top1():
    before = {"reads": [transcript(PHRASE), transcript(TEXTS[0])]}
    row = nb.observe({}, {"text": PHRASE}, before, transcript(), [unpack()], "protocol")
    assert row["native_text"] == PHRASE
    assert not row["parity"]["words"]
    assert row["reads"][0]["text"] == TEXTS[0]
    assert row["oracle"]["phrase_rank"] == 3
