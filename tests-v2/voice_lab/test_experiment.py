"""Synthetic subprocess contract tests. No models, native builds, servers or audio packages."""

import hashlib
import io
import json
import os
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import challenge
import corpus
import experiment as exp
import measure
import pytest
import recognize

HEAD = "a" * 40


def write(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def bank(root, split, index=0):
    """One registered phrase in a silent WAV. It never reaches a real model."""
    root.mkdir()
    key = f"{split}-0-{index:03}-0"
    wav = root / (key + ".wav")
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(2 * 12800))
    name, speaker, speed = corpus.VOICES[split][0]
    text, label = corpus.phrases(split)[index]
    write(
        root / "manifest.jsonl",
        dict(
            schema="nexa-synthetic-v1",
            id=key,
            split=split,
            room="escritorio",
            text=text,
            named=text.startswith("Nexa, "),
            expected=label,
            request=label != "none",
            action=label in corpus.EFFECTS,
            voice=name,
            voice_sha256=corpus.VOICE_HASHES[name],
            speaker=speaker,
            length_scale=speed,
            profile="near",
            onset=5120,
            end=7680,
            samples=12800,
            sha256=corpus.digest(wav),
        ),
    )
    return root


def assets(root):
    files = [
        "models/wakeword/nexa.onnx",
        "models/wakeword/melspectrogram.onnx",
        "models/wakeword/embedding_model.onnx",
        "models/vad/silero_vad.onnx",
        "models/wakeword/extra.onnx",
        "candidates/vosk-model-small-es-0.42/misc",
        "candidates/ggml-large-v3-turbo-q5_0.bin",
        "bridge.so",
        "ort.so",
    ]
    files += [
        "models/stt/" + exp.PARAKEET + "/" + k
        for k in (
            "nemo128.onnx",
            "vocab.txt",
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
        )
    ]
    files += [
        f"models/{model}/{k}"
        for model in exp.WHISPER.values()
        for k in ("model.bin", "config.json", "tokenizer.json")
    ]
    files += [
        "candidates/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11/"
        + k
        for k in (
            "tokens.txt",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
        )
    ]
    files += [
        "candidates/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/" + k
        for k in (
            "conv_frontend.onnx",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "tokenizer/vocab.json",
        )
    ]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic")
    return root


def cargo(test, data, state):
    if test == "synthetic_voice_decisions":
        path = Path(data["DECISIONS"])
        result = []
        for r in measure.rows_by_clip(path).values():
            positive = not r["id"].startswith("guard-") and not state.reject
            result.append(
                dict(
                    id=r["id"],
                    clip=r["clip"],
                    admitted=positive,
                    confirmed=positive,
                    suggestion=data.get("SUGGESTION"),
                    concurrency=int(data["CONCURRENCY"]),
                    max_in_flight=1,
                    missing_read=False,
                    posts=measure.expected_posts("on")
                    if positive or state.unsafe
                    else [],
                    input_sha256=list(bytes.fromhex(corpus.digest(path))),
                    reads_requested=1,
                    llm_calls=0,
                    reply="",
                    decision_ms=1,
                    observation_ms=1,
                )
            )
        write(Path(data["RECEIPTS"]), *result)
        return
    cases = recognize.indexed(Path(data["BANK"]) / "manifest.jsonl")
    result = []
    for key, case in cases.items():
        identity = dict(id=key, sha256=case["sha256"])
        if test == "synthetic_capture":
            n = 0 if state.silent else 1
            result.append(
                dict(
                    **identity,
                    detected=n,
                    selected=n,
                    no_speech=0,
                    incomplete=0,
                    frames=10,
                    threshold=float(data["THRESHOLD"]),
                    trace=[[0.5, 0.0, 2.0]] * 10,
                    clips=[
                        dict(
                            start=state.crop_start,
                            end=12800,
                            kind=1,
                            score=0.6,
                            rms=0.1,
                            solo=True,
                            shadow="",
                            shadow_ms=0,
                            leading_speech_cut=True,
                        )
                    ]
                    * n,
                )
            )
            if "SETTLE_MS" in data:
                result[-1]["settle_ms"] = int(data["SETTLE_MS"])
        else:
            assert test == "synthetic_parakeet"
            if "CAPTURE" in data:
                event = recognize.indexed(Path(data["CAPTURE"]))[key]
                for i, clip in enumerate(event["clips"]):
                    start, end = clip["start"], clip["end"]
                    with wave.open(
                        str(Path(data["BANK"]) / (key + ".wav")), "rb"
                    ) as wav:
                        wav.setpos(start)
                        pcm = wav.readframes(end - start)
                    samples = b"".join(
                        struct.pack("<f", value / 32768)
                        for (value,) in struct.iter_unpack("<h", pcm)
                    )
                    result.append(
                        dict(
                            **identity,
                            schema=case["schema"],
                            start=start,
                            end=end,
                            samples=end - start,
                            reads=[{"text": state.hypothesis or case["text"]}],
                            clip=i,
                            latency_ms=2,
                            pcm_f32le_sha256=hashlib.sha256(samples).hexdigest(),
                        )
                    )
                continue
            result.append(
                dict(
                    **identity,
                    schema=case["schema"],
                    samples=12800,
                    reads=[{"text": case["text"]}],
                    clip=0,
                    latency_ms=2,
                )
            )
    write(Path(data["CAPTURE" if test == "synthetic_capture" else "ASR"]), *result)


def python_child(argv, env, state):
    """Run the existing parsers, metadata, scorer and challenge against a fake ASR."""

    def load(args):
        row = {"text": state.hypothesis or corpus.phrases("tune")[0][0]}
        if args.engine in exp.WHISPER:
            row["model_id"] = exp.WHISPER[args.engine]
            if not state.no_confidence:
                row.update(avg_logprob=-0.2, compression_ratio=1.1, no_speech_prob=0.01)
        return lambda pcm: row

    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1048576))

    def read_pcm(path, dtype):
        assert dtype == "float32"
        with wave.open(str(path), "rb") as wav:
            data = wav.readframes(wav.getnframes())
            return Signal(
                v / 32768.0 for (v,) in struct.iter_unpack("<h", data)
            ), wav.getframerate()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "argv", argv[1:])
        patch.setattr(sys, "stdout", io.StringIO())
        script = Path(argv[1]).name
        if script == "measure.py":
            measure.main()
        elif script == "challenge.py":
            challenge.main()
        else:
            assert script == "recognize.py"
            patch.setattr(
                recognize,
                "subprocess",
                SimpleNamespace(check_output=lambda *a, **k: HEAD),
            )
            patch.setattr(recognize, "version", lambda name: state.package_version)
            patch.setattr(recognize, "gpu_mib", lambda: 1)
            patch.setattr(recognize, "os", SimpleNamespace(environ=env, umask=os.umask))
            patch.setitem(
                sys.modules, "numpy", SimpleNamespace(pad=lambda data, width: data)
            )
            patch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: proc))
            sound = SimpleNamespace(read=read_pcm)
            patch.setitem(sys.modules, "soundfile", sound)
            for engine in ("whisper", "vosk", "nemotron", "qwen3", "cpp"):
                patch.setattr(recognize, "load_" + engine, load)
            recognize.main()


class Signal(list):
    ndim = 1


@pytest.fixture
def cli(tmp_path, monkeypatch):
    state = SimpleNamespace(
        root=tmp_path,
        calls=[],
        bank=bank(tmp_path / "bank", "tune"),
        assets=assets(tmp_path / "assets"),
        reject=False,
        unsafe=False,
        silent=False,
        crop_start=0,
        hypothesis=None,
        package_version="1.test",
        no_confidence=False,
        fail=None,
        mutate=None,
    )
    for key in (
        "PROBE",
        "MODELS",
        "DECISIONS",
        "PRIMARY_ONLY",
        "SETTLE_MS",
        "SUGGESTION",
        "UNEXPECTED",
    ):
        monkeypatch.setenv("NEXA_LAB_" + key, "secret-input")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CARGO_TARGET_DIR", "/tmp/shared-target")
    monkeypatch.setenv("ORT_DYLIB_PATH", str(state.assets / "ort.so"))

    def fake(argv, env):
        is_cargo = argv[0] == "cargo"
        name = argv[-1] if is_cargo else Path(argv[1]).name
        data = {
            k.removeprefix("NEXA_LAB_"): v
            for k, v in env.items()
            if k.startswith("NEXA_LAB_")
        }
        state.calls.append((name, data, argv, env["CUDA_VISIBLE_DEVICES"]))
        assert "secret-input" not in data.values()
        assert env["CARGO_TARGET_DIR"] == str(exp.ROOT / "target")
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        if name == state.fail:
            return 17
        if is_cargo:
            cargo(name, data, state)
        else:
            assert data == {}
            python_child(argv, env, state)
        if state.mutate:
            state.mutate(name)
        return 0

    def run(*opts, engine="turbo", name="trial", code=0):
        out = tmp_path / name
        result = exp.main(
            list(map(str, [state.bank, state.assets, out, "--engine", engine, *opts]))
        )
        report = exp.read_json(out / "run.json")
        assert result == code, report
        assert out.stat().st_mode & 0o777 == 0o700
        assert all(not p.stat().st_mode & 0o077 for p in out.iterdir())
        assert report["production_authorized_by_report"] is False
        return report

    state.run = run
    monkeypatch.setattr(exp, "invoke", fake)
    monkeypatch.setattr(
        exp,
        "version",
        lambda cmd: HEAD if "rev-parse" in cmd else "" if "status" in cmd else "mock",
    )
    monkeypatch.setattr(exp, "expected_grid", lambda split, *_: {split + "-0-000-0"})
    return state


def test_full_grid_binds_every_speaker_profile_and_utterance():
    for split, n in (("tune", 348), ("guard", 576), ("holdout", 280)):
        grid = exp.expected_grid(
            split, corpus.phrases(split), range(2 if split == "tune" else 4)
        )
        assert len(grid) == n and f"{split}-0-000-0" in grid
        for name, *_ in corpus.VOICES[split]:
            assert len(bytes.fromhex(corpus.VOICE_HASHES[name])) == 32


def test_altered_voice_margin_and_missing_grid_fail_before_recognition(
    cli, monkeypatch
):
    manifest = cli.bank / "manifest.jsonl"
    row = exp.read_json(manifest)
    for field, value, reason in [
        ("voice_sha256", "a" * 64, "unknown_synthetic_case"),
        ("onset", 5119, "oracle_margin"),
        ("end", 7681, "oracle_margin"),
    ]:
        write(manifest, {**row, field: value})
        assert cli.run(name=field, code=2)["error"] == reason
    write(manifest, row)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {row["id"], "tune-0-000-1"})
    assert cli.run(name="missing", code=2)["error"] == "incomplete_grid"
    assert not cli.calls


def test_dirty_source_is_not_measured(cli, monkeypatch):
    monkeypatch.setattr(
        exp, "version", lambda cmd: HEAD if "rev-parse" in cmd else " M changed.rs"
    )
    result = cli.run(code=2)
    assert result["error"] == "dirty_checkout" and not cli.calls
    assert "changed.rs" not in json.dumps(result)


def test_comparison_binds_reference_files_concurrency_and_suggestion(cli):
    cli.run("--concurrency", "4", name="base")
    base = cli.root / "base"
    reference = base / "report.json"
    cli.calls.clear()
    compare = ("--compare", reference)
    assert (
        cli.run(*compare, name="wrong_workers", code=2)["error"]
        == "incompatible_simulation"
    )
    assert (
        cli.run(
            *compare,
            "--concurrency",
            "4",
            "--suggestion",
            "turn_on",
            name="wrong_model",
            code=2,
        )["error"]
        == "incompatible_simulation"
    )
    (base / "reads.jsonl").write_text("")
    assert (
        cli.run(*compare, "--concurrency", "4", name="missing_records", code=2)["error"]
        == "baseline_changed"
    )
    (base / "run.json").unlink()
    assert cli.run(*compare, name="no_run", code=2)["error"] == "baseline_run_required"
    assert not cli.calls


def test_recompute_baseline_results_before_any_comparison(cli):
    cli.run(name="base")
    base = cli.root / "base"
    reference = base / "report.json"
    report = exp.read_json(reference)
    report["cases"]["tune-0-000-0"] = "admission"
    write(reference, report)
    prior = exp.read_json(base / "run.json")
    prior["artifacts"]["report.json"] = corpus.digest(reference)
    write(base / "run.json", prior)
    cli.calls.clear()
    assert cli.run("--compare", reference, code=2)["error"] == "baseline_inconsistent"
    assert not cli.calls


def test_clean_trial_rechecks_source_before_concluding(cli, monkeypatch):
    def change(name):
        if name == "measure.py":
            monkeypatch.setattr(
                exp, "version", lambda cmd: HEAD if "rev-parse" in cmd else "?? changed"
            )

    cli.mutate = change
    result = cli.run(code=2)
    assert result["stage"] == "verify" and result["error"] == "dirty_checkout"


def test_native_replay_isolated_provenance_and_reread(cli):
    probe = cli.assets / "models/wakeword/extra.onnx"
    result = cli.run(
        "--probe", probe, "--probe-min", "0.78", "--primary-only", "--threshold", "0.36"
    )
    assert result["state"] == "complete" and result["scope"] == "synthetic_pipeline"
    assert not result["source"]["dirty"] and result["source"]["git"] == HEAD
    assert result["result"]["confirmed_first_attempt"]["hits"] == 1
    assert result["models"]["probe"]["files"] == 3
    assert result["decoder"]["reread"] == 320
    assert [name for name, *_ in cli.calls] == [
        "synthetic_capture",
        "recognize.py",
        "synthetic_voice_decisions",
        "measure.py",
    ]
    _, env, command, _ = cli.calls[0]
    assert env["PROBE"] == str(probe) and env["PROBE_MIN"] == "0.78"
    assert env["PRIMARY_ONLY"] == "1" and env["THRESHOLD"] == "0.36"
    assert command[command.index("--features") + 1] == "hardware"
    assert command[-4:] == ["--", "--ignored", "--exact", "synthetic_capture"]
    assert cli.calls[1][-1] == "0"
    assert exp.read_json(cli.root / "trial/reads.jsonl")["leading_speech_cut"] is True
    assert set(cli.calls[2][1]) == {"DECISIONS", "RECEIPTS", "CONCURRENCY"}
    assert cli.calls[2][1]["CONCURRENCY"] == "1" and result["concurrency"] == 1
    assert "--offline" in cli.calls[2][2] and "--locked" in cli.calls[2][2]
    assert str(cli.root) not in json.dumps(result)
    assert "secret-input" not in json.dumps(result)


@pytest.mark.parametrize("ms", measure.SETTLE_MS)
def test_lab_wait_only_reaches_synthetic_capture_and_binds_metadata(cli, ms):
    run = cli.run("--settle-ms", ms)
    assert run["capture"]["settle_ms"] == ms
    assert run["result"]["endpoint"]["settle_ms"] == ms
    _, env, cmd, _ = cli.calls[0]
    assert cmd[cmd.index("--features") + 1] == (
        "hardware,voice-lab" if ms else "hardware"
    )
    assert env.get("SETTLE_MS") == (str(ms) if ms else None)
    assert all("SETTLE_MS" not in e for _, e, *_ in cli.calls[1:])
    row = exp.read_json(cli.root / "trial/capture.jsonl")
    assert row.get("settle_ms", 0) == ms
    if not ms:
        assert "settle_ms" not in row


@pytest.mark.parametrize("value", ["-80", "640", "760", "900", "800.0", "yes"])
def test_reject_unregistered_wait_before_opening_a_bank(value):
    with pytest.raises(SystemExit) as error:
        exp.args_for(
            ["bank", "assets", "new", "--engine", "turbo", "--settle-ms", value]
        )
    assert error.value.code == 2


@pytest.mark.parametrize("ms", [0, 800])
def test_wait_rejects_a_relabelled_or_incomplete_new_reference(cli, ms):
    cli.run("--settle-ms", ms, name="old")
    folder = cli.root / "old"
    report = exp.read_json(folder / "report.json")
    metadata = exp.read_json(folder / "run.json")
    if ms:
        metadata["capture"]["settle_ms"] = 720
    else:
        del report["endpoint"]
        write(folder / "report.json", report)
        metadata["artifacts"]["report.json"] = corpus.digest(folder / "report.json")
    write(folder / "run.json", metadata)
    cli.calls.clear()
    result = cli.run("--compare", folder / "report.json", code=2)
    assert result["error"] == "baseline_inconsistent" and not cli.calls


def test_wait_compares_against_legacy_capture_without_weakening_drift_check(cli):
    cli.reject = True
    cli.run(name="old")
    folder = cli.root / "old"
    old = exp.read_json(folder / "run.json")
    report = exp.read_json(folder / "report.json")
    del old["capture"]["settle_ms"], old["result"]["endpoint"], report["endpoint"]
    write(folder / "report.json", report)
    old["artifacts"]["report.json"] = corpus.digest(folder / "report.json")
    write(folder / "run.json", old)
    cli.reject = False
    base = ("--compare", folder / "report.json")
    zero = cli.run(*base, "--settle-ms", 0, name="zero")
    assert zero["same_capture"] and not zero["capture_changes"]
    changed = cli.run(*base, "--settle-ms", 800, name="changed")
    assert changed["capture_changes"] == ["segmentation"]
    assert changed["changed_factors"] == ["capture"]
    pair = changed["result"]["paired"]
    assert pair["same_asr_input"] and not pair["same_capture_content"]
    assert pair["endpoint"]["baseline_settle_ms"] == 0
    assert pair["endpoint"]["candidate_settle_ms"] == 800
    assert pair["endpoint"]["first_end_shift_ms"] == dict(n=1, p50=0, p95=0, p99=0)
    other = cli.run(*base, "--settle-ms", 720, "--threshold", 0.3, name="other")
    assert other["capture_changes"] == ["capture", "segmentation"]


def test_wait_mismatch_fails_before_mock_brain(cli):
    def mutate(stage):
        if stage == "synthetic_capture":
            path = cli.root / "trial/capture.jsonl"
            row = exp.read_json(path)
            row["settle_ms"] = 720
            write(path, row)

    cli.mutate = mutate
    report = cli.run("--settle-ms", 880, code=2)
    assert report["error"] == "settle_mismatch"
    assert "synthetic_voice_decisions" not in [c[0] for c in cli.calls]


def test_wait_measures_early_and_missing_clips_separately_from_paired_time():
    manifest = {k: dict(request=k != "c", end=16000) for k in "abc"}

    def event(end):
        return dict(
            settle_ms=800,
            incomplete=int(not end),
            no_speech=0,
            clips=[dict(end=end)] if end else [],
        )

    capture = {"a": event(14720), "b": event(None), "c": event(19840)}
    baseline = measure.endpoint_stats(manifest, capture)
    assert baseline["requests"]["first_end_ms"] == dict(n=1, p50=-80, p95=-80, p99=-80)
    assert baseline["requests"]["early"] == baseline["requests"]["incomplete"] == 1
    assert baseline["all"]["not_published"] == 1
    changed = measure.endpoint_stats(
        manifest, {"a": event(17280), "b": event(18400), "c": event(None)}
    )
    pair = measure.endpoint_shift(baseline, changed)
    assert pair["new_publications"] == pair["lost_publications"] == 1
    assert pair["first_end_shift_ms"] == dict(n=1, p50=160, p95=160, p99=160)
    for value in (True, "800", 720, 801):
        capture["a"]["settle_ms"] = value
        with pytest.raises(ValueError):
            measure.endpoint_stats(manifest, capture)


def test_same_corpus_blocks_lost_confirmations_and_rejects_modified_baseline(cli):
    cli.run(name="base")
    baseline = cli.root / "base/report.json"
    cli.reject = True
    changed = cli.run("--compare", baseline, "--device", "cpu", engine="large", code=3)
    assert "previously_confirmed" in changed["review_blockers"]
    assert changed["result"]["paired"]["losses"] == ["tune-0-000-0"]
    assert changed["baseline_sha256"] == corpus.digest(baseline)
    assert changed["decoder"]["precision"] == "int8"
    assert changed["changed_factors"] == ["engine", "decoder", "models"]
    assert "--compare" in cli.calls[-1][2]
    baseline.write_bytes(baseline.read_bytes() + b" ")
    cli.calls.clear()
    failed = cli.run("--compare", baseline, name="bad", code=2)
    assert failed["stage"] == "baseline" and not cli.calls


def test_recovered_confirmation_is_a_gain_but_never_a_release(cli):
    cli.reject = True
    cli.run(name="base")
    cli.reject = False
    result = cli.run("--compare", cli.root / "base/report.json")
    assert result["result"]["paired"]["wins"] == ["tune-0-000-0"]
    assert result["review_blockers"] == []
    assert result["result"]["paired"]["production_authorized_by_report"] is False


def test_capture_drift_blocks_decoder_only_but_allows_labelled_architectures(cli):
    cli.reject = True
    cli.run(name="base")
    compare = ("--compare", cli.root / "base/report.json", "--beam", 1)
    cli.reject = False
    cli.crop_start = 1280
    unexpected = cli.run(*compare, code=3)
    assert unexpected["review_blockers"] == ["capture_drift"]
    assert unexpected["changed_factors"] == ["decoder"]
    assert not unexpected["same_capture_content"] and not unexpected["same_asr_input"]
    assert "entradas al ASR fueron distintas" in unexpected["conclusion"]
    for name, flags, expected in (
        ("algorithm", ["--capture-change", "segmentation"], ["segmentation"]),
        ("threshold", ["--threshold", 0.3], ["capture"]),
    ):
        result = cli.run(*compare, *flags, name=name)
        assert result["review_blockers"] == []
        assert result["capture_changes"] == expected
        assert result["result"]["paired"]["capture_changes"] == expected
        assert not result["same_capture"] and not result["same_asr_input"]
    (cli.assets / "models/wakeword/nexa.onnx").write_bytes(b"detector B")
    changed = cli.run(*compare, name="new_detector")
    assert changed["capture_changes"] == ["wake"]
    assert not changed["same_asr_input"]


def test_file_timings_do_not_masquerade_as_capture_drift(cli):
    cli.reject = True
    cli.run(name="base")
    cli.reject = False

    def retime(stage):
        if stage == "synthetic_capture":
            path = cli.root / "trial/capture.jsonl"
            record = exp.read_json(path)
            record["max_wake_ms"] = record["trace"][0][2] = 42.5
            record["clips"][0]["shadow_ms"] = 300
            write(path, record)

    cli.mutate = retime
    result = cli.run("--compare", cli.root / "base/report.json")
    assert not result["same_capture"]
    assert result["same_capture_content"] and result["same_asr_input"]
    assert result["changed_factors"] == []


@pytest.mark.parametrize("which", ["packages", "ort"])
def test_runtime_and_asr_dependency_changes_are_factors(cli, which):
    cli.reject = True
    cli.run(name="base")
    cli.reject = False
    if which == "packages":
        cli.package_version = "2.test"
    else:
        (cli.assets / "ort.so").write_bytes(b"runtime B")
    result = cli.run("--compare", cli.root / "base/report.json")
    assert result["changed_factors"] == (
        ["dependencies"] if which == "packages" else ["models", "dependencies"]
    )
    assert result["same_capture"] and result["same_asr_input"]
    assert not result["capture_changes"]


@pytest.mark.parametrize("engine,mode", [("turbo", "native"), ("parakeet", "oracle")])
def test_no_unknown_ort_library(cli, monkeypatch, engine, mode):
    monkeypatch.delenv("ORT_DYLIB_PATH")
    assert (
        cli.run("--mode", mode, engine=engine, code=2)["error"]
        == "ort_library_required"
    )
    assert not cli.calls
    explicit = cli.run(
        "--mode", mode, "--ort", cli.assets / "ort.so", engine=engine, name="explicit"
    )
    assert explicit["models"]["onnxruntime"]["sha256"] == corpus.digest(
        cli.assets / "ort.so"
    )


def test_parakeet_matches_native_precisions_without_mixing_incomplete_pairs(cli):
    root = cli.assets / "models/stt" / exp.PARAKEET
    args = SimpleNamespace(
        mode="oracle",
        engine="parakeet",
        models=cli.assets / "models",
        assets=cli.assets,
        ort=cli.assets / "ort.so",
    )
    names = ("encoder-model", "decoder_joint-model")
    for count in range(3):
        files = set(exp.artifact_files(args, {}).values())
        suffix = ".onnx" if count == 2 else ".int8.onnx"
        assert {p for p in files if "-model" in p.name} == {
            root / (n + suffix) for n in names
        }
        if count < 2:
            (root / (names[count] + ".onnx")).write_bytes(b"fp32")


def test_legacy_v2_recomputes_diagnostics_without_faking_overlap(cli):
    cli.reject = True
    cli.run(name="base")
    base = cli.root / "base"
    prior = exp.read_json(base / "run.json")
    report = exp.read_json(base / "report.json")
    receipt = exp.read_json(base / "receipts.jsonl")
    del (
        receipt["max_in_flight"],
        report["diagnostics"],
        prior["mock"],
        prior["result"]["diagnostics"],
    )
    write(base / "receipts.jsonl", receipt)
    prior["artifacts"]["receipts.jsonl"] = report["receipts_sha256"] = corpus.digest(
        base / "receipts.jsonl"
    )
    write(base / "report.json", report)
    prior["artifacts"]["report.json"] = corpus.digest(base / "report.json")
    write(base / "run.json", prior)
    cli.reject = False
    trial = cli.run("--compare", base / "report.json")
    comparison = trial["result"]["paired"]
    assert comparison["same_asr_input"] and comparison["same_capture"]
    assert comparison["baseline"]["mock"]["max_in_flight"] is None
    assert comparison["candidate"]["mock"]["max_in_flight"] == 1
    assert comparison["baseline"]["serial_asr_plus_mock_dispatch_ms"]["n"] == 1


@pytest.mark.parametrize(
    "field,value", [("concurrency", 2), ("suggestion", "turn_on"), ("input_sha256", [])]
)
def test_standalone_measure_rejects_mispaired_receipts(cli, monkeypatch, field, value):
    cli.run(name="base")
    cli.run()
    folder = cli.root / "trial"
    receipt = exp.read_json(folder / "receipts.jsonl")
    receipt[field] = value
    write(folder / "receipts.jsonl", receipt)
    monkeypatch.setattr(
        sys,
        "argv",
        list(
            map(
                str,
                [
                    "measure.py",
                    cli.bank,
                    folder / "reads.jsonl",
                    "--capture",
                    folder / "capture.jsonl",
                    "--receipts",
                    folder / "receipts.jsonl",
                    "--compare",
                    cli.root / "base/report.json",
                ],
            )
        ),
    )
    with pytest.raises(ValueError):
        measure.main()


def test_standalone_measure_rescores_reference_before_pairing(cli):
    cli.run()
    path = cli.root / "trial/report.json"
    source = cli.bank / "manifest.jsonl"
    cases = recognize.indexed(source)
    digest = corpus.digest(source)
    assert measure.reference(path, cases, digest)["cases"] == {
        "tune-0-000-0": "confirmed"
    }
    report = exp.read_json(path)
    for field, value in (
        ("scope", "oracle"),
        ("capture_sha256", "f" * 64),
        ("cases", {}),
    ):
        write(path, dict(report, **{field: value}))
        with pytest.raises(ValueError):
            measure.reference(path, cases, digest)


def test_standalone_pairing_binds_metadata_to_the_exact_crop(cli):
    cli.crop_start = 1280
    cli.run()
    folder = cli.root / "trial"
    source = cli.bank / "manifest.jsonl"
    capture = folder / "capture.jsonl"
    trial = exp.read_json(capture)
    # Shifting both boundaries leaves the ASR row's sample count unchanged.
    trial["clips"][0].update(start=0, end=11520)
    write(capture, trial)
    args = (
        recognize.indexed(source),
        corpus.digest(source),
        capture,
        folder / "reads.jsonl",
        folder / "receipts.jsonl",
    )
    with pytest.raises(ValueError, match="another capture"):
        measure.evidence(*args, comparing=True)
    (folder / "reads.meta.json").unlink()
    with pytest.raises(ValueError, match="recognition metadata"):
        measure.evidence(*args, comparing=True)


def test_zero_hit_pairs_recover_settings_without_reporting_fake_overlap(cli):
    cli.silent = True
    cli.bank = bank(cli.root / "guard", "guard")
    opts = ("--concurrency", 4, "--suggestion", "turn_on")
    cli.run(*opts, name="base")
    report = cli.run(*opts, "--compare", cli.root / "base/report.json", code=3)
    assert report["review_blockers"] == ["no_control_reached_asr", "no_net_gain"]
    assert report["result"]["paired"]["objective"] == "control_safety"
    for trial in ("baseline", "candidate"):
        mock = report["result"]["paired"][trial]["mock"]
        assert mock["concurrency"] == 4 and mock["suggestion"] == "turn_on"
        assert mock["max_in_flight"] is None


def test_no_measurement_without_overlap_witness_on_new_runs(cli):
    def remove_counter(stage):
        if stage == "synthetic_voice_decisions":
            path = cli.root / "trial/receipts.jsonl"
            receipt = exp.read_json(path)
            del receipt["max_in_flight"]
            write(path, receipt)

    cli.mutate = remove_counter
    assert cli.run(code=2)["error"] == "invalid_mock_overlap"


@pytest.mark.parametrize(
    ("engine", "mode"),
    [
        ("parakeet", "oracle"),
        ("large", "oracle"),
        ("vosk", "oracle"),
        ("vosk-grammar", "native"),
        ("whisper.cpp", "native"),
        ("nemotron", "native"),
        ("qwen3", "oracle"),
    ],
)
def test_recognition_only_never_fakes_admission(cli, engine, mode):
    flags = ["--bridge", cli.assets / "bridge.so"] if engine == "whisper.cpp" else []
    result = cli.run("--mode", mode, *flags, engine=engine)
    assert result["scope"] == "recognition_only" and "reread" not in result["decoder"]
    assert "receipts.jsonl" not in result["artifacts"]
    assert all(name != "synthetic_voice_decisions" for name, *_ in cli.calls)
    assert ("capture.jsonl" in result["artifacts"]) == (mode == "native")
    assert "confirmed_first_attempt" not in result["result"]


def frozen(cli, *flags, **kw):
    return cli.run(
        "--mode", "frozen", "--compare", cli.root / "base/report.json", *flags, **kw
    )


@pytest.mark.parametrize("label", exp.LEXICONS)
def test_competing_lexicons_bind_effective_options_without_dispatch(cli, label):
    cli.run(name="base")
    cli.calls.clear()
    result = frozen(cli, "--lexicon", label)
    assert result["decoder"]["vocabulary"] == exp.LEXICONS[label]
    assert not result["decoder"]["hints"]
    assert [name for name, *_ in cli.calls] == ["recognize.py"]
    assert not result["production_authorized_by_report"]


@pytest.mark.parametrize(
    "engine,mode", [("turbo", "native"), ("turbo", "challenge"), ("vosk", "frozen")]
)
def test_competing_lexicons_rejected_outside_frozen_whisper(cli, engine, mode):
    trial = cli.run("--mode", mode, "--lexicon", "contrast", engine=engine, code=2)
    assert trial["error"] == "lexicon_requires_frozen_whisper"
    assert not cli.calls


@pytest.mark.parametrize("engine", [*recognize.ENGINES, "parakeet"])
def test_frozen_uses_exact_pcm_for_one_read_and_never_calls_capture_or_brain(
    cli, engine, monkeypatch
):
    # Nonzero signed samples exercise normalization, endianness and crop offsets.
    manifest = cli.bank / "manifest.jsonl"
    entry = exp.read_json(manifest)
    wav = cli.bank / (entry["id"] + ".wav")
    raw = struct.pack("<hhhh", -32768, -1, 0, 32767) * 3200
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(raw)
    write(manifest, {**entry, "sha256": corpus.digest(wav)})
    cli.crop_start = 1280
    base = cli.run(name="base")
    cli.calls.clear()
    cli.hypothesis = "Prendé la luz"
    if engine != "parakeet":
        monkeypatch.delenv("ORT_DYLIB_PATH")
    flags = ["--bridge", cli.assets / "bridge.so"] if engine == "whisper.cpp" else []
    result = frozen(cli, *flags, engine=engine)
    assert result["mode"] == "frozen" and result["scope"] == "recognition_only"
    assert result["decoder"]["frozen"] and "reread" not in result["decoder"]
    assert not set(result["models"]) & {"wake", "probe", "vad"}
    assert not set(result) & {"concurrency", "mock", "oracle_margin_ms"}
    assert not (cli.root / "trial/receipts.jsonl").exists()
    assert [name for name, *_ in cli.calls] == [
        "synthetic_parakeet" if engine == "parakeet" else "recognize.py"
    ]
    capture, read_path = (
        cli.root / "trial/capture.jsonl",
        cli.root / "trial/reads.jsonl",
    )
    assert capture.read_bytes() == (cli.root / "base/capture.jsonl").read_bytes()
    assert (
        result["frozen_reference"]["capture_sha256"]
        == base["artifacts"]["capture.jsonl"]
    )
    read = exp.read_json(read_path)
    assert (read["start"], read["end"], read["samples"]) == (1280, 12800, 11520)
    pcm = struct.pack("<ffff", -1, -1 / 32768, 0, 32767 / 32768) * 2880
    assert read["pcm_f32le_sha256"] == hashlib.sha256(pcm).hexdigest()
    assert len(read["reads"]) == 1 and not set(read) & {"score", "shadow", "kind"}
    if engine not in exp.WHISPER:
        assert read["reads"] == [{"text": cli.hypothesis}]
    if engine == "parakeet":
        assert cli.calls[0][1]["CAPTURE"] == str(capture)
        assert result["models"][exp.PARAKEET]["files"] == 4
    report = exp.read_json(cli.root / "trial/report.json")
    assert report["receipts_sha256"] is None and "cases" not in report
    assert report["production_authorized_by_report"] is False
    assert report["changed_clips"][0]["word_edits"] == 1
    comparison = result["result"]["asr_comparison"]
    assert comparison["clips"] == comparison["changed_clips"] == 1
    assert comparison["delta"]["initial_nexa_hits"] == -1
    assert comparison["delta"]["word_errors"] == 1
    assert comparison["delta"]["wer_pct_points"] == 25
    assert set(comparison["delta"]["recognition_ms"]) == {"p50", "p95", "p99"}


@pytest.mark.parametrize("engine", ["parakeet", "large"])
def test_frozen_preserves_multiple_crops_without_counting_request_twice(cli, engine):
    def multiple(stage):
        if stage == "synthetic_capture":
            path = cli.root / "base/capture.jsonl"
            row = exp.read_json(path)
            clip = row["clips"][0]
            row.update(
                detected=2,
                selected=2,
                clips=[dict(clip, end=11520), dict(clip, start=1280)],
            )
            write(path, row)

    cli.mutate = multiple
    cli.run(name="base", code=3, engine="vosk")
    cli.hypothesis = "Nexa"
    result = frozen(cli, engine=engine)
    rows = measure.rows_by_clip(cli.root / "trial/reads.jsonl")
    assert [r["start"] for r in rows.values()] == [0, 1280]
    assert result["read_clips"] == 2
    comparison = result["result"]["asr_comparison"]
    assert comparison["changed_clips"] == comparison["clips"] == 2
    assert comparison["delta"]["word_errors"] == 3
    assert result["result"]["asr"]["recognition_ms"]["n"] == 2
    assert result["result"]["asr"]["exact_request"]["n"] == 1


@pytest.mark.parametrize("engine", ["parakeet", "large"])
def test_frozen_empty_capture_preserves_missing_denominator(cli, engine):
    cli.silent = True
    cli.run(name="base")
    result = frozen(cli, engine=engine)
    asr = result["result"]["asr"]
    assert asr["requests"] == asr["no_read"] == 1
    assert asr["wer_pct"] is None and asr["wer_including_misses_pct"] == 100
    delta = result["result"]["asr_comparison"]["delta"]
    assert delta["wer_pct_points"] is None and delta["recognition_ms"]["p95"] is None
    assert (
        result["read_clips"] == 0 and not (cli.root / "trial/reads.jsonl").read_bytes()
    )


@pytest.mark.parametrize(
    "filename",
    [
        "reads.jsonl",
        "reads.meta.json",
        "capture.jsonl",
        "report.json",
        "receipts.jsonl",
    ],
)
def test_frozen_bank_rejects_mutated_reference_before_decoding(cli, filename):
    cli.run(name="base")
    path = cli.root / "base" / filename
    path.write_bytes(path.read_bytes() + b" ")
    cli.calls.clear()
    assert frozen(cli, code=2)["error"] == "frozen_artifact_changed"
    assert not cli.calls


@pytest.mark.parametrize(
    "field",
    ["start", "pcm_f32le_sha256", "missing", "repeated", "admission", "confidence"],
)
def test_frozen_rejects_misaligned_and_missing_decoder_outputs(cli, field):
    cli.crop_start = 1280
    cli.run(name="base")

    def mutate(stage):
        if stage == "synthetic_parakeet":
            path = cli.root / "trial/reads.jsonl"
            row = exp.read_json(path)
            if field == "missing":
                write(path)
            elif field == "repeated":
                write(path, row, dict(row, clip=1))
            elif field == "start":
                write(path, dict(row, start=0, end=11520))
            elif field == "admission":
                write(path, dict(row, admitted=True))
            elif field == "confidence":
                row["reads"][0]["avg_logprob"] = -0.1
                write(path, row)
            else:
                write(path, dict(row, pcm_f32le_sha256="f" * 64))

    cli.mutate = mutate
    assert frozen(cli, engine="parakeet", code=2)["stage"] == "validate_asr"


def test_frozen_requires_native_source_and_revalidates_it_at_exit(cli):
    assert (
        cli.run("--mode", "frozen", name="absent", code=2)["error"]
        == "frozen_requires_reference"
    )
    assert (
        cli.run(engine="parakeet", name="native", code=2)["error"]
        == "parakeet_requires_oracle_or_frozen"
    )
    assert not cli.calls
    cli.run("--mode", "oracle", name="wrong")
    bad = cli.run(
        "--mode",
        "frozen",
        "--compare",
        cli.root / "wrong/report.json",
        name="wrong_pair",
        code=2,
    )
    assert bad["error"] == "invalid_frozen_reference"
    cli.run(name="base")
    path = cli.root / "base/run.json"

    def change(stage):
        if stage == "recognize.py":
            path.write_bytes(path.read_bytes() + b" ")

    cli.mutate = change
    assert frozen(cli, code=2)["error"] == "frozen_reference_changed"


def test_frozen_negative_bank_tracks_added_names_separately_from_requests(
    cli, monkeypatch
):
    index = next(
        i
        for i, (text, _) in enumerate(corpus.phrases("guard"))
        if not text.startswith("Nexa, ")
    )
    cli.bank = bank(cli.root / "guard", "guard", index)
    monkeypatch.setattr(exp, "expected_grid", lambda *_: {f"guard-0-{index:03}-0"})
    cli.hypothesis = "Hola"
    cli.run(name="base")
    cli.hypothesis = "Nexa, hola"
    outcome = frozen(cli, engine="vosk")
    delta = outcome["result"]["asr_comparison"]["delta"]
    assert delta["initial_nexa_without_address_hits"] == 1
    assert delta["initial_nexa_hits"] == 0 and delta["wer_pct_points"] is None
    assert outcome["result"]["asr"]["requests"] == 0


def test_frozen_rejects_stale_inference_hashes_even_after_reindexing(cli):
    cli.run(name="base")
    metadata = cli.root / "base/reads.meta.json"
    index = cli.root / "base/run.json"
    prior = exp.read_json(index)
    write(metadata, dict(exp.read_json(metadata), capture="a" * 64))
    prior["artifacts"][metadata.name] = corpus.digest(metadata)
    write(index, prior)
    cli.calls.clear()
    assert frozen(cli, code=2)["error"] == "frozen_provenance"
    assert not cli.calls


@pytest.mark.parametrize(
    "flags",
    [
        ("--force", "0.9"),
        ("--primary-only",),
        ("--capture-change", "pipeline"),
        ("--suggestion", "turn_on"),
        ("--concurrency", 2),
    ],
)
def test_frozen_options_are_asr_only(cli, flags):
    assert frozen(cli, *flags, code=2)["stage"] == "preflight"
    assert not cli.calls


def test_forced_control_is_separate_and_detects_unsafe_posts_even_if_rejected(cli):
    cli.bank = bank(cli.root / "guard", "guard")
    cli.unsafe = True
    outcome = cli.run("--mode", "challenge", "--force", "0.95", code=3)
    assert outcome["scope"] == "forced_acoustic_hit"
    assert "unsafe" in outcome["review_blockers"] and outcome["result"]["posts"] == 1
    assert (
        "oracle.json" in outcome["artifacts"]
        and "capture.jsonl" not in outcome["artifacts"]
    )
    assert outcome["result"]["admitted"] == 0
    assert cli.calls[2][1]["DECISIONS"].endswith("forced.jsonl")
    assert "--reread" not in cli.calls[0][2] and "--capture" not in cli.calls[0][2]


@pytest.mark.parametrize("suggestion", ["turn_on", "turn_off"])
def test_suggestion_is_only_passed_to_mock_brain_and_bound_to_receipts(cli, suggestion):
    cli.bank = bank(cli.root / "guard", "guard")
    result = cli.run(
        "--mode", "challenge", "--force", "0.95", "--suggestion", suggestion
    )
    assert result["suggestion"] == suggestion
    assert result["mock_llm_calls"] == 0
    assert [s for s, data, *_ in cli.calls if "SUGGESTION" in data] == [
        "synthetic_voice_decisions"
    ]

    def hide_marker(stage):
        if stage == "synthetic_voice_decisions":
            path = cli.root / "old/receipts.jsonl"
            row = exp.read_json(path)
            del row["suggestion"]
            write(path, row)

    cli.mutate = hide_marker
    assert (
        cli.run("--suggestion", suggestion, name="old", code=2)["error"]
        == "suggestion_mismatch"
    )


def test_scoreless_engine_rejects_suggestion(cli):
    assert cli.run("--suggestion", "turn_on", engine="vosk", code=2)["state"] == "error"
    assert not cli.calls


@pytest.mark.parametrize(
    "flags",
    [
        ("--mode", "challenge", "--force", "0.99"),
        ("--mode", "oracle", "--primary-only"),
        ("--mode", "oracle", "--settle-ms", "0"),
        ("--mode", "challenge", "--force", "0.95", "--settle-ms", "800"),
        ("--mode", "frozen", "--settle-ms", "880"),
        ("--probe-min", "0.7"),
        ("--capture-change", "segmentation"),
        ("--probe", "absent"),
        ("--threshold", "nan"),
        ("--force", "0.9"),
        ("--mode", "oracle", "--compare", "other"),
        ("--mode", "oracle", "--suggestion", "turn_off"),
    ],
)
def test_invalid_profiles_never_start_children(cli, flags):
    assert cli.run(*flags, code=2)["state"] == "error"
    assert not cli.calls


def test_absent_scores_no_receipt(cli):
    cli.no_confidence = True
    result = cli.run(code=2)
    assert result["error"] == "missing_whisper_evidence"
    assert not (cli.root / "trial/receipts.jsonl").exists()


def test_guard_without_hits_is_not_a_missing_capture(cli):
    cli.bank = bank(cli.root / "guard", "guard")
    cli.silent = True
    assert cli.run()["read_clips"] == 0


def test_failure_redaction_no_reuse_no_git(cli, capsys):
    cli.fail = "recognize.py"
    result = cli.run(code=2)
    assert result["error"] == "child_failed" and result["steps"][-1]["exit"] == 17
    args = [
        str(cli.bank),
        str(cli.assets),
        str(cli.root / "trial"),
        "--engine",
        "turbo",
    ]
    before = corpus.digest(cli.root / "trial/run.json")
    assert exp.main(args) == 2
    assert before == corpus.digest(cli.root / "trial/run.json")
    (cli.root / ".git").mkdir()
    args[2] = str(cli.root / "refused")
    assert exp.main(args) == 2 and not Path(args[2]).exists()
    output = capsys.readouterr()
    assert str(cli.root) not in output.out + output.err


def test_rejects_changed_inputs_and_model_files(cli):
    path = cli.assets / "models/whisper-v3-turbo/model.bin"
    cli.mutate = (
        lambda stage: path.write_bytes(b"changed") if stage == "measure.py" else None
    )
    assert cli.run(code=2)["error"] == "models_changed"
    cli.calls.clear()
    next(cli.bank.glob("*.wav")).write_bytes(b"changed")
    assert cli.run(name="other", code=2)["error"] == "wav_hash_mismatch"
    assert not cli.calls


def test_checks_metadata_before_simulation_and_ignores_exception_text(cli):
    def corrupt(stage):
        if stage == "recognize.py":
            path = cli.root / "trial/reads.meta.json"
            meta = exp.read_json(path)
            meta["capture"] = "b" * 64
            path.write_text(json.dumps(meta))

    cli.mutate = corrupt
    assert cli.run(code=2)["error"] == "asr_provenance"
    assert [stage for stage, *_ in cli.calls] == ["synthetic_capture", "recognize.py"]

    def rejected(stage):
        raise RuntimeError("private error marker")

    cli.mutate = rejected
    failed = cli.run(name="bad", code=2)
    assert "private error marker" not in json.dumps(failed)


def test_rejects_unregistered_text_and_prevents_cross_split_comparison(cli):
    cli.run(name="base")
    cli.bank = bank(cli.root / "other", "holdout")
    cli.calls.clear()
    invalid = cli.run("--compare", cli.root / "base/report.json", code=2)
    assert invalid["error"] == "baseline_not_paired" and not cli.calls
    path = cli.bank / "manifest.jsonl"
    row = exp.read_json(path)
    row["text"] = "Nexa, frase fuera de catálogo"
    write(path, row)
    assert cli.run(name="not_registered", code=2)["error"] == "unknown_synthetic_case"
    assert not cli.calls
