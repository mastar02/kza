"""Synthetic, GPU-free DT1 worker, bank, publication and CPU audit tests."""

import json
import os
from functools import wraps
from types import SimpleNamespace as NS

import pytest

import decoder_time as lab
import decoder_time_inputs as inputs
import decoder_time_rows as rows
import experiment as exp
import phase_repeat_inputs as inventory
import recognize
import test_phase_repeat as fixture
from nbest import fingerprint

grid = fixture.grid
cli, native_source, h90 = fixture.cli, fixture.native_source, fixture.h90
np = pytest.importorskip("numpy")


class Synthetic:
    model = NS(device="cuda", compute_type="float16", is_multilingual=True)
    language = "es"
    flip = False

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, *, without_timestamps=False, **kwargs):
        self.calls.append((without_timestamps, audio))
        options = NS(without_timestamps=without_timestamps ^ self.flip)
        info = NS(language=self.language, transcription_options=options)
        return iter(
            [
                NS(
                    text=" Nexa, ",
                    avg_logprob=-0.1,
                    compression_ratio=1.4,
                    no_speech_prob=0.1,
                ),
                NS(
                    text=" apagá la luz ",
                    avg_logprob=-0.3,
                    compression_ratio=1.2,
                    no_speech_prob=0.3,
                ),
            ]
        ), info


@pytest.fixture
def slot(monkeypatch):
    monkeypatch.syspath_prepend(str(exp.ROOT / "workers/nexa-ml/src"))
    from nexa_ml import whisper_slot

    return whisper_slot


def test_worker_wrapper_adds_only_one_keyword_and_preserves_segment_aggregation(slot):
    model = Synthetic()
    calls = []
    method = model.transcribe

    @wraps(method)
    def capture(audio, **kwargs):
        calls.append(kwargs)
        return method(audio, **kwargs)

    model.transcribe = capture
    decoders = inputs.decoders(model, slot)
    raw = np.array([1, 2, -3], dtype="f4") / 32768
    digest = recognize.pcm_digest(raw)
    for arm in inputs.ARMS:
        read = rows.infer(raw, digest, decoders[arm])["read"]
        assert read["text"] == fixture.OFF
        assert (
            read["avg_logprob"],
            read["no_speech_prob"],
            read["compression_ratio"],
        ) == (-0.2, 0.2, 1.4)
    assert calls == [inputs.WORKER, inputs.WORKER | {"without_timestamps": True}]
    assert [v for v, _ in model.calls] == [False, True]
    first, second = (audio for _, audio in model.calls)
    assert first is not second and first is not raw and second is not raw
    assert all(recognize.pcm_digest(x) == digest for x in (first, second, raw))


@pytest.mark.parametrize(
    "fault", ["runtime", "default", "language", "ignored", "second_option", "worker"]
)
def test_reject_unsupported_runtime_or_option_drift(slot, monkeypatch, fault):
    model = Synthetic()
    original = slot.transcribe_blocking
    if fault == "runtime":
        model.model = NS(device="cpu", compute_type="float16", is_multilingual=True)
    if fault == "default":
        model.transcribe = lambda pcm, without_timestamps=True: None
    if fault in ("runtime", "default"):
        with pytest.raises(exp.Invalid, match="unexpected_runtime"):
            inputs.decoders(model, slot)
        return
    if fault == "language":
        model.language = "en"
    if fault == "ignored":
        model.flip = True
    if fault == "second_option":

        def changed(m, pcm, opts, name):
            return original(
                m, pcm, slot.TranscribeOptions("es", 1, False, None, None), name
            )

        monkeypatch.setattr(slot, "transcribe_blocking", changed)
    if fault == "worker":
        monkeypatch.setattr(slot, "transcribe_blocking", lambda *a: None)
    with pytest.raises(exp.Invalid):
        inputs.decoders(model, slot)["B"](np.zeros(8, dtype="f4"))


@pytest.fixture
def demo(grid, monkeypatch, tmp_path):
    registered = inventory.reference
    grid.root = tmp_path
    grid.validation = tmp_path / "validation-output"
    grid.arms = []

    def reference(split, params, src, options):
        bank, run, _ = params
        assert (bank.name, run.parent.name) == inputs.names(split)
        stream, items, meta, cases = registered(split, params, src, options)
        if cases is not None:
            for item in items:
                item.update(start=0, end=item["samples"])
        return stream, items, meta | dict(inputs_sha256=fingerprint(items)), cases

    def load(opts):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
        assert not any(k.startswith("NEXA_") for k in os.environ)
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        grid.loads.append(opts)

        def decoder(key):
            def decode(pcm):
                grid.arms.append(key)
                grid.calls.append(pcm)
                if len(grid.calls) == 5:
                    if grid.fault == "mutate":
                        pcm[-1] = 0
                    if grid.fault == "throw":
                        raise ValueError("hidden synthetic message")
                    if grid.fault == "weight":
                        (
                            opts.assets / "models" / "whisper-v3-turbo" / "model.bin"
                        ).write_bytes(b"changed")
                result = fixture.read(fixture.OFF)["read"] | {"latency_ms": 0}
                if grid.fault == "nonfinite":
                    result["avg_logprob"] = float("nan")
                if grid.fault == "unsafe":
                    result["audio"] = []
                return result

            return decode

        return {k: decoder(k) for k in inputs.ARMS}

    monkeypatch.setattr(inventory, "reference", reference)
    monkeypatch.setattr(inputs, "load", load)
    return grid


def produce(demo, block="tune", target=None):
    target = target or (demo.out if block == "tune" else demo.validation)
    return lab.main(["run", block, str(demo.root), str(target)])


def audit(demo, *blocks):
    argv = ["verify", str(demo.root)]
    for block in blocks:
        path = demo.out if block == "tune" else demo.validation
        argv.extend(["--" + block, str(path), exp.digest(path / "run.json")])
    return lab.main(argv)


def test_isolated_blocks_joint_cpu_recheck_and_minimal_rows(demo, monkeypatch, capsys):
    previous = os.environ.copy()
    assert produce(demo) == 0
    assert demo.checked == ["tune", "tune"]
    assert len(demo.loads) == 1 and len(demo.calls) == 16
    assert [len(x) for x in demo.calls[:4]] == [16000, 16000, 48000, 48000]
    assert demo.arms[:4] == ["A", "B", "B", "A"]
    assert demo.arms[4:] == [
        k[0] for i in range(4) for k in inputs.order(i, inputs.repeats("tune"))
    ]
    assert produce(demo, "validation") == 0
    assert (
        demo.checked[2:] == list(inputs.BLOCKS["validation"]) * 2
        and len(demo.loads) == 2
    )
    assert os.environ == previous and produce(demo) == 2
    for path in (demo.out, demo.validation):
        saved = exp.read_json(path / "run.json")
        assert saved["state"] == "complete" and not saved["actions_measured"]
        assert saved["production_authorized_by_report"] is False
        assert saved["eligibility"]["merits_further_testing"] is None
        assert fixture.OFF not in json.dumps(saved, ensure_ascii=False)
        assert all(not p.stat().st_mode & 0o077 for p in (path, *path.iterdir()))
        for split, report in saved["splits"].items():
            assert report["gpu"] == dict(planned=1, measured=1, max_mib=512)
            assert report["timing"]["B_minus_A"]["latency_ms"]["n"] == 4
            assert (
                report["drift"]["A_to_A2"]["n"] == report["drift"]["B_to_B2"]["n"] == 2
            )
            for line in (path / (split + ".jsonl")).read_text().splitlines():
                row = inventory.parse(line)
                assert {
                    "id",
                    "clip",
                    "sha256",
                    "pcm_f32le_sha256",
                    "original_row_sha256",
                } <= row.keys()
                assert not (
                    {"reference", "archive", "pcm", "neutral", "label", "expected"}
                    & row.keys()
                )
                assert ("start" in row) == ("end" in row) == (split != "controls")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(inputs, "load", lambda _: pytest.fail("loaded decoder"))
    monkeypatch.setattr(recognize, "gpu_mib", lambda: pytest.fail("probed GPU"))
    capsys.readouterr()
    for block in inputs.BLOCKS:
        assert audit(demo, block) == 0
        assert json.loads(capsys.readouterr().out)["eligibility"]["missing"]
    assert audit(demo, "tune", "validation") == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 16 and result["readings"] == 48
    assert result["eligibility"]["merits_further_testing"] is False
    assert audit(demo) == 2
    assert lab.main(["verify", str(demo.root), "--tune", str(demo.out), "0" * 64]) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "throw",
        "mutate",
        "weight",
        "nonfinite",
        "unsafe",
        "partial",
        "reader",
        "registration",
    ],
)
def test_atomic_failure_never_leaves_partial_results(demo, fault, monkeypatch, capsys):
    demo.fault = fault
    if fault in ("reader", "registration"):
        monkeypatch.setattr(
            inputs, "READERS" if fault == "reader" else "PLAN", "0" * 64
        )
    assert produce(demo, "validation") == 2
    assert [p.name for p in demo.validation.iterdir()] == ["run.json"]
    saved = exp.read_json(demo.validation / "run.json")
    assert saved["state"] == "error" and "splits" not in saved
    assert "hidden synthetic message" not in json.dumps(saved) + capsys.readouterr().err
    if fault in ("reader", "registration"):
        assert not demo.loads
    assert not list(demo.root.glob(".dt1-*"))


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "id",
        "clip",
        "digest",
        "start",
        "extra",
        "timing",
        "read",
        "repeat",
        "missing",
        "duplicate",
        "duplicate_key",
        "protocol",
        "recompute",
        "authorization",
        "extra_file",
        "sha",
    ],
)
def test_cpu_verification_rechecks_structure_after_outer_resealing(demo, fault):
    assert produce(demo) == 0
    report = demo.out / "run.json"
    path = demo.out / "tune.jsonl"
    saved = exp.read_json(report)
    data = [inventory.parse(line) for line in path.read_text().splitlines()]
    row = next(r for r in data if "A2" in r["views"])
    if fault == "order":
        row["order"].reverse()
    if fault == "id":
        row["id"] = "controls-0"
    if fault == "clip":
        row["clip"] = False
    if fault == "digest":
        row["pcm_f32le_sha256"] = "0" * 64
    if fault == "start":
        row["start"] = 1
    if fault == "extra":
        row["reference"] = {}
    if fault == "timing":
        row["views"]["A"]["cpu_ms"] = False
    if fault == "read":
        row["views"]["A"]["read"]["text"] = "otra"
    if fault == "repeat":
        del row["views"]["B2"]
    if fault == "missing":
        data.pop()
    if fault == "duplicate":
        data[-1] = data[0]
    if fault == "protocol":
        saved["protocol"]["shared"]["worker_kwargs"]["beam_size"] = 1
        saved["protocol_sha256"] = fingerprint(saved["protocol"])
    if fault == "recompute":
        saved["splits"]["tune"]["blocked_rows"] = 99
    if fault == "authorization":
        saved["production_authorized_by_report"] = 0
    if fault == "extra_file":
        (demo.out / "pcm.dat").touch()
    row.pop("row_sha256")
    row["row_sha256"] = fingerprint(row)
    payload = "".join(json.dumps(r) + "\n" for r in data)
    if fault == "duplicate_key":
        payload = payload.replace('{"schema":', '{"clip":0,"schema":', 1)
    path.write_text(payload)
    if fault != "sha":
        saved["splits"]["tune"]["rows_sha256"] = exp.digest(path)
    report.write_text(json.dumps(saved))
    assert audit(demo, "tune") == 2


def test_wrong_paths_and_gpu_are_rejected_before_asr(demo, monkeypatch):
    assert produce(demo, target=demo.root / "guard" / "bad") == 2
    assert produce(demo, target=exp.LAB / "bad") == 2
    link = demo.root / "alias"
    link.symlink_to(demo.root)
    assert produce(demo, target=link) == 2
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert produce(demo) == 2
    assert not demo.loads and not demo.out.exists()


def test_actual_h90_reader_binds_original_waveform_and_capture(h90, monkeypatch):
    path = h90.root / "h90-native-tune"
    h90.native.parent.rename(path)
    pin = exp.digest(path / "run.json")
    monkeypatch.setitem(inventory.PINS, "tune", pin)
    monkeypatch.setitem(inventory.COUNTS, "tune", 1)
    ref, _, _, _ = inputs.catalog(h90.root, "tune", {})
    assert len(list(rows.entries(ref["tune"]))) == 1
    (path / "capture.jsonl").write_text("{}\n")
    with pytest.raises(exp.Invalid):
        inputs.catalog(h90.root, "tune", {})
    assert not h90.decodes


def test_missing_gpu_samples_are_not_zero_memory_or_a_silent_success(demo, monkeypatch):
    monkeypatch.setattr(recognize, "gpu_mib", lambda: None)
    assert produce(demo) == 0
    report = exp.read_json(demo.out / "run.json")
    assert report["splits"]["tune"]["gpu"] == dict(planned=1, measured=0, max_mib=None)
    assert audit(demo, "tune") == 0
    assert audit(demo, "tune", "tune") == 2


def test_prior_block_cannot_change_while_validating_the_next(demo, monkeypatch):
    assert produce(demo) == 0 and produce(demo, "validation") == 0
    execute = lab.execute

    def changed(root, block, work, progress, saved):
        if block == "validation":
            (demo.out / "tune.jsonl").write_text("{}")
        return execute(root, block, work, progress, saved)

    monkeypatch.setattr(lab, "execute", changed)
    assert audit(demo, "tune", "validation") == 2
