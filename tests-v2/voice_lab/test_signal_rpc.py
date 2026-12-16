"""Synthetic pinned bank and model doubles through a real local gRPC socket."""

import asyncio
import json
import os
import sys
from dataclasses import asdict
from types import SimpleNamespace as NS

import experiment as exp
import nbest
import pytest
import test_nbest
import test_signal_views as fixtures

np = pytest.importorskip("numpy")
grpc = pytest.importorskip("grpc")
sr = pytest.importorskip("signal_rpc")
cli = fixtures.cli
native_source = fixtures.native_source
h90 = fixtures.h90
PEAKS = sr.wake_replay.Peaks(0.0, 0.75, 1, 11)
READ = test_nbest.transcript("synthetic-only-marker")


def test_exact_spacing_views_and_half_channel_rounding():
    assert len(sr.INDICES) == 28 and list(sr.INDICES) == list(range(0, 112, 4))
    units = [-32768, -7, -3, -1, 0, 1, 3, 7, 32767]
    pcm = fixtures.pcm(units)
    signals = {k: v for k, v, _ in sr.signals(pcm)}
    assert tuple(signals) == sr.PROFILES and signals["neutral"] is pcm
    for profile in sr.sv.PROFILES:
        np.testing.assert_array_equal(
            signals[profile], sr.sv.transform(pcm, profile)[0]
        )
    np.testing.assert_array_equal(
        signals["half"], fixtures.pcm([round(v / 2) for v in units])
    )
    for bad in (np.zeros(112001, "<f4"), np.array([0.1], "<f4")):
        with pytest.raises(exp.Invalid):
            list(sr.signals(bad))


def response(**changes):
    return sr.pb.TranscribeResponse(
        **(READ | dict(wake_replay=asdict(PEAKS), latency_ms=1) | changes)
    )


@pytest.mark.parametrize(
    "field,bad",
    [
        ("probe_peak", float("nan")),
        ("primary_peak", float("inf")),
        ("primary_peak", -1e-5),
        ("probe_frame", 12),
        ("primary_frame", True),
        ("recipe", "other"),
    ],
)
def test_bad_direct_reference_cannot_pass_parity(field, bad):
    ref = sr.wake_replay.Peaks(**(asdict(PEAKS) | {field: bad}))
    item = ("neutral", fixtures.pcm([1]), READ, ref, 1)
    stats = sr.summarize([sr.compare(item, "ok", response(), 3)])
    assert not stats["parity"] and not stats["wake_match"]
    assert stats["malformed_direct"] == stats["stt_match"] == 1
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize(
    "field,bad",
    [(k, float("nan")) for k in sr.SCORES]
    + [("no_speech_prob", 1.00001), ("avg_logprob", float("-inf"))],
)
def test_bad_archive_cannot_pass_parity(field, bad):
    item = ("peak", fixtures.pcm([1]), READ | {field: bad}, PEAKS, 1)
    stats = sr.summarize([sr.compare(item, "ok", response(), 3)])
    assert not stats["parity"] and not stats["stt_match"]
    assert stats["malformed_archive"] == stats["wake_match"] == 1
    json.dumps(stats, allow_nan=False)


def test_mismatches_and_missing_data_are_not_dropped_or_scored_as_success():
    pcm = fixtures.pcm([1])
    item = ("neutral", pcm, READ, PEAKS, 2)
    samples = [
        response(),
        response(text="other", avg_logprob=-0.1998),
        response(
            avg_logprob=-0.19991, wake_replay=asdict(PEAKS) | {"probe_peak": 0.75009}
        ),
        response(wake_replay=asdict(PEAKS) | {"probe_peak": 0.751, "primary_frame": 2}),
        response(wake_replay=None),
        response(wake_replay=asdict(PEAKS) | {"probe_frame": 12}),
        response(wake_replay=asdict(PEAKS) | {"recipe": "other"}),
        response(wake_replay=asdict(PEAKS) | {"probe_peak": float("nan")}),
        response(model_id="wrong"),
    ]
    samples[6].wake_replay.ClearField("primary_peak")
    rows = [sr.compare(item, "ok", obj, 8) for obj in samples]
    rows.append(sr.compare(item, "timeout", None, 2000))
    rows.append(sr.compare(("half", pcm, None, None, 1), "ok", response(), 3))
    stats = sr.summarize(rows)
    assert (
        not stats["parity"]
        and stats["n"] == 11
        and stats["rpc"] == {"ok": 10, "timeout": 1, "rpc_error": 0}
    )
    assert stats["malformed"] == 3 and stats["absent"] == stats["direct_missing"] == 1
    assert (
        stats["invalid_turbo"] == stats["score_mismatch"] == stats["text_mismatch"] == 1
    )
    assert stats["peak_mismatch"] == stats["frame_mismatch"] == 1
    assert stats["frame_mismatch_primary"] == stats["peak_mismatch_probe"] == 1
    assert stats["frame_mismatch_probe"] == stats["peak_mismatch_primary"] == 0
    assert (
        stats["archived"] == 10 and stats["stt_match"] == 7 and stats["wake_match"] == 4
    )
    assert stats["latency_ms"]["n"] == 10 and stats["rpc_ms"]["n"] == 11
    assert READ["text"] not in json.dumps(stats)
    assert sr.summarize([rows[0], rows[2]])["parity"]
    assert not sr.summarize([rows[-1]])["parity"]


@pytest.mark.parametrize(
    "code,status", [("DEADLINE_EXCEEDED", "timeout"), ("UNAVAILABLE", "rpc_error")]
)
def test_rpc_errors_have_closed_labels(code, status):
    async def fail(msg, timeout):
        assert msg.mode == sr.pb.STT_MODE_SIGNAL_TRIAL and timeout == 2
        assert msg.beam_size == 5 and not msg.initial_prompt and not msg.hotwords
        raise grpc.aio.AioRpcError(getattr(grpc.StatusCode, code), (), (), "marker")

    result = asyncio.run(sr.call(NS(Transcribe=fail), fixtures.pcm([1])))
    assert result[:2] == (status, None)


@pytest.fixture
def route(h90, monkeypatch):
    s = h90
    fixtures.invoke(s)
    s.signal = s.out / "run.json"
    s.final = s.root / "rpc"
    probe = s.assets / "review-models/probe-12.onnx"
    probe.parent.mkdir()
    probe.write_bytes(b"synthetic")
    sha = exp.digest(probe)
    fake_large = NS(assets=s.assets, engine="large", mode="frozen")
    large = exp.fingerprint(exp.artifact_files(fake_large, {}))["whisper-large-v3"]
    monkeypatch.setattr(sr, "LARGE", large)
    monkeypatch.setattr(sr, "LARGE_BIN", sha)
    monkeypatch.setattr(
        sr.wake_replay, "_PINS", dict.fromkeys(sr.wake_replay._PINS, sha)
    )
    monkeypatch.setattr(sr, "NATIVE", exp.digest(s.native))
    monkeypatch.setattr(sr, "SIGNAL", exp.digest(s.signal))
    monkeypatch.setattr(sr, "INDICES", range(1))
    monkeypatch.setattr(sr, "BANK_ROWS", 1)
    monkeypatch.setattr(
        sr, "sys", NS(platform="linux", modules=sys.modules, version=sys.version)
    )
    s.loaded, s.options, s.replays = [], [], []

    class Model:
        def __init__(self, path, **kwargs):
            assert kwargs["local_files_only"] and os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
            assert not any(k.startswith("NEXA_") for k in os.environ)
            self.model = NS(
                device=kwargs["device"],
                compute_type=kwargs["compute_type"],
                unload_model=lambda: None,
            )
            s.loaded.append((self.model.device, self.model.compute_type))

        def transcribe(self, audio, **kwargs):
            s.options.append(kwargs)
            return iter([NS(**test_nbest.transcript(test_nbest.PHRASE))]), None

    def opened(root, stop):
        def evaluate(audio, stop):
            s.replays.append(len(audio))
            return PEAKS

        return NS(evaluate=evaluate)

    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=Model))
    monkeypatch.setattr(sr.wake_replay._Models, "open", staticmethod(opened))
    return s


def invoke(s, expected=0):
    argv = [
        s.bank,
        s.assets,
        s.final,
        "--native",
        s.native,
        sr.NATIVE,
        "--signal",
        s.signal,
        sr.SIGNAL,
    ]
    before = os.environ.copy()
    code = sr.main(list(map(str, argv)))
    assert os.environ == before
    report = exp.read_json(s.final / "run.json")
    assert code == expected, report
    return report


def test_real_uds_offline_route_and_only_aggregate_output(route):
    s = route
    report = invoke(s)
    assert report["state"] == "complete" and report["parity"]
    assert s.loaded == [("cuda", "float16"), ("cpu", "int8")]
    assert [o["beam_size"] for o in s.options] == [1, 5, 5, 5, 5]
    assert all(
        not (o["vad_filter"] or o["initial_prompt"] or o.get("hotwords"))
        for o in s.options
    )
    assert s.replays == [12800] * 9
    assert report["total"]["wake_match"] == 4 and report["total"]["stt_match"] == 3
    assert report["worker_status"] == {"ok": 4}
    assert (
        not report["production_authorized_by_report"]
        and report["profiles"]["half"]["archived"] == 0
    )
    assert all(
        key not in json.dumps(report)
        for key in (test_nbest.PHRASE, "primary_peak", "pcm_f32le")
    )
    assert {p.name for p in s.final.iterdir()} == {"run.json"}
    assert s.final.stat().st_mode & 0o777 == 0o700
    assert (s.final / "run.json").stat().st_mode & 0o777 == 0o600
    invoke(s, 2)
    assert len(s.loaded) == 2


@pytest.mark.parametrize(
    "fault",
    ["native", "signal", "rows", "views", "wav", "large", "wake", "gpu", "symlink"],
)
def test_refuse_changes_before_loading_anything(route, fault, monkeypatch):
    s = route
    if fault in ("native", "signal"):
        getattr(s, fault).write_bytes(b"wrong")
    elif fault == "rows":
        (s.out / "views.jsonl").write_text("")
    elif fault == "views":
        # Even self-consistent replacement evidence cannot change a transformed PCM.
        path = s.out / "views.jsonl"
        row = exp.read_json(path)
        row["signals"]["hp100"]["pcm_f32le_sha256"] = "0" * 64
        del row["row_sha256"]
        row["row_sha256"] = nbest.fingerprint(row)
        path.write_text(json.dumps(row))
        meta = exp.read_json(s.signal)
        meta["views_sha256"] = exp.digest(path)
        s.signal.write_text(json.dumps(meta))
        monkeypatch.setattr(sr, "SIGNAL", exp.digest(s.signal))
    elif fault == "wav":
        next(s.bank.glob("*.wav")).write_bytes(b"wrong")
    elif fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    elif fault == "symlink":
        directory = s.assets / "review-models"
        target = directory.rename(s.assets / "redirect")
        directory.symlink_to(target, target_is_directory=True)
    else:
        path = (
            "models/whisper-large-v3/model.bin"
            if fault == "large"
            else "review-models/probe-12.onnx"
        )
        (s.assets / path).write_bytes(b"wrong")
    assert invoke(s, 2)["state"] == "error"
    assert not s.loaded and not s.replays


def test_missing_replay_is_an_observed_failure_even_when_text_matches(
    route, monkeypatch
):
    def unavailable(*args):
        raise RuntimeError("model-error-marker")

    monkeypatch.setattr(sr.wake_replay._Models, "open", staticmethod(unavailable))
    report = invoke(route)
    assert (
        not report["parity"]
        and report["warmup"]["cpu_model"]
        and not report["warmup"]["replay"]
    )
    assert report["total"]["direct_missing"] == report["total"]["absent"] == 4
    assert report["total"]["stt_match"] == 3 and not report["total"]["wake_match"]
    assert report["worker_status"] == {"not_ready": 4}
    assert "model-error-marker" not in json.dumps(report)


def test_changed_inputs_after_last_call_invalidate_the_comparison(route, monkeypatch):
    original = sr.run_rpc

    async def mutate(*args):
        result = await original(*args)
        (route.out / "views.jsonl").write_bytes(b"changed")
        return result

    monkeypatch.setattr(sr, "run_rpc", mutate)
    assert invoke(route, 2)["error"] == "changed_during_run"
