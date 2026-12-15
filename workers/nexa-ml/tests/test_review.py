"""Private comparison over a real UDS. All audio and model objects are synthetic."""

import asyncio
import contextlib
import gc
import logging
import pathlib
import sys
import threading
import types
import weakref

import grpc
import numpy as np
import pytest
from conftest import GATE_TIMEOUT_S, Fakes, FakeWhisperModel, Harness, pcm

from nexa_ml.config import MlConfig, parse_ml_section
from nexa_ml.notify import SdNotifier
from nexa_ml.observability import InferenceTiming
from nexa_ml.offline import OfflineViolationError
from nexa_ml.pb import common_pb2, ml_pb2, ml_pb2_grpc
from nexa_ml.review import REVIEW_SLOT_ID, ReviewWhisper, review_loader
from nexa_ml.runtime import MlRuntime, real_loaders
from nexa_ml.server import serve
from nexa_ml.slot import InvalidInputError, ResourceExhaustedError, SlotUnavailableError


@pytest.fixture
def config() -> MlConfig:
    """Match the four live slots and shared COMMAND/AMBIENT model."""
    return parse_ml_section(
        {
            "ml": {
                "command_stt_device": "cuda:0",
                "ambient_stt_model": "whisper-v3-turbo",
                "ambient_stt_workers": 1,
            }
        }
    )


def request(mode: int = ml_pb2.STT_MODE_REVIEW, **fields: object) -> ml_pb2.TranscribeRequest:
    return ml_pb2.TranscribeRequest(
        pcm_f32le=fields.pop("audio", pcm(0.1)), sample_rate=fields.pop("rate", 16_000), mode=mode, **fields
    )


def gate(factory, phase: str) -> tuple[threading.Event, threading.Event]:
    entered, release = threading.Event(), threading.Event()

    def block() -> None:
        entered.set()
        if not release.wait(GATE_TIMEOUT_S):
            raise TimeoutError("review gate held too long")

    if phase == "load":
        factory.load_hook = block
    else:
        factory.hook = block
    return entered, release


async def assert_live(harness: Harness) -> None:
    health = await harness.stub.GetHealth(common_pb2.Empty(), timeout=1)
    assert health.base.state == common_pb2.HEALTH_STATE_OK
    assert [m.slot_id for m in health.models] == ["stt-command", "tts", "speaker", "embed"]
    assert all(m.consecutive_failures == 0 for m in health.models)
    for mode in (ml_pb2.STT_MODE_COMMAND, ml_pb2.STT_MODE_AMBIENT):
        output = await harness.stub.Transcribe(request(mode), timeout=1)
        assert output.model_id == "whisper-v3-turbo"


def test_production_and_fixture_factories_both_supply_lazy_review(config, fakes, monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "1")
    assert callable(real_loaders(config).review_stt)
    assert fakes.loaders(config.ambient_stt_workers).review_stt is fakes.review
    assert fakes.review.loads == 0


async def test_review_is_lazy_private_and_independent(harness: Harness, caplog) -> None:
    assert ml_pb2.STT_MODE_REVIEW == 3
    await assert_live(harness)
    with pytest.raises(InvalidInputError):
        await harness.runtime.reload(REVIEW_SLOT_ID)
    factory = harness.fakes.review
    assert factory.loads == 0
    caplog.set_level(logging.INFO)
    for req in (request(), request(language="es", beam_size=1, audio=pcm(12))):
        result = await harness.stub.Transcribe(req, timeout=2)
        assert result.model_id == "whisper-large-v3-int8-cpu"
        assert result.text == "review hola mundo"
        assert (result.compression_ratio, result.avg_logprob, result.no_speech_prob) == pytest.approx(
            (1.8, -0.2, 0.05)
        )
    assert factory.loads == 1
    model = factory.models[0]
    assert len(model.calls) == 2
    for call in model.calls:
        assert call["language"] == "es" and call["beam_size"] == 1
        assert call["vad_filter"] is False and call["initial_prompt"] is None and "hotwords" not in call
    assert len(set(model.thread_names)) == 1
    assert model.thread_names[0].startswith("nexa-ml-stt-review")
    assert len(harness.fakes.command.models[0].calls) == 2
    assert "review hola" not in caplog.text
    assert "slot=stt-review mode=review" in caplog.text
    assert "inference_finished=True" in caplog.text


@pytest.mark.parametrize(
    "fields",
    [
        {"language": "en"},
        {"beam_size": 2},
        {"hotwords": "secret"},
        {"initial_prompt": "secret"},
        {"rate": 48_000},
        {"audio": b"bad"},
        {"audio": b""},
        {"audio": bytes(12 * 64_000 + 4)},
    ],
    ids=["language", "beam", "hotwords", "prompt", "rate", "unaligned", "empty", "too_long"],
)
async def test_bad_review_never_loads(harness: Harness, fields: dict, caplog) -> None:
    with pytest.raises(grpc.aio.AioRpcError) as exc:
        await harness.stub.Transcribe(request(**fields), timeout=2)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert "secret" not in caplog.text and "secret" not in exc.value.details()
    assert harness.fakes.review.loads == 0


@pytest.mark.parametrize("phase", ["load", "infer"])
async def test_cancel_reserves_one_native_operation_without_queuing(harness: Harness, phase: str) -> None:
    factory = harness.fakes.review
    entered, release = gate(factory, phase)
    call = harness.stub.Transcribe(request(), timeout=4)
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await assert_live(harness)
        busy = await asyncio.gather(
            *(harness.stub.Transcribe(request(), timeout=1) for _ in range(32)), return_exceptions=True
        )
        assert all(
            isinstance(e, grpc.aio.AioRpcError) and e.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            for e in busy
        )
    finally:
        release.set()
    async with asyncio.timeout(2):
        while True:
            try:
                result = await harness.stub.Transcribe(request(), timeout=1)
                break
            except grpc.aio.AioRpcError as exc:
                assert exc.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                await asyncio.sleep(0.01)
    assert result.model_id == "whisper-large-v3-int8-cpu"
    assert factory.loads == 1
    assert len(factory.models[0].calls) == (1 if phase == "load" else 2)
    await assert_live(harness)


@pytest.mark.parametrize("phase", ["load", "infer"])
async def test_private_failure_never_falls_back_or_changes_live_health(harness: Harness, phase, caplog):
    def fail():
        raise RuntimeError("private failure marker")

    factory = harness.fakes.review
    if phase == "load":
        factory.load_hook = fail
    else:
        factory.hook = fail
    for _ in range(2):
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await harness.stub.Transcribe(request(), timeout=1)
        assert exc.value.code() == grpc.StatusCode.UNAVAILABLE
        assert "private failure marker" not in exc.value.details()
    assert "private failure marker" not in caplog.text
    assert factory.loads == 1
    if phase == "load":
        assert caplog.text.count("unavailable until restart reason=loader") == 1
    assert not harness.fakes.command.models[0].calls
    await assert_live(harness)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (InvalidInputError, grpc.StatusCode.INVALID_ARGUMENT),
        (ResourceExhaustedError, grpc.StatusCode.RESOURCE_EXHAUSTED),
        (SlotUnavailableError, grpc.StatusCode.UNAVAILABLE),
    ],
)
async def test_review_errors_keep_status_but_never_native_details(harness, error, status, caplog):
    def fail():
        raise error("private failure marker")

    harness.fakes.review.hook = fail
    with pytest.raises(grpc.aio.AioRpcError) as exc:
        await harness.stub.Transcribe(request(), timeout=1)
    assert exc.value.code() == status
    assert "private failure marker" not in exc.value.details()
    assert "private failure marker" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    harness.fakes.review.hook = None
    assert (await harness.stub.Transcribe(request(), timeout=1)).text
    await assert_live(harness)


async def test_cancelled_cold_request_does_not_leave_pcm_in_the_executor(harness: Harness) -> None:
    review = harness.runtime.review
    entered, release = gate(harness.fakes.review, "load")

    async def interrupt():
        audio = np.zeros(16_000, dtype=np.float32)
        ref = weakref.ref(audio)
        options = review.options(language="es", beam_size=1, initial_prompt="", hotwords="")
        task = asyncio.create_task(review.transcribe(audio, options, timing=InferenceTiming()))
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return ref

    try:
        audio_ref = await interrupt()
        await asyncio.sleep(0)
        gc.collect()
        assert audio_ref() is None
    finally:
        release.set()
        review.close()
        await review.wait_closed()
    assert harness.fakes.review.models[0].calls == []


@pytest.mark.parametrize("phase", ["load", "infer"])
async def test_shutdown_drains_cancelled_review_on_its_own_thread(
    short_dir, config, fakes: Fakes, phase, monkeypatch, caplog
):
    monkeypatch.setattr("nexa_ml.review._DRAIN_WARN_S", 0.05)
    caplog.set_level(logging.INFO, logger="nexa_ml.review")
    entered, release = gate(fakes.review, phase)
    runtime = MlRuntime(config, fakes.loaders(1))
    sock = short_dir / "ml.sock"
    stop = asyncio.Event()
    task = asyncio.create_task(serve(runtime, sock, SdNotifier(env={}), stop))
    try:
        async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
            async with asyncio.timeout(3):
                await channel.channel_ready()
            call = ml_pb2_grpc.MlServiceStub(channel).Transcribe(request(), timeout=4)
            assert await asyncio.to_thread(entered.wait, 2)
            call.cancel()
            stop.set()
            async with asyncio.timeout(2):
                while sock.exists() or "drain still pending" not in caplog.text:
                    await asyncio.sleep(0.01)
            assert not task.done()
            assert "drain finished" not in caplog.text
            extra_wait = asyncio.create_task(runtime.review.wait_closed())
            await asyncio.sleep(0.01)
            extra_wait.cancel()
            with pytest.raises(asyncio.CancelledError):
                await extra_wait
            assert not task.done()
    finally:
        release.set()
        stop.set()
        await asyncio.wait_for(task, timeout=3)
    assert fakes.review.loads == 1
    model = fakes.review.models[0]
    assert model.model.unloaded == 1
    assert len(model.calls) == int(phase == "infer")
    assert caplog.text.count("drain still pending elapsed_ms=") == 1
    assert caplog.text.count("drain finished elapsed_ms=") == 1
    assert "review hola" not in caplog.text


async def test_overlapping_server_grace_does_not_hide_a_slow_completed_drain(harness, monkeypatch, caplog):
    review = harness.runtime.review
    started, release = gate(harness.fakes.review, "infer")
    monkeypatch.setattr("nexa_ml.review._DRAIN_WARN_S", 0.02)
    call = harness.stub.Transcribe(request(), timeout=2)
    try:
        assert await asyncio.to_thread(started.wait, 1)
        review.close()
        await asyncio.sleep(0.04)
    finally:
        release.set()
    await call
    async with asyncio.timeout(1):
        while not harness.fakes.review.models[0].model.unloaded:
            await asyncio.sleep(0.001)
    await review.wait_closed()
    await review.wait_closed()
    assert caplog.text.count("drain finished late elapsed_ms=") == 1
    assert "still pending" not in caplog.text


@pytest.mark.parametrize(
    "reason", ["configuration", "missing_bundle", "unsupported_backend", "offline_guard", "priority"]
)
async def test_load_failure_logs_only_a_fixed_reason_once(reason, tmp_path, monkeypatch, caplog):
    def deny(_increment):
        raise PermissionError("private failure marker")

    for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(flag, "0" if reason == "offline_guard" else "1")
    if reason == "priority":
        monkeypatch.setattr("nexa_ml.review.sys", types.SimpleNamespace(platform="linux"))
        monkeypatch.setattr("nexa_ml.review.os", types.SimpleNamespace(nice=deny))
    if reason == "unsupported_backend":
        model = FakeWhisperModel("bad", None)
        model.model.device = "cuda"
        root = tmp_path / "whisper-large-v3"
        root.mkdir()
        for name in ("config.json", "model.bin", "tokenizer.json"):
            (root / name).touch()
        factory = types.SimpleNamespace(WhisperModel=lambda *args, **kwargs: model)
        monkeypatch.setitem(sys.modules, "faster_whisper", factory)
    loader = review_loader(str(tmp_path), offline=reason != "configuration")
    review = ReviewWhisper(loader)
    opts = review.options(language="es", beam_size=1, initial_prompt="", hotwords="")
    try:
        for _ in range(2):
            with pytest.raises(SlotUnavailableError, match="review unavailable"):
                await review.transcribe(np.zeros(8, np.float32), opts, timing=InferenceTiming())
    finally:
        review.close()
        await review.wait_closed()
    assert caplog.text.count(f"unavailable until restart reason={reason}") == 1
    assert "private failure marker" not in caplog.text
    assert str(tmp_path) not in caplog.text
    assert "drain still pending" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_only_complete_local_bundle_loads_int8_cpu(tmp_path: pathlib.Path, monkeypatch) -> None:
    calls = []
    model = FakeWhisperModel("cpu", None)
    model.model.device = "cpu"
    model.model.compute_type = "int8_float32"

    def whisper(source, **kwargs):
        calls.append((source, kwargs))
        return model

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=whisper))
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, "0")
    with pytest.raises(OfflineViolationError):
        review_loader(str(tmp_path), offline=True)()
    cfg = parse_ml_section({"paths": {"models_dir": str(tmp_path)}})
    assert cfg.models_dir is None
    factory = real_loaders(cfg).review_stt
    with pytest.raises(SlotUnavailableError):
        factory()
    root = tmp_path / "whisper-large-v3"
    root.mkdir()
    for name in ("config.json", "model.bin", "tokenizer.json"):
        with pytest.raises(SlotUnavailableError):
            factory()
        (root / name).touch()
    with pytest.raises(OfflineViolationError):
        review_loader("https://example.invalid/model", offline=True)()
    for path in (None, "relative", "/opt/../other"):
        with pytest.raises(SlotUnavailableError):
            review_loader(path, offline=True)()
    with pytest.raises(SlotUnavailableError):
        review_loader(str(tmp_path), offline=False)()
    # Only an explicit ml.models_dir can take precedence over paths.models_dir.
    override = parse_ml_section(
        {"paths": {"models_dir": str(tmp_path)}, "ml": {"models_dir": str(tmp_path / "other")}}
    )
    with pytest.raises(SlotUnavailableError):
        real_loaders(override).review_stt()
    assert not calls
    assert factory() is model
    assert calls == [
        (
            str(root),
            dict(device="cpu", compute_type="int8", cpu_threads=4, num_workers=1, local_files_only=True),
        )
    ]
    model.model.compute_type = "float32"
    with pytest.raises(SlotUnavailableError):
        factory()
    assert model.model.unloaded == 1
