"""``serve()`` lifecycle (bind -> load -> READY -> STOPPING) and pure helpers."""

import asyncio
import os
import pathlib
import socket

import grpc
import numpy as np
import pytest
from conftest import Fakes

from nexa_ml.audio import decode_pcm_f32le, parse_device
from nexa_ml.config import MlConfig
from nexa_ml.notify import SdNotifier
from nexa_ml.pb import common_pb2, ml_pb2, ml_pb2_grpc
from nexa_ml.runtime import MlRuntime
from nexa_ml.server import prepare_socket_path, remove_owned_socket, serve, start_server
from nexa_ml.slot import InvalidInputError, is_out_of_memory
from nexa_ml.whisper_slot import resolve_model_source


async def test_serve_notifies_ready_then_stopping_and_removes_socket(short_dir: pathlib.Path) -> None:
    notify_path = short_dir / "n.sock"
    sock_path = short_dir / "run" / "ml.sock"
    cfg = MlConfig()
    fakes = Fakes()
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    stop = asyncio.Event()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
        receiver.bind(str(notify_path))
        receiver.setblocking(False)
        task = asyncio.create_task(
            serve(runtime, sock_path, SdNotifier(env={"NOTIFY_SOCKET": str(notify_path)}), stop)
        )
        messages: list[bytes] = []

        async def wait_for(prefix: bytes) -> None:
            for _ in range(500):
                try:
                    messages.append(receiver.recv(256))
                except BlockingIOError:
                    await asyncio.sleep(0.01)
                if any(m.startswith(prefix) for m in messages):
                    return
            raise AssertionError(f"{prefix!r} never sent: {messages}")

        await wait_for(b"READY=1")
        assert (sock_path.parent.stat().st_mode & 0o777) == 0o700
        async with grpc.aio.insecure_channel(f"unix:{sock_path}") as channel:
            health = await ml_pb2_grpc.MlServiceStub(channel).GetHealth(common_pb2.Empty(), timeout=2)
        assert health.base.state == common_pb2.HEALTH_STATE_OK
        ready = next(m for m in messages if m.startswith(b"READY=1"))
        assert b"STATUS=ok: 6/6 slots ready" in ready
        stop.set()
        await asyncio.wait_for(task, timeout=10)
        await wait_for(b"STOPPING=1")
    assert not sock_path.exists()


async def test_serve_degraded_when_a_slot_fails_to_load(short_dir: pathlib.Path) -> None:
    cfg = MlConfig()
    fakes = Fakes()
    fakes.command.fail = True
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    await runtime.load_all()
    assert runtime.aggregate()[0] == "degraded"
    assert fakes.command.loads == 1
    runtime.close()


def test_prepare_socket_path_rejects_regular_file_and_long_paths(short_dir: pathlib.Path) -> None:
    regular = short_dir / "file"
    regular.write_text("x")
    with pytest.raises(ValueError):
        prepare_socket_path(regular)
    with pytest.raises(ValueError):
        prepare_socket_path(short_dir / ("x" * 120))


def test_decode_pcm_is_writable_float32() -> None:
    payload = np.array([0.5, -0.5], dtype="<f4").tobytes()
    audio = decode_pcm_f32le(payload, 16_000, max_seconds=1)
    assert audio.dtype == np.float32 and audio.flags.writeable
    with pytest.raises(InvalidInputError):
        decode_pcm_f32le(payload, 16_000, min_seconds=0.5, max_seconds=1)


def test_parse_device_and_model_ids(tmp_path: pathlib.Path) -> None:
    assert parse_device("cuda:1") == ("cuda", 1)
    assert parse_device("cpu") == ("cpu", 0)
    assert resolve_model_source("whisper-v3-turbo", None) == "large-v3-turbo"
    assert resolve_model_source("whisper-large-v3", None) == "large-v3"
    (tmp_path / "whisper-v3-turbo").mkdir()
    assert resolve_model_source("whisper-v3-turbo", str(tmp_path)) == str(tmp_path / "whisper-v3-turbo")
    assert resolve_model_source("/abs/model", None) == "/abs/model"


def test_oom_detection() -> None:
    class OutOfMemoryError(RuntimeError):
        pass

    assert is_out_of_memory(OutOfMemoryError("x"))
    assert is_out_of_memory(RuntimeError("CUDA failed with error out of memory"))
    assert not is_out_of_memory(RuntimeError("decoder failed"))


async def test_message_limit_covers_max_audio(short_dir: pathlib.Path) -> None:
    """A 300 s PCM payload (19.2 MB) must reach validation, not die at the transport."""
    cfg = MlConfig(max_audio_seconds=300.0)
    fakes = Fakes()
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    await runtime.load_all()
    sock = short_dir / "big.sock"
    server = await start_server(runtime, sock)
    options = [("grpc.max_send_message_length", 64 * 1024 * 1024)]
    try:
        async with grpc.aio.insecure_channel(f"unix:{sock}", options=options) as channel:
            stub = ml_pb2_grpc.MlServiceStub(channel)
            payload = np.zeros(16_000 * 300, dtype="<f4").tobytes()
            req = ml_pb2.TranscribeRequest(
                pcm_f32le=payload, sample_rate=16_000, mode=ml_pb2.STT_MODE_AMBIENT
            )
            resp = await stub.Transcribe(req, timeout=30)
            assert resp.model_id == "whisper-large-v3"
    finally:
        await server.stop(0)
        runtime.close()


def test_remove_owned_socket_checks_identity(short_dir: pathlib.Path) -> None:
    path = short_dir / "own.sock"
    binding = short_dir / "private.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s1:
        s1.bind(str(binding))
        os.link(binding, path)
    path.unlink()
    path.write_text("not ours")
    assert remove_owned_socket(path, binding) is False
    assert path.read_text() == "not ours"
    path.unlink()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s2:
        s2.bind(str(path))
        assert remove_owned_socket(path, binding) is False
        assert path.is_socket()
    path.unlink()
    os.link(binding, path)
    assert remove_owned_socket(path, binding) is True
    assert binding.is_socket()
    assert not path.exists()
    assert remove_owned_socket(path, binding) is False


async def test_real_grpc_shutdown_preserves_replacement_listener(short_dir: pathlib.Path) -> None:
    cfg = MlConfig()
    runtime = MlRuntime(cfg, Fakes().loaders(cfg.ambient_stt_workers))
    path = short_dir / "ml.sock"
    worker = await start_server(runtime, path)
    try:
        path.unlink()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as replacement:
            replacement.bind(str(path))
            replacement.listen(1)
            identity = path.lstat()
            await worker.stop(0)
            assert os.path.samestat(identity, path.lstat())
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(1)
                client.connect(str(path))
    finally:
        await worker.stop(0)
        runtime.close()


async def test_live_socket_cannot_be_taken_over_and_stale_one_recovers(short_dir: pathlib.Path) -> None:
    cfg = MlConfig()
    runtime = MlRuntime(cfg, Fakes().loaders(cfg.ambient_stt_workers))
    path = short_dir / "ml.sock"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as other:
            other.bind(str(path))
            other.listen(1)
            identity = path.lstat()
            with pytest.raises(ValueError, match="in use"):
                await start_server(runtime, path)
            assert os.path.samestat(identity, path.lstat())
        worker = await start_server(runtime, path)
        try:
            assert path.stat().st_mode & 0o777 == 0o600
            with pytest.raises(ValueError, match="in use"):
                await start_server(runtime, path)
            async with grpc.aio.insecure_channel(f"unix:{path}") as channel:
                await ml_pb2_grpc.MlServiceStub(channel).GetHealth(common_pb2.Empty(), timeout=2)
        finally:
            await worker.stop(0)
        assert not path.exists()
        successor = await start_server(runtime, path)
        await successor.stop(0)
    finally:
        runtime.close()


async def test_publication_race_keeps_other_file_and_releases_lock(
    short_dir: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = MlConfig()
    runtime = MlRuntime(cfg, Fakes().loaders(cfg.ambient_stt_workers))
    path = short_dir / "ml.sock"
    link = os.link

    def publish(src: pathlib.Path, dst: pathlib.Path, *, follow_symlinks: bool) -> None:
        dst.write_text("replacement")
        link(src, dst, follow_symlinks=follow_symlinks)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "link", publish)
            with pytest.raises(FileExistsError):
                await start_server(runtime, path)
        assert path.read_text() == "replacement"
        path.unlink()
        worker = await start_server(runtime, path)
        await worker.stop(0)
    finally:
        runtime.close()


async def test_serve_does_not_delete_a_replaced_socket_path(short_dir: pathlib.Path) -> None:
    sock_path = short_dir / "r" / "ml.sock"
    cfg = MlConfig()
    runtime = MlRuntime(cfg, Fakes().loaders(cfg.ambient_stt_workers))
    stop = asyncio.Event()
    task = asyncio.create_task(serve(runtime, sock_path, SdNotifier(env={}), stop))
    for _ in range(200):
        if sock_path.exists() and runtime.aggregate()[0] == "ok":
            break
        await asyncio.sleep(0.01)
    sock_path.unlink()
    sock_path.write_text("replacement")
    stop.set()
    await asyncio.wait_for(task, timeout=10)
    assert sock_path.read_text() == "replacement"


async def test_shared_whisper_when_ambient_matches_command() -> None:
    from pathlib import Path

    from nexa_ml.config import load_config
    from nexa_ml.whisper_slot import SharedWhisperAmbient

    repo_cfg = Path(__file__).resolve().parents[3] / "config" / "nexa" / "nexa.toml"

    cfg = load_config(repo_cfg)
    runtime = MlRuntime(cfg, Fakes().loaders(cfg.ambient_stt_workers))
    await runtime.load_all()
    try:
        assert runtime.slot_ids == ["stt-command", "tts", "speaker", "embed"]
        assert isinstance(runtime.ambient, SharedWhisperAmbient)
    finally:
        runtime.close()
