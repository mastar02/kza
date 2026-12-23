"""Stop during initial model loading versus a normal degraded startup."""

import asyncio
import logging
import threading
from dataclasses import replace

import grpc
import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.config import MlConfig
from nexa_ml.notify import SdNotifier
from nexa_ml.pb import common_pb2, ml_pb2_grpc
from nexa_ml.runtime import MlRuntime
from nexa_ml.server import serve
from nexa_ml.slot import SlotState


@pytest.mark.parametrize("lane", ["command", "embed"])
@pytest.mark.parametrize("interrupt", [True, False], ids=["stop", "timeout"])
async def test_stop_during_startup_vs_degraded_ready(short_dir, fakes, monkeypatch, lane, interrupt):
    loop = asyncio.get_running_loop()
    # Exercise only the injected stop event. Leave process signal handlers untouched.
    monkeypatch.setattr(loop, "add_signal_handler", lambda *_: None)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda *_: False)
    sock = short_dir / "ml.sock"
    stop, entered, disposed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    advertised, loaded, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
    release = threading.Event()
    notices, status = [], []

    class Notifier(SdNotifier):
        def notify(self, *states):
            for state in states:
                if state in ("READY=1", "STOPPING=1"):
                    # Snapshot both gates at notification time, before teardown.
                    notices.append((state, stop.is_set(), release.is_set()))
                if state == "READY=1":
                    status.extend(states)
                    advertised.set()
            return True

    class Model:
        def close(self):
            loop.call_soon_threadsafe(disposed.set)

    def blocked():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5 * GATE_TIMEOUT_S)
        return Model()

    # Leave the normal long startup budget in place for interruption. Only
    # the control should hit the real (minimum supported) startup timeout.
    cfg = MlConfig() if interrupt else MlConfig(startup_timeout_s=1.0)
    loaders = fakes.loaders(cfg.ambient_stt_workers)
    loaders = replace(loaders, command_stt=blocked) if lane == "command" else replace(loaders, embed=blocked)
    runtime = MlRuntime(cfg, loaders)
    slot = getattr(runtime, lane).slot

    def changed():
        if slot.state is SlotState.READY:
            loaded.set()
        if slot.state is SlotState.UNAVAILABLE and slot.inflight == 0:
            drained.set()

    slot.on_change = changed
    task = asyncio.create_task(serve(runtime, sock, Notifier(env={}), stop))
    try:
        async with asyncio.timeout(3 * GATE_TIMEOUT_S):
            await entered.wait()
            assert sock.is_socket()
            assert (slot.state, slot.inflight) == (SlotState.LOADING, 1)
            if interrupt:
                assert not notices
                stop.set()
                # A safety timeout must never cancel serve() and manufacture
                # STOPPING or unlink the socket via its finally block.
                done, _ = await asyncio.wait({task}, timeout=GATE_TIMEOUT_S)
                assert done == {task}
                withdrawn = not sock.exists()
            else:
                await advertised.wait()
                assert any(line.startswith("STATUS=degraded:") for line in status)
                assert (slot.state, slot.inflight) == (SlotState.LOADING, 1)
                async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                    stub = ml_pb2_grpc.MlServiceStub(channel)
                    health = await stub.GetHealth(common_pb2.Empty(), timeout=GATE_TIMEOUT_S)
                    assert health.base.state == common_pb2.HEALTH_STATE_DEGRADED
                    release.set()
                    await loaded.wait()
                    health = await stub.GetHealth(common_pb2.Empty(), timeout=GATE_TIMEOUT_S)
                    assert health.base.state == common_pb2.HEALTH_STATE_OK
    finally:
        stop.set()
        release.set()
        await asyncio.wait_for(task, GATE_TIMEOUT_S)
        if entered.is_set():
            async with asyncio.timeout(GATE_TIMEOUT_S):
                await disposed.wait()
                await drained.wait()

    assert not sock.exists()
    assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 0)
    if interrupt:
        assert (notices, withdrawn, loaded.is_set()) == ([("STOPPING=1", True, False)], True, False)
    else:
        assert notices == [("READY=1", False, False), ("STOPPING=1", True, True)]


async def test_already_stopped_does_not_bind_or_load(short_dir, fakes, monkeypatch):
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *_: None)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda *_: False)
    notices = []

    class Notifier(SdNotifier):
        def notify(self, *states):
            notices.extend(states)
            return True

    cfg = MlConfig()
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    stop = asyncio.Event()
    stop.set()
    sock = short_dir / "never" / "ml.sock"
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await serve(runtime, sock, Notifier(env={}), stop)
    assert notices == ["STOPPING=1"]
    assert not sock.parent.exists()
    assert fakes.command.loads == 0


async def test_failed_bind_releases_only_installed_handlers(short_dir, fakes, monkeypatch):
    loop = asyncio.get_running_loop()
    installed, removed = [], []

    def attach(sig, callback):
        if installed:
            raise NotImplementedError
        installed.append(sig)

    monkeypatch.setattr(loop, "add_signal_handler", attach)
    monkeypatch.setattr(loop, "remove_signal_handler", removed.append)
    cfg = MlConfig()
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    sock = short_dir / "ml.sock"
    sock.write_text("untouched")
    try:
        with pytest.raises(ValueError, match="not an owned socket"):
            await serve(runtime, sock, SdNotifier(env={}), asyncio.Event())
        assert len(installed) == 1 and installed == removed
        assert sock.read_text() == "untouched"
        assert fakes.command.loads == 0
    finally:
        runtime.close()


class _PrivateBackendError(Exception):
    pass


class _PrivateIOError(OSError):
    pass


class _PrivateTimeout(TimeoutError):
    pass


# Both tasks share the classifier. Exercise the degraded startup timeout only
# once and inject the remaining errors in the watchdog after normal readiness.
@pytest.mark.parametrize(
    "service,error,kind",
    [
        ("loading", RuntimeError, "RuntimeError"),
        ("watchdog", RuntimeError, "RuntimeError"),
        ("watchdog", _PrivateBackendError, "Other"),
        ("watchdog", _PrivateIOError, "OSError"),
        ("watchdog", _PrivateTimeout, "TimeoutError"),  # Also an OSError.
    ],
)
async def test_unexpected_background_crash_withdraws_listener(
    short_dir, fakes, monkeypatch, service, error, kind, caplog
):
    # load_all handles a model that fails to initialize. This test is for
    # losing the supervisor itself, including after a degraded startup.
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *_: None)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda *_: False)
    stop, ready, fail = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sock = short_dir / "worker.sock"
    notices = []

    async def lost():
        await fail.wait()
        raise error("synthetic task failure")

    class Notifier(SdNotifier):
        def notify(self, *states):
            notices.append(states[0])
            if "READY=1" in states:
                ready.set()
            return True

    notifier = Notifier(env={})
    cfg = MlConfig(startup_timeout_s=1.0)
    runtime = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    if service == "loading":
        monkeypatch.setattr(runtime, "load_all", lost)
    else:
        monkeypatch.setattr(notifier, "watchdog_loop", lost)
    task = asyncio.create_task(serve(runtime, sock, notifier, stop))
    try:
        async with asyncio.timeout(3 * GATE_TIMEOUT_S):
            await ready.wait()
            assert sock.is_socket()
            # Exclude the separate degraded-startup diagnostic above.
            caplog.set_level(logging.DEBUG, logger="nexa_ml.server")
            before = len(caplog.records)
            fail.set()
            done, _ = await asyncio.wait({task}, timeout=GATE_TIMEOUT_S)
            assert done == {task}
            with pytest.raises(RuntimeError, match=f"^ML {service} task failed$"):
                task.result()
            records = caplog.records[before:]
            (record,) = [r for r in records if r.name == "nexa_ml.server"]
            assert record.levelno == logging.ERROR
            assert record.getMessage() == f"ML {service} supervisor failed kind={kind}"
            assert record.args == (service, kind)
            assert record.exc_info is record.exc_text is record.stack_info is None
            assert "synthetic task failure" not in caplog.text
            for entry in records:
                fields = repr(vars(entry))
                assert "synthetic task failure" not in fields
                if error is not RuntimeError:
                    assert error.__name__ not in fields
            assert stop.is_set()
            assert notices[-1] == "STOPPING=1"
            assert not sock.exists()
            assert runtime.aggregate()[0] == "unavailable"
    finally:
        stop.set()
        fail.set()
        await asyncio.gather(task, return_exceptions=True)
