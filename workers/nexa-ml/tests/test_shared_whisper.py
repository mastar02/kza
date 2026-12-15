"""Shared Whisper admission against a blocked native thread and synthetic PCM."""

import asyncio
import threading
from collections.abc import Iterator

import grpc
import numpy as np
import pytest
from conftest import GATE_TIMEOUT_S, Harness, pcm

from nexa_ml.config import MlConfig
from nexa_ml.pb import ml_pb2
from nexa_ml.slot import ResourceExhaustedError, SlotUnavailableError
from nexa_ml.whisper_slot import Transcription


@pytest.fixture
def config() -> MlConfig:
    return MlConfig(
        command_stt_device="cuda:0",
        ambient_stt_model="whisper-v3-turbo",
        ambient_stt_workers=1,
        max_pending=2,
    )


@pytest.fixture
def blocked(harness: Harness) -> Iterator[threading.Event]:
    release = threading.Event()
    harness.fakes.command.hook = lambda: release.wait(GATE_TIMEOUT_S)
    try:
        yield release
    finally:
        release.set()


async def test_native_release_notifies_on_loop_after_decrement(
    harness: Harness, blocked: threading.Event
) -> None:
    slot = harness.runtime.command.slot
    notify = slot.on_change
    assert notify is not None
    callbacks = []

    def observe() -> None:
        callbacks.append((threading.get_ident(), slot.inflight))
        notify()

    def hold(_model) -> int:
        assert blocked.wait(GATE_TIMEOUT_S)
        return threading.get_ident()

    slot.on_change = observe
    try:
        task = slot.submit(hold)
        assert slot.inflight == 1  # reserved synchronously before yielding
        assert callbacks == []
        blocked.set()
        worker = await asyncio.wait_for(task, GATE_TIMEOUT_S)
        assert worker != threading.get_ident()
        assert callbacks == [(threading.get_ident(), 0)]
    finally:
        slot.on_change = notify


async def test_command_can_overtake_an_already_notified_ambient(
    harness: Harness, blocked: threading.Event
) -> None:
    active = await _enqueue(harness, 100)
    ambient = await _enqueue(harness, 101, command=False)
    slot = harness.runtime.command.slot
    notify = slot.on_change
    assert notify is not None
    target = harness.runtime.command
    opts = target.options(language="es", beam_size=5, initial_prompt="", hotwords="")
    arriving = []

    def handoff() -> None:
        slot.on_change = notify
        # Both callbacks run next turn, command first, after the ambient wake here.
        arriving.append(asyncio.create_task(target.transcribe(np.zeros(102, np.float32), opts)))
        notify()

    slot.on_change = handoff
    blocked.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await asyncio.gather(active, ambient)
        await arriving[0]
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 102, 101]


async def test_shared_command_burst_rejects_overflow_before_inference(
    harness: Harness, blocked: threading.Event, config: MlConfig, caplog: pytest.LogCaptureFixture
) -> None:
    """An active COMMAND consumes capacity even though only one job reaches the executor."""
    request = ml_pb2.TranscribeRequest(pcm_f32le=pcm(), sample_rate=16_000, mode=ml_pb2.STT_MODE_COMMAND)
    calls = [asyncio.ensure_future(harness.stub.Transcribe(request, timeout=10)) for _ in range(16)]
    try:
        pending = set(calls)
        async with asyncio.timeout(GATE_TIMEOUT_S / 2):
            while len(pending) > config.max_pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    with pytest.raises(grpc.aio.AioRpcError) as err:
                        await task
                    assert err.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
        assert len(pending) == config.max_pending
        assert "error_kind=capacity_exhausted" in caplog.text
    finally:
        blocked.set()
        await asyncio.gather(*calls, return_exceptions=True)
    assert all(task.result().text for task in pending)
    assert len(harness.fakes.command.models[0].calls) == config.max_pending


async def _enqueue(harness: Harness, samples: int, *, command: bool = True) -> asyncio.Task[Transcription]:
    # The fake records the number of samples, so the order can be checked without payloads.
    target = harness.runtime.command if command else harness.runtime.ambient
    opts = target.options(language="es", beam_size=5, initial_prompt="", hotwords="")
    task = asyncio.create_task(target.transcribe(np.zeros(samples, np.float32), opts))
    await asyncio.sleep(0)  # Let this request register before submitting the next.
    return task


async def test_queued_cancellation_restores_capacity_and_fifo_priority(
    harness: Harness, blocked: threading.Event
) -> None:
    active = await _enqueue(harness, 100, command=False)
    ambient1 = await _enqueue(harness, 101, command=False)
    ambient2 = await _enqueue(harness, 102, command=False)
    discard = await _enqueue(harness, 103)
    first = await _enqueue(harness, 104)
    discard.cancel()
    with pytest.raises(asyncio.CancelledError):
        await discard
    second = await _enqueue(harness, 105)
    for command in (False, True):
        overflow = await _enqueue(harness, 106, command=command)
        assert overflow.done()
        with pytest.raises(ResourceExhaustedError):
            await overflow
    blocked.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await asyncio.gather(active, ambient1, ambient2, first, second)
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 104, 105, 101, 102]


@pytest.mark.parametrize("command", [True, False])
async def test_cancelling_active_rpc_keeps_priority_until_native_work_finishes(
    harness: Harness, blocked: threading.Event, command: bool
) -> None:
    started = threading.Event()

    def hold() -> None:
        started.set()
        blocked.wait(GATE_TIMEOUT_S)

    harness.fakes.command.hook = hold
    active = await _enqueue(harness, 100, command=command)
    assert await asyncio.to_thread(started.wait, GATE_TIMEOUT_S)
    ambient = await _enqueue(harness, 101, command=False)
    active.cancel()
    with pytest.raises(asyncio.CancelledError):
        await active
    fresh = await _enqueue(harness, 102)
    inflight = harness.runtime.command.slot.inflight
    if command:
        # The cancelled request is still running and occupies the other place.
        overflow = await _enqueue(harness, 103)
        assert overflow.done()
        with pytest.raises(ResourceExhaustedError):
            await overflow
    blocked.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await asyncio.gather(ambient, fresh)
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 102, 101]
    assert inflight == 1
    assert harness.runtime.command.slot.inflight == 0


async def test_cancelling_awakened_head_passes_the_wake_to_the_next_command(
    harness: Harness, blocked: threading.Event
) -> None:
    active = await _enqueue(harness, 100, command=False)
    head = await _enqueue(harness, 101)
    following = await _enqueue(harness, 102)
    slot = harness.runtime.command.slot
    notify = slot.on_change
    assert notify is not None

    def cancel_during_handoff() -> None:
        slot.on_change = notify
        notify()
        head.cancel()  # After notification, before the waiter resumes.

    slot.on_change = cancel_during_handoff
    blocked.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        with pytest.raises(asyncio.CancelledError):
            await head
        await asyncio.gather(active, following)
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 102]


async def test_shared_reload_rejects_waiters_without_replaying_on_new_model(
    harness: Harness, blocked: threading.Event
) -> None:
    active = await _enqueue(harness, 100)
    queued = await _enqueue(harness, 101)
    ambient = await _enqueue(harness, 103, command=False)
    reload_task = asyncio.create_task(harness.runtime.command.slot.reload())
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S / 2):
            for waiter in (queued, ambient):
                with pytest.raises(SlotUnavailableError):
                    await waiter
    finally:
        blocked.set()
        await asyncio.gather(active, reload_task)
    fresh = await _enqueue(harness, 102)
    assert (await fresh).text
    assert [[c["samples"] for c in m.calls] for m in harness.fakes.command.models] == [[100], [102]]
