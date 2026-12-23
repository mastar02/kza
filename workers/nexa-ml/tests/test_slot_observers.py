"""Health observers and native error delivery through both model lanes."""

import asyncio
import concurrent.futures
import threading

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, SlotState, SlotUnavailableError

pytestmark = pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])


@pytest.mark.parametrize("foreign", [False, True], ids=["owner", "other-thread"])
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "running"])
async def test_repeated_close_notifies_owner_once_before_any_native_release(kind, foreign, busy):
    loop = asyncio.get_running_loop()
    owner = threading.current_thread()
    entered, disposed = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    changes = []
    slot = ModelSlot(
        "observer",
        "fake",
        "cpu",
        object,
        executor_kind=kind,
        unloader=lambda _: loop.call_soon_threadsafe(disposed.set),
    )

    def hold(model):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(2 * GATE_TIMEOUT_S)

    def changed():
        # Record even a misdirected callback without touching asyncio off-loop.
        changes.append((threading.current_thread(), slot.state, slot.inflight))

    def close_twice():
        assert (threading.current_thread() is not owner) == foreign
        slot.close()
        slot.close()

    job = None
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            await slot.load()
            assert slot.state is SlotState.READY and slot.inflight == 0
            slot.on_change = changed
            if busy:
                job = slot.submit(hold)
                await entered.wait()
            if foreign:
                await asyncio.to_thread(close_twice)
            else:
                close_twice()
            # Fence notifications already posted to the loop, keeping any work blocked.
            fence = asyncio.Event()
            loop.call_soon(fence.set)
            await fence.wait()
            at_close = changes.copy()
            assert slot.state is SlotState.UNAVAILABLE
            assert slot.inflight == int(busy)
    finally:
        release.set()
        slot.close()
        if job is not None:
            await asyncio.wait_for(job, GATE_TIMEOUT_S)
    await asyncio.wait_for(disposed.wait(), GATE_TIMEOUT_S)
    assert at_close == [(owner, SlotState.UNAVAILABLE, int(busy))]
    # A returning call announces a distinct change of capacity.
    assert changes == at_close + ([(owner, SlotState.UNAVAILABLE, 0)] if busy else [])
    assert slot.inflight == 0


@pytest.mark.parametrize("fail_at", [1, 2], ids=["load", "reload"])
async def test_exhausted_loader_is_unavailable_and_can_recover(kind, fail_at):
    attempts = 0
    exhausted = StopIteration()

    def load():
        nonlocal attempts
        attempts += 1
        if attempts == fail_at:
            raise exhausted
        return attempts

    slot = ModelSlot("observer", "fake", "cpu", load, executor_kind=kind)
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            if fail_at == 2:
                await slot.load()
                assert slot.state is SlotState.READY
            with pytest.raises(SlotUnavailableError) as caught:
                await (slot.load() if fail_at == 1 else slot.reload())
            # Python 3.13 Future.set_exception converts StopIteration to RuntimeError.
            assert isinstance(caught.value.__cause__, RuntimeError)
            assert caught.value.__cause__.__cause__ is exhausted
            assert slot.state is SlotState.UNAVAILABLE and slot.inflight == 0
            with pytest.raises(SlotUnavailableError):
                slot.submit(lambda _: None)
            await slot.reload()
            assert slot.state is SlotState.READY
            assert await slot.run(lambda model: model) == fail_at + 1
            assert slot.inflight == 0
    finally:
        slot.close()


@pytest.mark.parametrize("prior", [0, 1])
async def test_native_cancellation_preserves_failure_count(kind, prior):
    def fail(model):
        raise LookupError

    def cancel(model):
        raise concurrent.futures.CancelledError

    slot = ModelSlot("observer", "fake", "cpu", object, executor_kind=kind)
    try:
        await asyncio.wait_for(slot.load(), GATE_TIMEOUT_S)
        if prior:
            with pytest.raises(LookupError):
                await asyncio.wait_for(slot.run(fail), GATE_TIMEOUT_S)
        assert slot.snapshot().consecutive_failures == prior
        # A timeout must escape as TimeoutError, never satisfy the cancellation oracle.
        with pytest.raises((asyncio.CancelledError, concurrent.futures.CancelledError)) as caught:
            await asyncio.wait_for(slot.run(cancel), GATE_TIMEOUT_S)
        assert (type(caught.value), slot.snapshot().consecutive_failures) == (asyncio.CancelledError, prior)
        assert slot.state is SlotState.READY and slot.inflight == 0
        assert await asyncio.wait_for(slot.run(lambda _: 7), GATE_TIMEOUT_S) == 7
        assert slot.snapshot().consecutive_failures == 0
    finally:
        slot.close()


@pytest.mark.parametrize("failure", [concurrent.futures.InvalidStateError, concurrent.futures.CancelledError])
async def test_native_future_errors_match_event_loop_delivery(kind, failure):
    reference = concurrent.futures.Future()
    reference.set_exception(failure("fixture", 3))
    with pytest.raises((asyncio.InvalidStateError, asyncio.CancelledError)) as expected:
        await asyncio.wrap_future(reference)

    def call(_model):
        raise failure("fixture", 3)

    slot = ModelSlot("observer", "fake", "cpu", object, executor_kind=kind)
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            await slot.load()
            with pytest.raises(type(expected.value)) as actual:
                await slot.run(call)
            assert type(actual.value) is type(expected.value)
            assert actual.value.args == expected.value.args
            assert slot.inflight == 0 and slot.state is SlotState.READY
            assert slot.snapshot().consecutive_failures == int(
                failure is concurrent.futures.InvalidStateError
            )
    finally:
        slot.close()
