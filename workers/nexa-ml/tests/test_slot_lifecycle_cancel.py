"""Lifecycle cancellation originating in a loader or in a foreign shutdown thread."""

import asyncio
import concurrent.futures
import threading
import weakref

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, SlotState, SlotUnavailableError

pytestmark = pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])


@pytest.mark.parametrize(
    "failure", [asyncio.CancelledError, concurrent.futures.CancelledError], ids=["async", "native"]
)
@pytest.mark.parametrize("fail_at", [1, 2], ids=["load", "reload"])
async def test_loader_cancellation_leaves_slot_available_for_recovery(kind, failure, fail_at):
    attempts = 0

    def load():
        nonlocal attempts
        attempts += 1
        if attempts == fail_at:
            raise failure
        return attempts

    slot = ModelSlot("cancel", "fake", "cpu", load, executor_kind=kind)
    try:
        if fail_at == 2:
            await asyncio.wait_for(slot.load(), GATE_TIMEOUT_S)
        # The caller stays interested. Only the synchronous loader cancels.
        with pytest.raises((asyncio.CancelledError, SlotUnavailableError)):
            await asyncio.wait_for(slot.load() if fail_at == 1 else slot.reload(), GATE_TIMEOUT_S)
        assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 0)
        with pytest.raises(SlotUnavailableError):
            slot.submit(lambda _: None)
        await asyncio.wait_for(slot.reload(), GATE_TIMEOUT_S)
        assert slot.state is SlotState.READY
        assert await asyncio.wait_for(slot.run(lambda model: model), GATE_TIMEOUT_S) == fail_at + 1
        assert slot.inflight == 0
    finally:
        slot.close()


def test_foreign_close_during_native_reload_keeps_task_and_notifications_on_owner(kind):
    owner = threading.current_thread()
    violations = []

    class WatchedTask(asyncio.Task):
        def cancel(self, msg=None):
            if threading.current_thread() is not owner:
                # Record the bug before debug asyncio can strand a half-cancelled
                # task. Forward only the offending operation for safe teardown.
                violations.append("Task.cancel")
                self.get_loop().call_soon_threadsafe(super().cancel, msg)
                return True
            return super().cancel(msg)

    class Model:
        def __init__(self, generation):
            self.generation = generation

    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_task_factory(lambda loop, coro, **kw: WatchedTask(coro, loop=loop, **kw))
        entered, closed, idle = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release = threading.Event()
        models, drops = [], []

        def load():
            model = Model(len(models) + 1)
            models.append(weakref.ref(model))
            if model.generation == 2:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(2 * GATE_TIMEOUT_S)
            return model

        def changed():
            if threading.current_thread() is not owner:
                violations.append("on_change")
            if slot.state is SlotState.UNAVAILABLE:
                loop.call_soon_threadsafe((closed if slot.inflight else idle).set)

        def close_twice():
            assert threading.current_thread() is not owner
            slot.close()
            slot.close()

        slot = ModelSlot(
            "cancel",
            "fake",
            "cpu",
            load,
            executor_kind=kind,
            unloader=lambda model: drops.append(model.generation),
            on_change=changed,
        )
        try:
            await slot.load()
            pending = asyncio.create_task(slot.reload())
            try:
                await entered.wait()
                assert (slot.state, slot.inflight) == (SlotState.RELOADING, 1)
                await asyncio.to_thread(close_twice)
                await closed.wait()
                assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 1)
            finally:
                release.set()
            (outcome,) = await asyncio.gather(pending, return_exceptions=True)
            assert isinstance(outcome, asyncio.CancelledError | SlotUnavailableError)
            await idle.wait()
            assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 0)
            assert drops == [1, 2]
            assert all(ref() is None for ref in models)
        finally:
            slot.close()

    with asyncio.Runner(debug=True, loop_factory=asyncio.new_event_loop) as runner:
        runner.run(asyncio.wait_for(exercise(), GATE_TIMEOUT_S))
    assert not violations
