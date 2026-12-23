"""A foreign close in the synchronous gaps on either side of a model swap."""

import asyncio
import threading

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, SlotState, SlotUnavailableError


@pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])
@pytest.mark.parametrize("edge", [SlotState.LOADING, SlotState.READY, SlotState.RELOADING])
async def test_foreign_close_after_transition_notifies_owner_once(kind, edge):
    loop = asyncio.get_running_loop()
    owner = threading.current_thread()
    disposed = asyncio.Event()
    loaded, dropped, changes, closed_by = [], [], [], []
    model = object()

    def load():
        loaded.append(model)
        return model

    def unload(value):
        dropped.append(value)
        loop.call_soon_threadsafe(disposed.set)

    def close():
        slot.close()
        closed_by.append(threading.current_thread())

    def observe():
        source = "capacity" if slot.releasing else "state"
        changes.append((threading.current_thread(), slot.state, slot.inflight, source))

    class WatchedSlot(ModelSlot):
        releasing = False

        def _release(self, *args, **kwargs):
            # A failed dispatch can also return a permit at UNAVAILABLE. Its
            # observer call must never stand in for the close notification.
            self.releasing = True
            try:
                super()._release(*args, **kwargs)
            finally:
                self.releasing = False

        def _transition(self, state):
            super()._transition(state)
            if state is edge:
                assert threading.current_thread() is owner
                assert (self.state, self.inflight) == (edge, 0)
                # READY is reached after the native load has returned capacity.
                assert changes == before_close
                # Hold the owner here, outside the admission lock, until the
                # other thread has returned from close().
                closer = threading.Thread(target=close, daemon=True)
                closer.start()
                closer.join(GATE_TIMEOUT_S)
                assert not closer.is_alive()
                assert closed_by == [closer]
                assert self.state is SlotState.UNAVAILABLE

    # The production constructor runs before asyncio.run().
    slot = await asyncio.to_thread(
        WatchedSlot, "edge", "fake", "cpu", load, executor_kind=kind, unloader=unload
    )
    before_close = [(owner, SlotState.LOADING, 0, "capacity")] if edge is SlotState.READY else []
    try:
        async with asyncio.timeout(2 * GATE_TIMEOUT_S):
            if edge is SlotState.RELOADING:
                await slot.load()
            slot.on_change = observe
            operation = slot.reload if edge is SlotState.RELOADING else slot.load
            (result,) = await asyncio.gather(operation(), return_exceptions=True)
            assert len(closed_by) == 1 and closed_by[0] is not owner
            if edge is not SlotState.LOADING:
                await disposed.wait()
            fence = asyncio.Event()
            loop.call_soon(fence.set)
            await fence.wait()
            assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 0)
            assert loaded == dropped == ([] if edge is SlotState.LOADING else [model])
            with pytest.raises(SlotUnavailableError):
                slot.submit(lambda _: None)
            # Stop at the transition, before reload can install a shielded swap.
            rejected = isinstance(result, SlotUnavailableError)
            expected = before_close + [(owner, SlotState.UNAVAILABLE, 0, "state")]
            assert rejected and changes == expected, (result, changes)
    finally:
        slot.close()


@pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])
@pytest.mark.parametrize("edge", [SlotState.READY, SlotState.RELOADING])
async def test_close_from_state_observer_cannot_announce_success(kind, edge):
    loop = asyncio.get_running_loop()
    disposed = asyncio.Event()
    made, released = [], []

    def load():
        made.append(object())
        return made[-1]

    def unload(model):
        released.append(model)
        loop.call_soon_threadsafe(disposed.set)

    slot = ModelSlot(
        "observer",
        "fake",
        "cpu",
        load,
        executor_kind=kind,
        unloader=unload,
    )
    changes = []

    def observe():
        changes.append(slot.state)
        if slot.state is edge:
            slot.close()

    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            if edge is SlotState.RELOADING:
                await slot.load()
            slot.on_change = observe
            with pytest.raises(SlotUnavailableError):
                await (slot.reload() if edge is SlotState.RELOADING else slot.load())
            await disposed.wait()
            assert len(made) == 1 and released == made
            assert changes[-2:] == [edge, SlotState.UNAVAILABLE]
            assert (slot.state, slot.inflight) == (SlotState.UNAVAILABLE, 0)
    finally:
        slot.close()
