"""Dedicated ModelSlot shutdown while the loader still owns its thread."""

import asyncio
import gc
import threading
import weakref

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, SlotState, SlotUnavailableError


class _Model:
    def __init__(self, number: int):
        self.number = number


class _Lane:
    def __init__(self, pause_at: int = 0):
        self.pause_at = pause_at
        self.loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.workers = []
        self.models = []
        self.drops = []
        self.slot = ModelSlot(
            "synthetic",
            "fake",
            "cpu",
            self.load,
            executor_kind=ExecutorKind.DEDICATED,
            unloader=self.unload,
        )

    def load(self):
        self.workers.append(threading.current_thread())
        number = len(self.workers)
        if number == self.pause_at:
            self.loop.call_soon_threadsafe(self.entered.set)
            assert self.release.wait(GATE_TIMEOUT_S)
        model = _Model(number)
        self.models.append(weakref.ref(model))
        return model

    def unload(self, model):
        self.drops.append((model.number, threading.current_thread()))

    async def check_shutdown(self, count):
        # Closing is non-blocking. Observe the actual end of the dedicated
        # worker, including queued cleanup, without shutting it down for it.
        worker = self.workers[0]
        assert worker is not threading.current_thread()
        await asyncio.to_thread(worker.join, GATE_TIMEOUT_S)
        assert not worker.is_alive()
        # The worker has queued all release callbacks. Let the loop run them.
        await asyncio.sleep(0)
        assert self.workers == [worker] * count
        assert len(self.models) == count
        assert all(thread is worker for _, thread in self.drops)
        gc.collect()
        assert (
            self.slot.state,
            self.slot.inflight,
            [number for number, _ in self.drops],
            [n for n, ref in enumerate(self.models, 1) if ref() is not None],
        ) == (SlotState.UNAVAILABLE, 0, list(range(1, count + 1)), [])


async def test_shutdown_after_completed_reload():
    lane = _Lane()
    await lane.slot.load()
    await lane.slot.reload()
    assert lane.slot.state is SlotState.READY
    lane.slot.close()
    await lane.check_shutdown(2)


@pytest.mark.parametrize("number", [1, 2], ids=["load", "reload"])
async def test_close_during_loader_releases_even_the_late_model(number):
    lane = _Lane(pause_at=number)
    slot = lane.slot
    if number == 2:
        await slot.load()
    task = asyncio.create_task(slot.load() if number == 1 else slot.reload())
    try:
        await asyncio.wait_for(lane.entered.wait(), GATE_TIMEOUT_S)
        assert slot.inflight == 1
        slot.close()
        assert slot.state is SlotState.UNAVAILABLE
    finally:
        lane.release.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        (result,) = await asyncio.gather(task, return_exceptions=True)
    assert result is None or isinstance(result, asyncio.CancelledError | SlotUnavailableError)
    await lane.check_shutdown(number)


async def test_repeated_close_is_idempotent():
    lane = _Lane()
    await lane.slot.load()
    lane.slot.close()
    try:
        lane.slot.close()
    finally:
        await lane.check_shutdown(1)


@pytest.mark.parametrize("operation", ["load", "reload"])
async def test_closed_slot_rejects_lifecycle_without_phantom_inflight(operation):
    lane = _Lane()
    slot = lane.slot
    await slot.load()
    slot.close()
    await lane.check_shutdown(1)
    # A leaked reservation here would make the next reload wait forever.
    async with asyncio.timeout(GATE_TIMEOUT_S):
        for start in (getattr(slot, operation), slot.reload):
            with pytest.raises(SlotUnavailableError):
                await start()
            assert slot.state is SlotState.UNAVAILABLE
            assert slot.inflight == 0
    await lane.check_shutdown(1)
