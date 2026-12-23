"""Shutdown of the embedding lane, without owning or joining the loop's thread pool."""

import asyncio
import threading
import weakref

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, SlotState, SlotUnavailableError


class _Model:
    def __init__(self, number):
        self.number = number

    def vram_mib(self):
        return 17


class _Lane:
    def __init__(self, gate, *, fail=False):
        self.loop = asyncio.get_running_loop()
        self.owner = threading.current_thread()
        self.gate = gate
        self.fail = fail
        self.release = threading.Event()
        self.progress = asyncio.Event()
        self.serial = threading.Lock()
        self.errors = []
        self.calls = []
        self.models = []
        self.states = []
        self.slot = ModelSlot(
            "embed",
            "fake",
            "cpu",
            self.load,
            executor_kind=ExecutorKind.TO_THREAD,
            unloader=lambda model: self.step("unload", model.number),
            on_change=self.changed,
        )

    def changed(self):
        self.states.append(self.slot.state)
        self.progress.set()

    def step(self, op, number):
        # Probe overlap, never serialise calls on behalf of the slot.
        exclusive = self.serial.acquire(blocking=False)
        try:
            self.calls.append((op, number))
            if not exclusive:
                self.errors.append("overlap")
            if threading.current_thread() is self.owner:
                self.errors.append("on loop")
            elif (op, number) == self.gate:
                self.loop.call_soon_threadsafe(self.progress.set)
                if not self.release.wait(GATE_TIMEOUT_S):
                    self.errors.append("close blocked")
        finally:
            if exclusive:
                self.serial.release()

    def load(self):
        number = len(self.models) + 1
        self.step("load", number)
        if self.fail:
            raise RuntimeError("synthetic load failure")
        model = _Model(number)
        self.models.append(weakref.ref(model, lambda _: self.loop.call_soon_threadsafe(self.progress.set)))
        return model

    async def until(self, predicate):
        async with asyncio.timeout(GATE_TIMEOUT_S):
            while not predicate():
                self.progress.clear()
                await self.progress.wait()

    def closed(self):
        snapshot = self.slot.snapshot()
        assert self.slot.state is snapshot.state is SlotState.UNAVAILABLE
        assert snapshot.vram_mib == 0
        with pytest.raises(SlotUnavailableError):
            self.slot.submit(lambda _: pytest.fail("closed slot ran work"))

    def close(self):
        self.states.clear()
        self.slot.close()
        self.slot.close()
        self.closed()

    async def drained(self):
        # Once the last reference disappears, no later callback can unload that model.
        await self.until(lambda: self.slot.inflight == 0 and all(ref() is None for ref in self.models))
        self.closed()
        assert SlotState.READY not in self.states
        assert not self.errors
        assert [i for op, i in self.calls if op == "unload"] == list(range(1, len(self.models) + 1))


async def test_close_ready_hides_model_while_unload_is_blocked():
    lane = _Lane(("unload", 1))
    await lane.slot.load()
    assert lane.slot.snapshot().vram_mib == 17
    try:
        lane.close()
        # Distinguish disposal without an unload from an unload still in progress.
        await lane.until(lambda: lane.gate in lane.calls or lane.models[0]() is None)
        lane.closed()
        async with asyncio.timeout(GATE_TIMEOUT_S):
            for start in (lane.slot.load, lane.slot.reload):
                with pytest.raises(SlotUnavailableError):
                    await start()
        assert lane.gate in lane.calls
        assert lane.models[0]() is not None
    finally:
        lane.release.set()
    await lane.drained()


@pytest.mark.parametrize("number,fail", [(1, False), (1, True), (2, False)])
async def test_close_during_initial_or_replacement_loader(number, fail):
    lane = _Lane(("load", number), fail=fail)
    slot = lane.slot
    if number == 2:
        await slot.load()
    task = asyncio.create_task(slot.load() if number == 1 else slot.reload())
    try:
        await lane.until(lambda: lane.gate in lane.calls)
        assert slot.inflight == 1
        lane.close()
    finally:
        lane.release.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        with pytest.raises((SlotUnavailableError, asyncio.CancelledError)):
            await task
    await lane.drained()
    assert len(lane.models) == (0 if fail else number)


async def test_close_during_old_model_unload_prevents_a_replacement():
    lane = _Lane(("unload", 1))
    await lane.slot.load()
    task = asyncio.create_task(lane.slot.reload())
    try:
        await lane.until(lambda: lane.gate in lane.calls)
        assert lane.slot.state is SlotState.RELOADING
        lane.close()
    finally:
        lane.release.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        with pytest.raises((SlotUnavailableError, asyncio.CancelledError)):
            await task
    # close() returned before the existing unload finished. The second
    # open check must prevent even starting another native load.
    await lane.drained()
    assert lane.calls == [("load", 1), ("unload", 1)]
    assert len(lane.models) == 1


@pytest.mark.parametrize("reload_waiting", [False, True])
async def test_close_defers_unload_until_native_return(reload_waiting):
    lane = _Lane(("work", 1))
    slot = lane.slot
    await slot.load()
    work = slot.submit(lambda model: lane.step("work", model.number))
    try:
        await lane.until(lambda: lane.gate in lane.calls)
        if reload_waiting:
            reload = asyncio.create_task(slot.reload())
            await lane.until(lambda: slot.state is SlotState.RELOADING)
            # Let the slot-owned drain task reach the outstanding native call.
            await asyncio.sleep(0)
            assert slot.inflight == 1
        lane.close()
        if reload_waiting:
            async with asyncio.timeout(GATE_TIMEOUT_S):
                with pytest.raises((SlotUnavailableError, asyncio.CancelledError)):
                    await reload
        assert lane.calls == [("load", 1), ("work", 1)]
    finally:
        lane.release.set()
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await work
    await lane.drained()
    assert len(lane.models) == 1
