"""Initial loads must not queue another swap behind an occupied model lane."""

import asyncio
import threading

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, ResourceExhaustedError, SlotState, SlotUnavailableError

pytestmark = pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])


@pytest.mark.parametrize(
    "first, retry, expected",
    [
        ("cancelled", "load", SlotState.UNAVAILABLE),
        ("cancelled", "reload", SlotState.UNAVAILABLE),
        ("load", "load", SlotState.LOADING),
        ("reload", "load", SlotState.RELOADING),
        ("inference", "load", SlotState.READY),
    ],
)
async def test_occupied_lane_rejects_load_but_reload_can_drain(kind, first, retry, expected):
    loop = asyncio.get_running_loop()
    entered, competing = asyncio.Event(), asyncio.Event()
    idle = asyncio.Event()
    release = threading.Event()
    loads = 0

    def hold():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(2 * GATE_TIMEOUT_S)

    def build():
        nonlocal loads
        loads += 1
        if (first in ("cancelled", "load") and loads == 1) or (first == "reload" and loads == 2):
            hold()
        return loads

    def infer(model):
        assert model == 1
        hold()

    slot = ModelSlot("admission", "fake", "cpu", build, executor_kind=kind)

    def changed():
        if not slot.inflight:
            idle.set()

    async def compete():
        # Let reload's slot-owned drain task start before observing admission.
        loop.call_soon(competing.set)
        await (slot.load() if retry == "load" else slot.reload())

    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            if first in ("reload", "inference"):
                await slot.load()
            if first == "inference":
                original = asyncio.create_task(slot.run(infer))
            else:
                original = asyncio.create_task(slot.reload() if first == "reload" else slot.load())
            await entered.wait()
            slot.on_change = changed
            if first == "cancelled":
                assert original.cancel()
                await asyncio.gather(original, return_exceptions=True)
                assert original.cancelled()
                with pytest.raises(SlotUnavailableError):
                    slot.submit(lambda _: None)
            assert (slot.state, slot.inflight) == (expected, 1)

            contender = asyncio.create_task(compete())
            await competing.wait()
            # Never wait for a contender that may have queued behind our gate.
            admission = (contender.done(), slot.state, slot.inflight)
            release.set()
            prior, outcome = await asyncio.gather(original, contender, return_exceptions=True)
            # Both callers can finish before the cancelled load actually returns.
            await idle.wait()
            if first == "cancelled":
                assert isinstance(prior, asyncio.CancelledError)
            else:
                assert prior is None
            if retry == "load":
                assert (admission, loads) == ((True, expected, 1), 2 if first == "reload" else 1)
                assert isinstance(outcome, ResourceExhaustedError)
                assert slot.state is (SlotState.UNAVAILABLE if first == "cancelled" else SlotState.READY)
            else:
                assert admission == (False, SlotState.RELOADING, 1)
                assert outcome is None and loads == 2
                assert slot.state is SlotState.READY
                assert await slot.run(lambda model: model) == 2
            assert slot.inflight == 0
    finally:
        release.set()
        slot.close()
