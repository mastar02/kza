"""CPU slot pressure on small shared executors, without loading an embedding model."""

import asyncio
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, ResourceExhaustedError


@asynccontextmanager
async def _busy(workers=1):
    # The function-scoped test loop owns this pool, including its shutdown.
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=workers))
    slot = ModelSlot("embed", "fake", "cpu", object, executor_kind=ExecutorKind.TO_THREAD, max_pending=4)
    entered, idle = asyncio.Event(), asyncio.Event()
    release = threading.Event()

    def hold(model):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(2 * GATE_TIMEOUT_S)

    def changed():
        if not slot.inflight:
            idle.set()

    try:
        await asyncio.wait_for(slot.load(), GATE_TIMEOUT_S)
        slot.on_change = changed
        active = slot.submit(hold)
        try:
            await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
            yield slot, active
        finally:
            release.set()
            await asyncio.wait_for(idle.wait(), GATE_TIMEOUT_S)
            if not active.cancelled():
                await active
            assert slot.inflight == 0
    finally:
        slot.close()


class _Input:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, model):
        self.calls.append("cancelled")


async def test_waiters_release_inputs_and_capacity_while_cancelled_native_call_still_runs():
    calls, refs, waiting = [], [], []
    async with _busy() as (slot, active):
        assert active.cancel()
        for _ in range(3):
            request = _Input(calls)
            refs.append(weakref.ref(request))
            waiting.append(slot.submit(request))
            del request
        with pytest.raises(ResourceExhaustedError):
            slot.submit(_Input(calls))
        for job in waiting:
            assert job.cancel()
        # Capacity is available now, even if gather never yields for a
        # collection of futures already cancelled in this event-loop turn.
        assert slot.inflight == 1
        # Keep the cancelled handles alive. They must not own the native inputs.
        results = await asyncio.gather(*waiting, return_exceptions=True)
        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        gc.collect()
        assert (slot.inflight, sum(ref() is not None for ref in refs)) == (1, 0)
        survivors = [slot.submit(lambda _, i=i: calls.append(i)) for i in range(3)]
        with pytest.raises(ResourceExhaustedError):
            slot.submit(_Input(calls))
        assert not calls
    await asyncio.gather(*survivors)
    assert calls == [0, 1, 2]


async def test_withdrawn_call_does_not_run_when_native_gate_opens():
    calls = []
    async with _busy() as (slot, _):
        first = slot.submit(lambda _: calls.append(1))
        withdrawn = slot.submit(_Input(calls))
        last = slot.submit(lambda _: calls.append(2))
        assert withdrawn.cancel()
        # Open the gate in this same loop turn.
    await asyncio.gather(first, last)
    assert withdrawn.cancelled()
    assert calls == [1, 2]


async def test_fifo_per_submission_context_and_shared_pool_after_close():
    sender = ContextVar("sender", default=None)
    scratch = ContextVar("scratch", default=None)
    seen, waiting = [], []

    def read(index, model):
        seen.append((index, sender.get(), scratch.get()))
        # A native call need not restore the caller's bindings, even on error.
        scratch.set(index)
        sender.set("changed")
        if index == 2:
            raise ValueError("synthetic")
        return index

    async with _busy() as (slot, _):
        for index, name in enumerate(("one", None, "three"), 1):
            token = sender.set(name)
            try:
                waiting.append(slot.submit(partial(read, index)))
            finally:
                sender.reset(token)
        assert not seen
    first, failed, last = waiting
    assert await first == 1
    with pytest.raises(ValueError, match="^synthetic$"):
        await failed
    assert await last == 3
    assert seen == [(1, "one", None), (2, None, None), (3, "three", None)]
    assert (sender.get(), scratch.get()) == (None, None)
    # No to_thread context copy here. Check the shared worker itself after close.
    loop = asyncio.get_running_loop()
    assert await loop.run_in_executor(None, lambda: (sender.get(), scratch.get())) == (None, None)


async def test_model_backlog_leaves_shared_worker_free_for_unrelated_work():
    calls = []
    async with _busy(workers=2) as (slot, active):
        waiting = [slot.submit(lambda _, i=i: calls.append(i)) for i in range(3)]
        # Submit through the same shared pool after all three waiters.
        async with asyncio.timeout(GATE_TIMEOUT_S):
            worker = await asyncio.create_task(asyncio.to_thread(threading.current_thread))
        assert worker is not threading.current_thread()
        assert not active.done() and not calls
    await asyncio.gather(*waiting)
    assert calls == [0, 1, 2]
