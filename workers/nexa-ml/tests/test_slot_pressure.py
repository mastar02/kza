"""Pressure on an actual dedicated model lane, without a backend or RPC."""

import asyncio
import gc
import threading
import weakref
from functools import partial

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, ModelSlot, ResourceExhaustedError, SlotState


@pytest.fixture
async def dedicated():
    generations = iter((1, 2))
    slot = ModelSlot(
        "pressure",
        "fake",
        "cpu",
        lambda: next(generations),
        executor_kind=ExecutorKind.DEDICATED,
        max_pending=5,
    )
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            await slot.load()
            executor = slot._executor
            assert executor is not None
            # Put a fence behind the initial drain before counting native submits.
            worker = await asyncio.wrap_future(executor.submit(threading.current_thread))
            await asyncio.sleep(0)
            assert slot.inflight == 0 and worker is not threading.current_thread()
        yield slot, executor, worker
    finally:
        slot.close()


class _Discarded:
    """The callable itself stands in for a request owning a model input."""

    def __init__(self, calls):
        self.calls = calls

    def __call__(self, model):
        self.calls.append("discarded")


async def test_one_drain_releases_cancelled_waiters_and_runs_survivors_in_order(dedicated, monkeypatch):
    slot, executor, worker = dedicated
    loop = asyncio.get_running_loop()
    owner = threading.current_thread()
    entered, release = asyncio.Event(), threading.Event()
    changes = asyncio.Queue()
    slot.on_change = lambda: changes.put_nowait((threading.current_thread(), slot.inflight))
    calls, submits, refs = [], [], []
    submit = executor.submit

    def count(*args, **kwargs):
        submits.append(threading.current_thread())
        return submit(*args, **kwargs)

    def infer(number, model):
        calls.append(number)
        assert threading.current_thread() is worker and model == 1
        if number == 0:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(GATE_TIMEOUT_S)
        if number == 2:
            raise ValueError("synthetic failure")
        return number

    with monkeypatch.context() as patch:
        patch.setattr(executor, "submit", count)
        try:
            async with asyncio.timeout(GATE_TIMEOUT_S):
                running = slot.submit(partial(infer, 0))
                await entered.wait()
                assert running.cancel()  # The caller leaves. Native work is still running.
                survivors = []
                for number in (1, 2, 3):
                    survivors.append(slot.submit(partial(infer, number)))
                    for _ in range(16):
                        payload = _Discarded(calls)
                        job = slot.submit(payload)
                        refs.extend((weakref.ref(payload), weakref.ref(job)))
                        assert job.cancel()
                        del job, payload
                        assert await changes.get() == (owner, number + 1)

                survivors.append(slot.submit(partial(infer, 4)))
                with pytest.raises(ResourceExhaustedError):
                    slot.submit(_Discarded(calls))
                gc.collect()
                assert all(ref() is None for ref in refs)
                assert slot.inflight == 5 and changes.empty()
                assert calls == [0] and submits == [owner]

                release.set()
                first, failed, third, last = survivors
                assert await slot.track(first) == 1
                with pytest.raises(ValueError, match="^synthetic failure$"):
                    await slot.track(failed)
                assert slot.snapshot().consecutive_failures == 1
                assert await slot.track(third) == 3
                assert await slot.track(last) == 4
                assert slot.snapshot().consecutive_failures == 0
                for remaining in range(4, -1, -1):
                    assert await changes.get() == (owner, remaining)
                assert changes.empty() and slot.inflight == 0
                assert calls == [0, 1, 2, 3, 4] and submits == [owner]
        finally:
            release.set()


async def test_sync_submit_failure_rolls_back_job_and_permit(dedicated, monkeypatch):
    slot, executor, _ = dedicated
    changes, calls = [], []
    slot.on_change = lambda: changes.append((threading.current_thread(), slot.inflight))

    def reject(*args, **kwargs):
        raise RuntimeError("synthetic submit failure")

    with monkeypatch.context() as patch:
        patch.setattr(executor, "submit", reject)
        payload = _Discarded(calls)
        ref = weakref.ref(payload)
        with pytest.raises(RuntimeError, match="^synthetic submit failure$"):
            slot.submit(payload)
        del payload
    gc.collect()
    assert ref() is None
    assert changes == [(threading.current_thread(), 0)]
    assert slot.state is SlotState.READY and slot.inflight == 0
    async with asyncio.timeout(GATE_TIMEOUT_S):
        assert await slot.run(lambda model: model) == 1
        await slot.reload()
        assert await slot.run(lambda model: model) == 2
        await asyncio.sleep(0)
    assert slot.inflight == 0 and not calls


@pytest.mark.parametrize("yield_first", [False, True], ids=["same-turn", "next-turn"])
async def test_cancel_acknowledged_before_worker_can_pick_waiter(dedicated, yield_first):
    slot, _, _ = dedicated
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release, reached_tail = threading.Event(), threading.Event()
    calls = []

    def hold(model):
        calls.append("active")
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)

    def tail(model):
        calls.append("tail")
        reached_tail.set()

    first = slot.submit(hold)
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        waiter = slot.submit(_Discarded(calls))
        last = slot.submit(tail)
        assert waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert calls == ["active"]
        if yield_first:
            await asyncio.sleep(0)
    finally:
        release.set()

    # Deliberately keep this loop turn open until the independent worker has
    # passed the cancelled position. Neither native callback waits on the loop.
    assert reached_tail.wait(GATE_TIMEOUT_S)
    async with asyncio.timeout(GATE_TIMEOUT_S):
        await asyncio.gather(first, last)
    assert slot.inflight == 0
    assert calls == ["active", "tail"]
