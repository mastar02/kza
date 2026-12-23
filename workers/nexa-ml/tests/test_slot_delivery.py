"""Delivery of model iterator failures through both real ModelSlot lanes."""

import asyncio

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml.slot import ExecutorKind, InvalidInputError, ModelSlot, ResourceExhaustedError, SlotState


class _EndOfOutput(StopIteration):
    pass


class _FailedOutput:
    """A generator would convert StopIteration before it ever reached the slot."""

    def __init__(self, error):
        self.error = error

    def __iter__(self):
        return self

    def __next__(self):
        raise self.error


@pytest.mark.parametrize("kind", [ExecutorKind.DEDICATED, ExecutorKind.TO_THREAD])
@pytest.mark.parametrize(
    "failure, delivered, count",
    [
        (StopIteration, RuntimeError, 1),
        (_EndOfOutput, RuntimeError, 1),
        (LookupError, LookupError, 1),
        (InvalidInputError, InvalidInputError, 0),
        (MemoryError, ResourceExhaustedError, 1),
    ],
)
async def test_iterator_failure_reaches_caller_and_releases_capacity(kind, failure, delivered, count):
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    broken = loop.create_future()

    def record_error(_loop, context):
        if not broken.done():
            broken.set_result((context.get("message"), type(context.get("exception"))))

    model = object()
    slot = ModelSlot("delivery", "fake", "cpu", lambda: model, executor_kind=kind, max_pending=1)
    original = failure()
    releases = []
    loop.set_exception_handler(record_error)
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            await slot.load()
            slot.on_change = lambda: releases.append(slot.inflight)
            job = slot.submit(lambda _: next(_FailedOutput(original)))
            # No event-loop turn yet, even a fast worker still owns this reservation.
            assert slot.inflight == 1
            with pytest.raises(ResourceExhaustedError):
                slot.submit(lambda _: None)

            # A broken delivery callback can leave the future pending forever.
            await asyncio.wait((job, broken), return_when=asyncio.FIRST_COMPLETED)
            assert not broken.done(), broken.result()
            with pytest.raises(delivered) as caught:
                await slot.track(job)
            assert type(caught.value) is delivered
            if failure is delivered:
                assert caught.value is original
            else:
                assert caught.value.__cause__ is original
            assert slot.inflight == 0 and releases == [0]
            assert slot.state is SlotState.READY
            assert slot.snapshot().consecutive_failures == count

            assert await slot.run(lambda loaded: loaded) is model
            assert slot.inflight == 0 and releases == [0, 0]
            assert slot.state is SlotState.READY
            assert slot.snapshot().consecutive_failures == 0
            assert not broken.done(), broken.result()
    finally:
        loop.set_exception_handler(previous)
        slot.close()
