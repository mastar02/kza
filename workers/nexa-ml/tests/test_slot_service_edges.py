"""Admission through the real streaming RPC, with the synthetic Kokoro adapter."""

import asyncio
import gc
import threading
import weakref
from contextlib import aclosing

import grpc
import pytest
from conftest import GATE_TIMEOUT_S, Harness, _ExplodingCloseIterator

from nexa_ml.pb import common_pb2, ml_pb2


@pytest.mark.parametrize("fill", [False, True], ids=["no-waiters", "cancelled-waiters"])
async def test_tts_replacement_can_queue_behind_active_producer(harness: Harness, fill):
    gate = threading.Event()
    harness.fakes.tts_gates.append(gate)
    engine = harness.fakes.tts_engines[0]
    slot = harness.runtime.tts.slot
    capacity = harness.runtime.config.max_pending if fill else 1
    if fill:
        assert capacity > 1
    calls = []

    def stream(voice="ef_dora"):
        request = ml_pb2.SynthesizeRequest(text="Prueba sintética.", voice=voice)
        call = harness.stub.SynthesizeStream(request, timeout=GATE_TIMEOUT_S)
        calls.append(call)
        return call

    try:
        async with asyncio.timeout(GATE_TIMEOUT_S / 2):
            first = stream().__aiter__()
            assert (await anext(first)).sequence == 0
            waiting = [stream() for _ in range(capacity - 1)]
            while slot.inflight != capacity:
                await asyncio.sleep(0)
            if waiting:
                # With all reservations still live, backpressure is mandatory.
                assert await stream("em_alex").code() == grpc.StatusCode.RESOURCE_EXHAUSTED
                assert slot.inflight == capacity
            for call in waiting:
                assert call.cancel()
            # Wait for server-side cancellation of every handler, not merely
            # local cancellation of the corresponding client calls.
            while True:
                health = await harness.stub.GetHealth(common_pb2.Empty())
                if f"rpc_cancelled={len(waiting)}" in health.base.detail.split():
                    break
            reserved = slot.inflight
            replacement = stream("em_alex")
            while slot.inflight == reserved and not replacement.done():
                await asyncio.sleep(0)
            early_status = await replacement.code() if replacement.done() else None
            assert engine.pulled == 1
            gate.set()
            assert [chunk.is_final async for chunk in first][-1]
            assert (reserved, early_status) == (1, None)
            assert [chunk.is_final async for chunk in replacement][-1]
            assert await replacement.code() == grpc.StatusCode.OK
            assert engine.requests == [("ef_dora", 1.0), ("em_alex", 1.0)]
            assert slot.inflight == 0
    finally:
        gate.set()
        for call in calls:
            call.cancel()


async def test_closed_stream_observes_a_finished_producer_exception(harness, monkeypatch):
    # Consume one chunk, then abandon the stream after the worker failed
    # closing the producer. No pending reader remains to await that failure.
    tts = harness.runtime.tts
    opts = tts.options(text="Prueba sintética.", voice="ef_dora", lang_code="", speed=1)
    engine = harness.fakes.tts_engines[0]
    previous_close_raises = engine.close_raises
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    errors, failed, consumed = [], [], []
    producer = None
    delivered = asyncio.Event()
    original_close = _ExplodingCloseIterator.close
    original_submit = tts.slot.submit

    def watch_close(source):
        try:
            return original_close(source)
        except RuntimeError as exc:
            failed.append(exc)
            raise

    def watch_submit(call):
        nonlocal producer
        assert producer is None
        pending = original_submit(call)
        producer = weakref.ref(pending)
        pending.add_done_callback(lambda _: delivered.set())
        # Observe only the stream's own call to the public Future API. Saving
        # a bound method here would keep the producer alive across collection.
        original_exception = type(pending).exception

        def observe_exception():
            exc = original_exception(producer())
            consumed.append(len(failed) == 1 and exc is failed[0])
            return exc

        pending.exception = observe_exception
        return pending

    monkeypatch.setattr(_ExplodingCloseIterator, "close", watch_close)
    try:
        engine.close_raises = True
        loop.set_exception_handler(lambda _loop, info: errors.append(info))
        async with asyncio.timeout(GATE_TIMEOUT_S):
            async with aclosing(tts.stream(opts)) as stream:
                with monkeypatch.context() as patch:
                    patch.setattr(tts.slot, "submit", watch_submit)
                    assert (await anext(stream)).size
                await delivered.wait()
                # The lane barrier uses the original submit, never the spy.
                await tts.slot.run(lambda _: None)
                assert len(failed) == 1 and producer().done() and not producer().cancelled()
                assert not consumed
            failed.clear()  # Drop the traceback before checking for retained futures.
            del stream
            await asyncio.sleep(0)
            gc.collect()
            await asyncio.sleep(0)
        assert not errors and producer() is None
        # A failed cancel() on a completed future can silence the loop's
        # diagnostic even when the stream never retrieved the exception.
        assert consumed == [True]
    finally:
        engine.close_raises = previous_close_raises
        loop.set_exception_handler(previous)
