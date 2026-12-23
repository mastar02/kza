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
    engine.close_raises = True
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    errors, failed, refs = [], [], []
    original_close = _ExplodingCloseIterator.close
    original_submit = tts.slot.submit

    def watch_close(source):
        try:
            return original_close(source)
        except RuntimeError:
            failed.append(True)
            raise

    def watch_submit(call):
        pending = original_submit(call)
        refs.append(weakref.ref(pending))
        return pending

    monkeypatch.setattr(_ExplodingCloseIterator, "close", watch_close)
    monkeypatch.setattr(tts.slot, "submit", watch_submit)
    loop.set_exception_handler(lambda _loop, info: errors.append(info))
    try:
        async with asyncio.timeout(GATE_TIMEOUT_S):
            async with aclosing(tts.stream(opts)) as stream:
                assert (await anext(stream)).size
                while tts.slot.inflight:
                    await asyncio.sleep(0)
                # Fence the completed call and its delivery to the asyncio future.
                await tts.slot.run(lambda _: None)
                assert failed == [True] and refs[0]().done() and not refs[0]().cancelled()
            del stream
            await asyncio.sleep(0)
            gc.collect()
            await asyncio.sleep(0)
        assert not errors and refs[0]() is None
    finally:
        engine.close_raises = False
        loop.set_exception_handler(previous)
