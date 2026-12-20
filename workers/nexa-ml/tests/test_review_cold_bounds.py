"""FT56-BND. Couple a synthetic RPC clock to cold native calls on the real lane.

The synthetic costs exercise the budget boundaries. A native constructor
can consume time without consulting stop until it returns.
"""

import asyncio
import threading
from types import SimpleNamespace

import grpc
import pytest
import test_review_spanish as resources
import test_review_spanish_lane as lane
import test_spanish_service as service
from conftest import GATE_TIMEOUT_S

from nexa_ml import review, server
from nexa_ml.config import MlConfig
from nexa_ml.review_spanish import SpanishReader

export = resources.export


class Call:
    """Report RPC expiry separately from delivery of its completion callback."""

    def __init__(self, interrupt):
        self.ms = 0
        self.reply_ms = None
        self.loop = asyncio.get_running_loop()
        self.callbacks = []
        self.revoked = False
        self.delivered = threading.Event()
        self.interrupt = interrupt
        self.late_starts = []

    def monotonic(self):
        return self.ms / 1000

    def time_remaining(self):
        return max(0, 18_000 - self.ms) / 1000

    def done(self):
        return self.revoked

    cancelled = done

    def add_done_callback(self, callback):
        self.callbacks.append(callback)

    async def abort(self, code, detail):
        assert code in (
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.CANCELLED,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        )
        raise grpc.aio.AbortError()

    def revoke(self):
        self.revoked = True
        for callback in self.callbacks:
            callback(self)
        self.delivered.set()

    def spend(self, phase, ms):
        if self.revoked or self.ms >= 18_000:
            self.late_starts.append(phase)
        self.ms += ms
        if self.interrupt == (phase, "expire"):
            self.ms = 18_001
        elif self.interrupt == (phase, "revoke"):
            # Notify the owner on its loop before the native future completes.
            self.loop.call_soon_threadsafe(self.revoke)
            assert self.delivered.wait(GATE_TIMEOUT_S)


async def run(fakes, export, patch, *, enabled, stall=0, interrupt=None, literal=True):
    clock = Call(interrupt)
    patch.setattr(review, "time", clock)
    fakes.review.load_hook = lambda: clock.spend("large", 100 if interrupt else 4300)
    fakes.review.hook = lambda: clock.spend("decode", 9000)

    def wake(pcm, rate=10, *, stop):
        # Exercise the actual interrupt in the new late-loading order too.
        clock.spend(rate, 100 if interrupt else {10: 400, 11: 500, 12: 550}[rate])
        return lane.native.BASE if rate == 10 else (0.5, 1)

    def wn9(phase, stop, pcm=None):
        load = 100 if interrupt else 1500
        clock.spend(phase, load if pcm is None else 350)

    session = export.InferenceSession

    def open_session(data, **kwargs):
        clock.spend(data.decode(), stall if data == b"encoder" else 0)
        return session(data, **kwargs)

    patch.setattr(export, "InferenceSession", open_session)
    worker = review.ReviewWhisper(
        fakes.review,
        SimpleNamespace(evaluate=wake, evaluate_rate=wake),
        literal=lane.Literal(wn9),
        spanish=SpanishReader(export.folder),
    )
    rpc = server.MlServicer(SimpleNamespace(config=MlConfig(), review=worker))
    request = service.request(enabled=enabled)
    request.include_literal_probe = literal
    try:
        try:
            result = await rpc.Transcribe(request, clock)
        except (grpc.aio.AbortError, asyncio.CancelledError):
            assert clock.revoked or not clock.time_remaining()
            result = None
        clock.reply_ms = clock.ms  # Do not charge shutdown to the RPC.
        return clock, result
    finally:
        worker.close()
        await worker.wait_closed()


@pytest.mark.parametrize("stall", [1001, 1350, 1700, 2750, 3250])
async def test_slow_optional_setup_preserves_prior_review_within_rpc(fakes, export, monkeypatch, stall):
    # With 12.2 s left after Large and WN9 setup, the original decoder needs
    # exactly its 9 s reserve and the complete replay takes 1.8 of its 2 s.
    with monkeypatch.context() as patch:
        before, reference = await run(fakes, export, patch, enabled=False)
    assert before.reply_ms == 16_600 and reference.text
    assert reference.wake_replay.HasField("rates")
    assert reference.wake_replay.HasField("literal_probe")
    clock, current = await run(fakes, export, monkeypatch, enabled=True, stall=stall)
    assert clock.reply_ms <= 18_000
    assert current is not None and current.HasField("wake_replay")
    assert current.wake_replay.HasField("rates")
    assert current.wake_replay.HasField("literal_probe")
    for result in (reference, current):
        result.ClearField("latency_ms")
        result.wake_replay.ClearField("spanish_pair")
    assert current == reference


@pytest.mark.parametrize("action", ["expire", "revoke"])
@pytest.mark.parametrize(
    "phase,enabled,literal", [("large", False, False), ("large", True, True), ("encoder", True, True)]
)
async def test_no_new_native_work_when_setup_outlives_rpc(
    phase, action, enabled, literal, fakes, export, monkeypatch
):
    clock, result = await run(
        fakes, export, monkeypatch, enabled=enabled, interrupt=(phase, action), literal=literal
    )
    assert clock.revoked if action == "revoke" else not clock.time_remaining()
    assert not clock.late_starts
    assert result is None or not result.HasField("wake_replay")
