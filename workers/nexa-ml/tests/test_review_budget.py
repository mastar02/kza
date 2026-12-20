"""RPC budgets for private CPU comparisons. No sockets, models or timed sleeps."""

import asyncio
from functools import partial
from types import SimpleNamespace

import pytest
from conftest import pcm

from nexa_ml import review, server
from nexa_ml.pb import ml_pb2
from nexa_ml.wake_replay import Peaks


@pytest.mark.parametrize(
    ("age_ms", "remaining", "state", "budget"),
    [
        (17960, None, "open", None),  # Legacy client, only 40 ms to deliver the text.
        (17900, None, "open", None),  # Exactly the reserved reply margin.
        (17960, 4.0, "open", None),
        (1000, 0.04, "open", None),
        (1000, None, "cancelled", None),
        (1000, 2.0, "done", None),
        (1000, None, "open", 2.0),
        (1000, 0.45, "open", 0.35),
        (17500, 1.0, "open", 0.4),
        (17500, None, "open", 0.4),
    ],
)
async def test_review_preserves_text_and_bounds_optional_replay(
    fakes, monkeypatch, caplog, age_ms, remaining, state, budget
):
    # Simulate time spent loading and transcribing on the server clock.
    # Patch the module references, leaving the actual event loop clock alone.
    start = 7_000_000_000
    clock = SimpleNamespace(ns=start)
    monkeypatch.setattr(server, "RpcObservation", partial(server.RpcObservation, started_ns=start))
    monkeypatch.setattr(server, "time", SimpleNamespace(perf_counter_ns=lambda: clock.ns))
    fakes.review.hook = lambda: setattr(clock, "ns", start + age_ms * 1_000_000)
    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: 10.0))
    waits, calls = [], []

    class Loop:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        def timeout(self, seconds):
            waits.append(seconds)
            return asyncio.timeout(None)

    def replay(audio, *, stop):
        calls.append((audio.size, stop()))
        return Peaks(0.4, 0.9, 1, 1)

    monkeypatch.setattr(review, "asyncio", Loop())
    lane = review.ReviewWhisper(fakes.review, SimpleNamespace(evaluate=replay))
    runtime = SimpleNamespace(config=SimpleNamespace(max_audio_seconds=12), review=lane)
    context = SimpleNamespace(
        # Cancellation during a completed decode still suppresses replay.
        done=lambda: clock.ns > start and state == "done",
        cancelled=lambda: clock.ns > start and state == "cancelled",
        time_remaining=lambda: remaining,
    )
    request = ml_pb2.TranscribeRequest(pcm_f32le=pcm(0.1), sample_rate=16_000, mode=ml_pb2.STT_MODE_REVIEW)
    caplog.set_level("INFO", logger="nexa_ml.server")
    try:
        result = await server.MlServicer(runtime).Transcribe(request, context)
    finally:
        lane.close()
        await lane.wait_closed()

    assert result.text == "review hola mundo" and result.model_id == review.REVIEW_MODEL_ID
    assert result.avg_logprob == pytest.approx(-0.2)
    assert result.HasField("wake_replay") is (budget is not None)
    assert calls == ([] if budget is None else [(1600, False)])
    assert waits == pytest.approx([] if budget is None else [budget])
    assert not lane._permit.locked()
    assert "review hola" not in caplog.text
