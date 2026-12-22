"""Optional REVIEW rates share one deadline and one model thread. Synthetic doubles only."""

import asyncio
import gc
import logging
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import test_wake_replay as wake
from conftest import GATE_TIMEOUT_S

from nexa_ml import review
from nexa_ml.observability import InferenceTiming
from nexa_ml.slot import ResourceExhaustedError, SlotUnavailableError
from nexa_ml.wake_replay import Peaks, RatePeaks, WakeReplay

ort = wake.ort
BASE = Peaks(0.75, 0.75, 2, 11)
RATES = RatePeaks(0.75, 1, 0.25, 1)


def check_drain_log(caplog, *expected):
    """The only additional message after closing a healthy worker is its drain timing."""
    assert len(caplog.records) == len(expected) + 1
    assert caplog.record_tuples[:-1] == list(expected)
    assert not any(r.exc_info or r.stack_info for r in caplog.records)
    last = caplog.records[-1]
    assert last.name == "nexa_ml.review" and last.levelno == logging.INFO
    assert last.msg == "Private review drain finished elapsed_ms=%d"
    (ms,) = last.args
    assert type(ms) in (int, float) and 0 <= ms < review._DRAIN_WARN_S * 1000
    assert last.getMessage() == f"Private review drain finished elapsed_ms={int(ms)}"


def transcribe(lane, pcm, request):
    opts = lane.options(language="es", beam_size=1, initial_prompt="", hotwords="")
    return lane.transcribe(pcm, opts, timing=InferenceTiming(), replay=request)


@pytest.fixture
def clock(monkeypatch):
    # Replace only the review module's clock. A test can expire the actual
    # asyncio timeout on demand without relying on thread scheduling latency.
    class Loop:
        now = 86400 * 100.0

        def __init__(self):
            self.waits, self.handles = [], []

        def __getattr__(self, name):
            return getattr(asyncio, name)

        def timeout(self, seconds):
            self.waits.append(seconds)
            timer = asyncio.timeout(None)
            self.handles.append(timer)
            return timer

    loop = Loop()
    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: loop.now))
    monkeypatch.setattr(review, "asyncio", loop)
    return loop


async def test_only_explicit_complete_review_can_add_views_even_after_warmup(fakes, ort, clock):
    engine = WakeReplay(ort.root)
    lane = review.ReviewWhisper(fakes.review, engine)
    pcm = np.ones(1280, np.float32)
    request = review.ReplayRequest(lambda: None, include_rates=True)
    try:
        assert engine.evaluate_rate(pcm, 11, stop=lambda: False) is None
        await lane.trial_replay(pcm, request)
        assert request.status == "not_ready" and not ort.loaded
        for req, rates in (
            (review.ReplayRequest(lambda: None), None),
            (review.ReplayRequest(lambda: None, include_rates=1), None),
            (request, RATES),
            (request, RATES),
        ):
            ort.names.clear()
            text = await transcribe(lane, pcm, req)
            assert text.text == "review hola mundo" and req.status == "ok"
            assert (req.result, req.rates) == (BASE, rates)
            assert ort.names.count("melspectrogram.onnx") == (41 if rates is None else 41 + 45 + 49)
            assert ort.names.count("probe-12.onnx") == 11

        ort.names.clear()
        await lane.trial_replay(pcm, request)
        assert request.status == "ok" and request.result == BASE and request.rates is None
        assert ort.names.count("melspectrogram.onnx") == 41
        assert len(ort.loaded) == 4 and len(fakes.review.models[0].calls) == 4
        assert set(ort.threads) == set(fakes.review.models[0].thread_names)
        assert clock.waits == pytest.approx([2.0] * 8 + [0.35])
        assert all(not b.any() for b in ort.buffers)
    finally:
        lane.close()
        await lane.wait_closed()


@pytest.mark.parametrize(
    ("budgets", "duration", "waits", "base", "rates"),
    [
        ([None] * 4, (0.25, 0.5, 0.25), [2, 1.75, 1.25], BASE, RATES),
        ([9] * 4, (1, 0.5, 0.5), [2, 1, 0.5], BASE, None),
        ([9] * 3, (1.5, 0.5), [2, 0.5], BASE, None),
        ([9] * 2, (2,), [2], None, None),
        ([0.6, 0.35, 9, 9], (0.125, 0.125, 0.125), [0.5, 0.25, 0.125], BASE, None),
        ([0.1], (), [], None, None),
        ([9, 0.1], (0.125,), [2], BASE, None),
        ([9, 9, 0.05], (0.125, 0.25), [2, 1.875], BASE, None),
        ([9, 9, 9, 0.05], (0.25, 0.5, 0.25), [2, 1.75, 1.25], BASE, None),
        ([9, 0], (0.25,), [2], None, None),
        ([9, 9, 0], (0.25, 0.5), [2, 1.75], None, None),
        ([9, 9, 9, 0], (0.25, 0.5, 0.25), [2, 1.75, 1.25], None, None),
    ],
)
async def test_shrinking_rpc_margin_revocation_and_absolute_budget(
    fakes, clock, budgets, duration, waits, base, rates
):
    event_thread = threading.get_ident()
    # Start and admission to the native decoder precede the replay clock.
    budgets = [18, 18, *budgets]
    checks, calls = [], []

    def remaining():
        checks.append(threading.get_ident())
        return budgets[len(checks) - 1]

    def native(pcm, rate=10, *, stop):
        calls.append((rate, stop(), threading.get_ident()))
        clock.now += duration[len(calls) - 1]
        return {10: BASE, 11: (0.75, 1), 12: (0.25, 1)}[rate]

    lane = review.ReviewWhisper(fakes.review, SimpleNamespace(evaluate=native, evaluate_rate=native))
    req = review.ReplayRequest(remaining, include_rates=True)
    try:
        text = await transcribe(lane, np.ones(1280, np.float32), req)
        assert text.text == "review hola mundo"
        assert (req.result, req.rates) == (base, rates)
        assert req.status == ("ok" if base else "deadline")
        assert req.elapsed_ms == int(sum(duration) * 1000)
        assert checks == [event_thread] * len(budgets)
        assert clock.waits == pytest.approx(waits)
        assert [rate for rate, _, _ in calls] == [10, 11, 12][: len(duration)]
        assert all(not cancelled and thread != event_thread for _, cancelled, thread in calls)
    finally:
        lane.close()
        await lane.wait_closed()


@pytest.mark.parametrize("phase", ["timeout", "cancel", "close", "revoked"])
@pytest.mark.parametrize("start", [42, 87])
async def test_native_permit_and_scratch_survive_only_until_blocked_view_finishes(
    fakes, clock, ort, phase, start
):
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    revoked = threading.Event()

    def block(name):
        if name == "melspectrogram.onnx" and ort.names.count(name) == start:
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(GATE_TIMEOUT_S)

    ort.before_run = block
    lane = review.ReviewWhisper(fakes.review, WakeReplay(ort.root))
    req = review.ReplayRequest(lambda: 9, include_rates=True, revoked=revoked)
    pcm = np.ones(1280, np.float32)
    source = weakref.ref(pcm)
    task = asyncio.create_task(transcribe(lane, pcm, req))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        assert lane._permit.locked() and req.result is None and req.rates is None
        if phase == "timeout":
            clock.handles[-1].reschedule(loop.time())
        elif phase == "cancel":
            task.cancel()
        elif phase == "close":
            lane.close()
            release.set()
        else:
            revoked.set()
            release.set()

        if phase == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
            assert req.status == "cancelled"
        else:
            assert (await task).text == "review hola mundo"
            assert req.status == {"timeout": "ok", "close": "closing", "revoked": "cancelled"}[phase]
        assert req.result == (BASE if phase == "timeout" else None)
        assert req.rates is None
        if not release.is_set():
            assert lane._permit.locked()
            with pytest.raises(ResourceExhaustedError):
                await transcribe(lane, pcm, None)
            trial = review.ReplayRequest(lambda: None, include_rates=True)
            await lane.trial_replay(pcm, trial)
            assert trial.status == "busy" and trial.result is trial.rates is None
    finally:
        release.set()
        lane.close()
        await lane.wait_closed()
    del task, pcm
    await asyncio.sleep(0)
    gc.collect()
    assert source() is None
    assert not lane._permit.locked() and all(not b.any() for b in ort.buffers)
    assert ort.names.count("melspectrogram.onnx") == start
    assert ort.names.count("probe-12.onnx") == 11


@pytest.mark.parametrize("failure", ["base", "rate11", "rate12", "wrapper"])
async def test_native_failure_omits_optional_results_and_releases_without_leaks(
    fakes, clock, ort, failure, monkeypatch, caplog
):
    engine = WakeReplay(ort.root)
    lane = review.ReviewWhisper(fakes.review, engine)
    req = review.ReplayRequest(lambda: None, include_rates=True)
    target = {"base": 1, "rate11": 42, "rate12": 87, "wrapper": 41}[failure]

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic-error-marker")

    def hook(name):
        if name == "melspectrogram.onnx" and ort.names.count(name) == target:
            fail()

    if failure == "wrapper":
        monkeypatch.setattr(engine, "evaluate_rate", fail)
    else:
        ort.before_run = hook
    try:
        assert (await transcribe(lane, np.ones(1280, np.float32), req)).text == "review hola mundo"
        assert req.rates is None and req.result == (None if failure == "base" else BASE)
        assert req.status == ("unavailable" if failure == "base" else "ok")
        assert not lane._permit.locked() and all(not b.any() for b in ort.buffers)
        assert ort.names.count("melspectrogram.onnx") == target
        assert "synthetic-error-marker" not in caplog.text
    finally:
        lane.close()
        await lane.wait_closed()


@pytest.mark.parametrize("phase", ["before", "during"])
async def test_revoked_generation_cannot_resume_or_reuse_the_last_result(fakes, clock, ort, phase):
    lane = review.ReviewWhisper(fakes.review, WakeReplay(ort.root))
    revoked = threading.Event()
    req = review.ReplayRequest(lambda: None, include_rates=True, revoked=revoked)
    pcm = np.ones(1280, np.float32)
    try:
        await transcribe(lane, pcm, req)
        assert (req.result, req.rates) == (BASE, RATES)
        ort.names.clear()
        if phase == "before":
            revoked.set()
        else:
            ort.before_run = lambda _: revoked.set()
        if phase == "before":
            with pytest.raises(SlotUnavailableError, match="revoked"):
                await transcribe(lane, pcm, req)
        else:
            assert (await transcribe(lane, pcm, req)).text == "review hola mundo"
        assert req.result is req.rates is None and req.status == "cancelled"
        await lane.trial_replay(pcm, req)
        assert req.result is req.rates is None and req.status == "cancelled"
        assert ort.names == ([] if phase == "before" else ["melspectrogram.onnx"])
        assert all(not b.any() for b in ort.buffers)
    finally:
        lane.close()
        await lane.wait_closed()
