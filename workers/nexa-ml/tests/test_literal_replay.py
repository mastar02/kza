"""WN10. A closed diagnostic after the two optional REVIEW views. No real audio."""

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
import test_review_rates as native
import test_signal_trial as trial
import test_wake_rates_grpc as rates
from conftest import GATE_TIMEOUT_S

from nexa_ml import review, server
from nexa_ml.literal_probe import LiteralReading
from nexa_ml.pb import ml_pb2 as pb
from nexa_ml.slot import ResourceExhaustedError
from nexa_ml.wake_replay import Peaks

config, ort, clock = rates.config, rates.ort, native.clock
N = 5120


def request(n=N, **kw):
    return rates.request(n, **(dict(include_literal_probe=True) | kw))


@pytest.mark.parametrize("mode", [trial.COMMAND, trial.AMBIENT, trial.TRIAL, 0, 99, rates.REVIEW])
async def test_block_other_modes_before_decode_or_loading(harness, ort, monkeypatch, mode):
    def forbidden(*args, **kwargs):
        raise AssertionError("attempted decode")

    monkeypatch.setattr(server, "decode_pcm_f32le", forbidden)
    await trial.reject(harness, trial.tx(mode=mode, include_literal_probe=True))
    if mode != rates.REVIEW:
        await trial.reject(harness, trial.tx(mode=mode, include_wake_rates=True, include_literal_probe=True))
    await trial.reject(harness, request(include_trial_voice=True))
    assert not harness.fakes.review.loads and not ort.loaded


async def test_offline_is_required(harness, monkeypatch, ort):
    rt = harness.runtime
    monkeypatch.setattr(rt, "config", replace(rt.config, offline=False))
    await trial.reject(harness, request())
    assert not harness.fakes.review.loads and not ort.loaded


@pytest.mark.parametrize(("label", "band"), [(0, 0), (1, 1), (2, 2), (3, 3), (4, 1)])
async def test_optional_vote_including_explicit_zero_only_on_its_request(
    harness, monkeypatch, ort, caplog, label, band
):
    calls = []

    def vote(x, *, stop):
        assert not stop()
        assert len(x) == N and x.dtype == np.float32
        calls.append(threading.get_ident())
        return LiteralReading(len(x), label, band)

    caplog.set_level("INFO", logger="nexa_ml.server")
    rt = harness.runtime
    assert str(rt.review._literal._root) == "/var/lib/nexa/.cache/nexa/private-literal-v1"
    monkeypatch.setattr(rt.review, "_literal", SimpleNamespace(evaluate=vote))
    tx = harness.stub.Transcribe
    before = await tx(rates.request(N), timeout=3)
    for message in (
        rates.request(N, include_wake_rates=False),
        trial.tx(N),
        trial.tx(N, include_trial_voice=True),
    ):
        out = await tx(message, timeout=3)
        assert not out.wake_replay.HasField("literal_probe")
    assert not calls
    out = await tx(request(), timeout=3)
    assert out.wake_replay.literal_probe == pb.LiteralProbe(
        recipe="char-es-wn9-v1", samples=N, label=label, band=band
    )
    assert all(out.wake_replay.literal_probe.HasField(f) for f in ("samples", "label", "band"))
    out.wake_replay.ClearField("literal_probe")
    after = await tx(rates.request(N), timeout=3)
    assert out.text == before.text == after.text == "review hola mundo"
    assert out.wake_replay == before.wake_replay == after.wake_replay
    assert len(calls) == 1 and calls[0] != threading.get_ident()
    assert "char-es-wn9" not in caplog.text and out.text not in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        None,
        LiteralReading(N + 1, 2, 3),
        LiteralReading(float(N), 2, 3),
        LiteralReading(N, True, 1),
        LiteralReading(N, 2, 1.0),
        LiteralReading(N, 0, 3),
        LiteralReading(N, 1, 0),
        LiteralReading(N, 5, 2),
        LiteralReading(N, 2, 4),
        LiteralReading(N, -1, 1),
        SimpleNamespace(samples=N, label=3, band=2),
        "throw",
    ],
)
async def test_failed_optional_branch_keeps_base_rates_and_text(harness, monkeypatch, bad, caplog, ort):
    def read(pcm, *, stop):
        if bad == "throw":
            raise RuntimeError("private-marker")
        return bad

    monkeypatch.setattr(harness.runtime.review, "_literal", SimpleNamespace(evaluate=read))
    output = await harness.stub.Transcribe(request(), timeout=3)
    assert output.text == "review hola mundo"
    assert output.wake_replay.HasField("rates") and not output.wake_replay.HasField("literal_probe")
    assert "private-marker" not in caplog.text and output.text not in caplog.text


@pytest.mark.parametrize(
    "bad", ["no_rates", "no_opt", "revoked", "no_permit", "no_base", "too_short", "too_long"]
)
async def test_stale_or_malformed_output_cannot_appear_on_wire(harness, monkeypatch, ort, bad):
    async def corrupt(work, audio, req, *args, **kwargs):
        req.result = None if bad == "no_base" else native.BASE
        req.rates = None if bad == "no_rates" else native.RATES
        req.literal = LiteralReading(len(audio), 1, 3)
        req.include_literal = True
        if bad == "revoked":
            req.revoked.set()
        if bad == "no_permit":
            req.revoked = None

    n = {"too_short": N - 1, "too_long": 112001}.get(bad, N)
    monkeypatch.setattr(harness.runtime.review, "_replay", corrupt)
    output = await harness.stub.Transcribe(request(n, include_literal_probe=bad != "no_opt"), timeout=3)
    assert output.text == "review hola mundo"
    assert not output.wake_replay.HasField("literal_probe")
    if bad == "revoked":
        assert not output.HasField("wake_replay")


def lane_with(fakes, read, hook=None):
    def wake(x, rate=10, *, stop):
        if hook:
            hook(rate, x)
        return {10: native.BASE, 11: (0.75, 1), 12: (0.25, 1)}[rate]

    return review.ReviewWhisper(
        fakes.review,
        SimpleNamespace(evaluate=wake, evaluate_rate=wake),
        literal=SimpleNamespace(evaluate=read),
    )


def grant(remaining=lambda: 9):
    return review.ReplayRequest(
        remaining, include_rates=True, include_literal=True, revoked=threading.Event()
    )


@pytest.mark.parametrize(
    ("cost", "left", "wait", "late"),
    [
        (0.125, 9, 0.900, False),
        (0.125, 9, 0.900, True),
        (0.125, 1.225, 0.900, False),
        (0.125, 1.225, 0.900, True),
        (0.5, 9, 0.5, False),
        (0.25, 0.225, 0.125, False),
        (0.25, 0.1, None, False),
        (0.25, 9, 0.900, True),
        (0.5, 9, 0.5, True),
    ],
)
async def test_only_remaining_margin_after_both_rates(fakes, clock, cost, left, wait, late):
    events = []

    def after(rate, x):
        events.append((rate, id(x), threading.get_ident()))
        clock.now += cost

    def read(x, *, stop):
        events.append((0, id(x), threading.get_ident()))
        assert not stop()
        if late:
            clock.now += wait + 0.01
        return LiteralReading(N, 3, 1)

    lane = lane_with(fakes, read, after)
    pcm = np.zeros(N, np.float32)
    loop = threading.get_ident()
    ticks = iter([18, 18, 9, 9, 9, left, left])

    def remaining():
        assert threading.get_ident() == loop
        return next(ticks)

    req = grant(remaining)
    try:
        out = await native.transcribe(lane, pcm, req)
        assert out.text == "review hola mundo" and req.status == "ok"
        # At the exact 100 ms margin the pre-existing rate path already
        # omits the pair. Preserve it whenever it was on time.
        assert req.result == native.BASE
        assert req.rates == (native.RATES if left > 0.1 else None)
        assert [e[0] for e in events] == [10, 11, 12] + ([0] if wait else [])
        assert len({e[2] for e in events}) == 1
        assert all(e[1] == id(pcm) and e[2] != loop for e in events)
        assert req.literal == (None if late or not wait else LiteralReading(N, 3, 1))
        assert len(clock.waits) == 3 + int(bool(wait))
        if wait:
            assert clock.waits[-1] == pytest.approx(wait)
    finally:
        lane.close()
        await lane.wait_closed()


@pytest.mark.parametrize(
    "what", ["size", "rate", "missing", "base", "recipe", "old", "trial", "no_generation", "no_rates"]
)
async def test_no_optional_call_without_valid_predecessors(fakes, clock, what):
    calls = []

    def read(x, *, stop):
        calls.append(len(x))
        return LiteralReading(len(x), 1, 1)

    req = grant()
    lane = lane_with(fakes, read)
    if what == "rate":
        lane._wake.evaluate_rate = lambda *a, **kw: (0.0, 999)
    if what == "missing":
        lane._wake.evaluate_rate = lambda *a, **kw: None
    if what == "base":
        lane._wake.evaluate = lambda *a, **kw: Peaks(float("nan"), 0.5, 1, 1)
    if what == "recipe":
        lane._wake.evaluate = lambda *a, **kw: replace(native.BASE, recipe="old")
    if what == "old":
        req.include_literal = False
    if what == "no_rates":
        req.include_rates = False
    if what == "no_generation":
        req.revoked = None
    if what == "trial":
        req.include_voice = True
    pcm = np.zeros(N - 1 if what == "size" else N, np.float32)
    try:
        req.literal = LiteralReading(N, 3, 1)
        assert (await native.transcribe(lane, pcm, req)).text == "review hola mundo"
        assert req.literal is None and not calls
    finally:
        lane.close()
        await lane.wait_closed()


@pytest.mark.parametrize("phase", ["timeout", "cancel", "close", "revoke"])
async def test_outstanding_native_probe_owns_lane_and_cannot_publish_late(fakes, clock, phase):
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    stopped = []

    def read(x, *, stop):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)
        stopped.append(stop())
        return LiteralReading(N, 2, 2)

    lane = lane_with(fakes, read)
    req = grant()
    pcm = np.zeros(N, np.float32)
    t = asyncio.create_task(native.transcribe(lane, pcm, req))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        assert lane._permit.locked() and req.result is req.rates is req.literal is None
        if phase == "timeout":
            clock.handles[-1].reschedule(loop.time())
        if phase == "cancel":
            t.cancel()
        if phase == "close":
            lane.close()
            release.set()
        if phase == "revoke":
            req.revoked.set()
            release.set()
        if phase == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await t
            assert req.status == "cancelled"
        else:
            assert (await t).text == "review hola mundo"
            assert req.status == {"close": "closing", "revoke": "cancelled", "timeout": "ok"}[phase]
        assert req.result == (native.BASE if phase == "timeout" else None)
        assert req.rates == (native.RATES if phase == "timeout" else None)
        assert req.literal is None
        if not release.is_set():
            assert lane._permit.locked()
            with pytest.raises(ResourceExhaustedError):
                await native.transcribe(lane, pcm, grant())
            trial_req = grant()
            await lane.trial_replay(pcm, trial_req)
            assert trial_req.status == "busy" and trial_req.literal is None
    finally:
        release.set()
        lane.close()
        await lane.wait_closed()
    assert stopped == [True] and req.literal is None and not lane._permit.locked()
    assert lane._literal is None


@pytest.mark.parametrize("finish", ["socket", "callback"])
async def test_revoke_literal_during_native_call_and_isolate_next_grant(harness, ort, monkeypatch, finish):
    calls, events, callbacks = [], [], []
    entered, release = threading.Event(), threading.Event()
    lane = harness.runtime.review

    def observe(*args, **kwargs):
        req = review.ReplayRequest(*args, **kwargs)
        if req.include_literal:
            events.append(req.revoked)
        return req

    def block(x, *, stop):
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)
        calls.append(stop())
        return LiteralReading(N, 4, 1)

    class Context:
        add_done_callback = staticmethod(callbacks.append)
        done = cancelled = staticmethod(lambda: False)
        time_remaining = staticmethod(lambda: None)

    monkeypatch.setattr(server, "ReplayRequest", observe)
    monkeypatch.setattr(lane, "_literal", SimpleNamespace(evaluate=block))
    if finish == "callback":
        call = asyncio.create_task(server.MlServicer(harness.runtime).Transcribe(request(), Context()))
    else:
        call = harness.stub.Transcribe(request(), timeout=GATE_TIMEOUT_S)
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert not events[0].is_set()
        if finish == "socket":
            assert call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        else:
            callbacks[0](None)
        assert await asyncio.to_thread(events[0].wait, 1)
        assert lane._permit.locked()
        await trial.reject(harness, rates.request(), grpc.StatusCode.RESOURCE_EXHAUSTED)
    finally:
        release.set()
    if finish == "callback":
        result = await call
        assert result.text and not result.HasField("wake_replay")
    await trial.wait_for(lambda: not lane._permit.locked())
    assert calls == [True]
    next_call = await harness.stub.Transcribe(request(), timeout=3)
    assert next_call.wake_replay.literal_probe.label == 4
    assert events[0] is not events[1] and calls == [True, False]


@pytest.mark.parametrize("left", [0.0, 0.05, 0.1, 0.2])
async def test_rpc_expiry_after_optional_measurement(fakes, clock, left):
    lane = lane_with(fakes, lambda x, **kw: LiteralReading(N, 2, 3))
    remaining = iter([18, 18, 9, 9, 9, 9, left])
    req = grant(lambda: next(remaining))
    try:
        result = await native.transcribe(lane, np.zeros(N, np.float32), req)
        assert result.text == "review hola mundo" and len(clock.handles) == 4
        assert req.literal == (LiteralReading(N, 2, 3) if left > 0.1 else None)
        assert req.result == (native.BASE if left > 0 else None)
        assert req.rates == (native.RATES if left > 0 else None)
        assert req.status == ("ok" if left > 0 else "deadline")
    finally:
        lane.close()
        await lane.wait_closed()
