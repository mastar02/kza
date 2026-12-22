"""Synthetic checks for WN10-J setup and the independent review deadline."""

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import test_literal_probe as fixture
import test_review_rates as replay
from conftest import GATE_TIMEOUT_S

from nexa_ml import literal_probe, review
from nexa_ml.review_literal import ReviewLiteralProbe
from nexa_ml.slot import ResourceExhaustedError, SlotUnavailableError

ort, clock = fixture.ort, replay.clock


def grant(left=18):
    return review.ReplayRequest(
        lambda: left, include_rates=True, include_literal=True, revoked=threading.Event()
    )


@asynccontextmanager
async def lane(fakes, ort, observe=lambda *_: None):
    def wake(x, rate=10, *, stop):
        observe(rate)
        return {10: replay.BASE, 11: (0.75, 1), 12: (0.25, 1)}[rate]

    probe = ReviewLiteralProbe(ort.directory)
    handle = review.ReviewWhisper(
        fakes.review, SimpleNamespace(evaluate=wake, evaluate_rate=wake), literal=probe
    )
    try:
        yield handle, probe
    finally:
        handle.close()
        await handle.wait_closed()


def _check_log(caplog, reason):
    expected = []
    if reason is not None:
        message = f"Private review auxiliary model preparation failed reason={reason} reader=literal"
        expected.append(("nexa_ml.review", logging.WARNING, message))
    assert caplog.record_tuples == expected
    assert not any(r.exc_info or r.stack_info for r in caplog.records)
    assert "synthetic-sensitive" not in caplog.text


async def test_corrupt_resource_has_bounded_retries_and_closed_diagnostic(
    ort, fakes, monkeypatch, clock, caplog
):
    caplog.set_level(logging.DEBUG, logger="nexa_ml")
    calls = []
    load = literal_probe._open

    def inspect(root, stop):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("synthetic-sensitive-bundle-path")
        return load(root, stop)

    monkeypatch.setattr(literal_probe, "_open", inspect)
    async with lane(fakes, ort) as (worker, probe):
        for gap in (0, 59, 1):
            clock.now += gap
            q = grant()
            v = await replay.transcribe(worker, fixture.signal(), q)
            assert q.rates == replay.RATES and v.text == "review hola mundo"
            assert (q.literal is not None) == (gap == 1) == probe.ready
            assert len(calls) == 1 + int(gap == 1)
        _check_log(caplog, "unavailable")


def test_only_explicit_preparation_can_create_an_engine(ort):
    probe = ReviewLiteralProbe(ort.directory)
    assert not probe.ready
    assert probe.evaluate(fixture.signal(), stop=fixture.live) is None
    for deny in (None, True, 0):
        assert not probe.prepare(stop=lambda v=deny: v)
    assert not ort.loads
    assert probe.prepare(stop=fixture.live)
    assert probe.ready and len(ort.loads) == 1 and not ort.calls
    assert not probe.prepare(stop=lambda: True)
    assert probe.prepare(stop=fixture.live) and len(ort.loads) == 1


@pytest.mark.parametrize(
    "bad", ["skip", "rates", "revocation", "trial", "short", "long", "deadline", "unknown", "nan"]
)
async def test_cold_requires_full_contract_and_decode_headroom(bad, ort, fakes):
    gate = grant({"deadline": 12.69, "unknown": None, "nan": float("nan")}.get(bad, 18))
    if bad == "skip":
        gate.include_literal = False
    if bad == "rates":
        gate.include_rates = False
    if bad == "revocation":
        gate.revoked = None
    if bad == "trial":
        gate.include_voice = True
    x = fixture.signal({"long": 112001, "short": 5119}.get(bad, 8123))
    async with lane(fakes, ort) as (worker, probe):
        assert (await replay.transcribe(worker, x, gate)).text == "review hola mundo"
        assert gate.literal is None and not probe.ready
        assert not ort.loads and not ort.calls


@pytest.mark.parametrize("n", [5120, 104960, 112000])
async def test_weights_then_review_then_verified_rates_single_worker(n, ort, fakes, monkeypatch, clock):
    seen = []

    def note(stage):
        seen.append((stage, threading.get_ident()))

    old = literal_probe._open

    def weights(root, stop):
        note("prepare")
        assert not stop()
        clock.now += 1.25
        return old(root, stop)

    fakes.review.hook = lambda: note("large")
    monkeypatch.setattr(literal_probe, "_open", weights)
    original = ort.run

    def spy(*a):
        note("ctc")
        return original(*a)

    monkeypatch.setattr(ort, "run", spy)
    x = fixture.signal(n)
    values = x.copy()
    async with lane(fakes, ort, note) as (worker, probe):
        q = grant(18)
        await replay.transcribe(worker, x, q)
        assert q.literal is not None and q.literal.samples == n
        assert q.rates == replay.RATES and q.elapsed_ms == 0 and probe.ready
        assert clock.waits[-1] == pytest.approx(0.9)
        assert [s[0] for s in seen] == ["prepare", "large", 10, 11, 12, "ctc"]
        assert len({t for _, t in seen}) == 1 and threading.get_ident() != seen[0][1]
        other = grant(3)
        await replay.transcribe(worker, x, other)
        assert other.literal == q.literal and len(ort.loads) == 1 and len(ort.calls) == 2
        other.include_literal = False
        await replay.transcribe(worker, x, other)
        assert other.literal is None and len(ort.calls) == 2
    assert (x == values).all()
    ort.assert_zero()


@pytest.mark.parametrize("phase", ["late", "corrupt", "exception", "rejected_rate"])
async def test_setup_or_rate_failure_preserves_required_reads(phase, ort, fakes, monkeypatch, clock, caplog):
    caplog.set_level(logging.DEBUG, logger="nexa_ml")
    original = literal_probe._open

    def load(root, stop):
        if phase == "exception":
            raise RuntimeError("synthetic-sensitive-exception")
        result = original(root, stop)
        if phase == "late":
            clock.now += 1.61
        return result

    monkeypatch.setattr(literal_probe, "_open", load)
    if phase == "corrupt":
        ort.model.write_bytes(b"bad")

    def note(rate):
        if phase == "rejected_rate" and rate == 12:
            raise RuntimeError("synthetic-sensitive-rate")

    async with lane(fakes, ort, note) as (worker, probe):
        q = grant()
        value = await replay.transcribe(worker, fixture.signal(), q)
        assert value.text == "review hola mundo"
        assert q.result == replay.BASE and q.status == "ok"
        assert q.rates == (None if phase == "rejected_rate" else replay.RATES)
        assert q.literal is None and not ort.calls
        if phase == "late":
            assert probe.ready
            await replay.transcribe(worker, fixture.signal(), q)
            assert q.literal and len(ort.loads) == 1 and len(ort.calls) == 1
        reason = "late" if phase == "late" else "unavailable"
        _check_log(caplog, None if phase == "rejected_rate" else reason)


@pytest.mark.parametrize("phase", ["cancel", "revoke", "close"])
async def test_cancelled_setup_only_holds_model_and_closed_lane(phase, ort, fakes, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    checks = []

    def blocked(root, stop):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)
        checks.append(stop())
        return ort

    monkeypatch.setattr(literal_probe, "_open", blocked)
    async with lane(fakes, ort) as (worker, probe):
        q = grant()
        task = asyncio.create_task(replay.transcribe(worker, fixture.signal(), q))
        try:
            await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
            if phase == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif phase == "revoke":
                q.revoked.set()
            else:
                worker.close()
            assert worker._permit.locked()
            if phase != "close":
                with pytest.raises(ResourceExhaustedError):
                    await replay.transcribe(worker, fixture.signal(), grant())
        finally:
            release.set()
        if phase != "cancel":
            with pytest.raises(SlotUnavailableError):
                await task
    assert checks == [True] and not fakes.review.models[0].calls and not ort.calls
    assert not worker._permit.locked()
    assert q.result is q.rates is q.literal is None
    assert not caplog.records
