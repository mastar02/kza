"""RT55-Q. Synthetic private replay on the actual one-worker executor."""

import asyncio
import gc
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import test_review_rates as native
from conftest import GATE_TIMEOUT_S

from nexa_ml import review
from nexa_ml.literal_probe import LiteralReading
from nexa_ml.review_literal import ReviewLiteralProbe
from nexa_ml.review_spanish import Marks, Pair
from nexa_ml.slot import ResourceExhaustedError, SlotUnavailableError

clock = native.clock
N = 5120
PLAIN = Marks(0, 0, 0, 0)
LEAD = Marks(2, 1, 1, 0)
PAIR = Pair(N, PLAIN, LEAD)
LITERAL = LiteralReading(N, 3, 1)


def grant(left=18):
    return review.ReplayRequest(
        lambda: left,
        include_rates=True,
        include_literal=True,
        revoked=threading.Event(),
        spanish_pair_recipe=1,
    )


def signal(n=N):
    return (np.arange(n, dtype=np.float32) % 200 - 100) / np.float32(32768)


class Reader:
    def __init__(self, record):
        self.record = record
        self.ready = False
        self.pair = lambda n: Pair(n, PLAIN, LEAD)

    def prepare(self, *, stop):
        self.record("prepare", stop)
        self.ready = True
        return True

    def compare(self, pcm, *, stop):
        self.record("compare", stop, pcm)
        return self.pair(len(pcm))


class Literal(ReviewLiteralProbe):
    def __init__(self, record):
        super().__init__("")
        self.record = record

    def prepare(self, *, stop):
        self.record("load_literal", stop)
        self._session = object()
        return True

    def evaluate(self, pcm, *, stop):
        self.record("literal", stop, pcm)
        return LiteralReading(len(pcm), 3, 1)


@pytest.fixture
async def lane(fakes):
    events = SimpleNamespace(order=[], threads=[], audio=[], stops={}, hooks={}, initial=[])

    def record(stage, stop=None, x=None):
        events.order.append(stage)
        events.threads.append(threading.get_ident())
        if x is not None:
            events.audio.append(id(x))
        if stop is not None:
            events.stops[stage] = stop
            events.initial.append(stop())
        if stage in events.hooks:
            events.hooks[stage]()

    def wake(x, rate=10, *, stop):
        record(rate, stop, x)
        return {10: native.BASE, 11: (0.75, 1), 12: (0.25, 1)}[rate]

    events.reader = Reader(record)
    events.literal = Literal(record)
    fakes.review.hook = lambda: record("decode")
    worker = review.ReviewWhisper(
        fakes.review,
        SimpleNamespace(evaluate=wake, evaluate_rate=wake, warm=True),
        literal=events.literal,
        spanish=events.reader,
    )
    try:
        yield worker, events
    finally:
        worker.close()
        await worker.wait_closed()


def failure():
    raise RuntimeError("synthetic-private-diagnostic")


@pytest.mark.parametrize("size", [N, 64000])
async def test_typed_opt_in_first_load_to_last_comparison_preserves_wire_pcm(lane, size, clock):
    worker, events = lane
    caller = threading.get_ident()
    checks = []
    audio = signal(size)
    before = audio.tobytes()

    def remaining():
        checks.append(threading.get_ident())
        return 18

    q = grant()
    q.remaining = remaining
    result = await native.transcribe(worker, audio, q)
    assert q.result == native.BASE and q.rates == native.RATES and q.status == "ok"
    assert result.model_id == review.REVIEW_MODEL_ID and q.elapsed_ms == 0
    assert q.literal == LiteralReading(size, 3, 1) and q.spanish_pair == Pair(size, PLAIN, LEAD)
    assert events.order == ["load_literal", "decode", 10, 11, 12, "literal", "prepare", "compare"]
    assert set(checks) == {caller} and len(set(events.threads)) == 1 and caller not in events.threads
    assert not any(events.initial) and all(stop() for stop in events.stops.values())
    assert events.audio == [id(audio)] * 5 and audio.tobytes() == before
    assert clock.waits == pytest.approx([2, 2, 2, 0.9, 1, 0.21])
    events.order.clear()
    await native.transcribe(worker, audio, grant(2))
    assert events.order == ["decode", 10, 11, 12, "literal", "compare"]
    await worker.trial_replay(audio, q)
    assert q.result == native.BASE and q.spanish_pair is q.literal is q.rates is None
    assert events.order[-1] == 10 and events.order.count("compare") == 1
    await native.transcribe(worker, audio, None)
    assert events.order[-1] == "decode" and events.order.count("compare") == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [("spanish_pair_recipe", k) for k in (True, 0, 2, -1, 1.0, "1", np.int32(1))]
    + [
        ("include_rates", 1),
        ("include_literal", 1),
        ("include_voice", 0),
        ("include_rates", False),
        ("include_literal", False),
        ("include_voice", True),
        ("revoked", None),
        ("size", N - 1),
        ("size", 64001),
    ],
)
async def test_no_prepare_or_comparison_without_full_contract_even_warm(lane, field, value):
    worker, events = lane
    audio = signal(value if field == "size" else N)
    q = grant()
    if field != "size":
        setattr(q, field, value)
    for warm in (False, True):
        events.reader.ready = warm
        q.spanish_pair = PAIR
        await native.transcribe(worker, audio, q)
        assert q.spanish_pair is None
    assert not {"prepare", "compare"}.intersection(events.order)
    assert events.order.count("decode") == 2


@pytest.mark.parametrize("left", [None, 12.099, 18.1, float("nan"), float("inf")])
async def test_no_cold_load_without_verified_headroom(lane, left):
    worker, events = lane
    q = grant(left)
    await native.transcribe(worker, signal(), q)
    assert q.spanish_pair is None and "prepare" not in events.order


async def test_preparation_after_literal_spends_only_remaining_reserve(lane, clock):
    worker, events = lane
    start = clock.now
    events.hooks["load_literal"] = lambda: setattr(clock, "now", clock.now + 1.0)
    q = grant()
    q.remaining = lambda: 13 - (clock.now - start)
    await native.transcribe(worker, signal(), q)
    assert q.literal == LITERAL and q.spanish_pair is None and not events.reader.ready
    assert "prepare" not in events.order
    q = grant(12.1)
    await native.transcribe(worker, signal(), q)
    assert q.literal == LITERAL and q.spanish_pair == PAIR and events.reader.ready


@pytest.mark.parametrize("phase", ["load_literal", "prepare", "literal", "compare", "no_literal"])
async def test_failure_or_absence_never_invalidates_the_other_reader(lane, clock, phase, caplog):
    worker, events = lane
    if phase == "no_literal":
        worker._literal = None
    else:
        events.hooks[phase] = failure
    for delay in (0, 59, 1):
        clock.now += delay
        q = grant()
        result = await native.transcribe(worker, signal(), q)
        assert result.model_id == review.REVIEW_MODEL_ID
        assert q.result == native.BASE and q.rates == native.RATES and q.status == "ok"
        assert q.literal == (LITERAL if phase in ("compare", "prepare") else None)
        assert q.spanish_pair == (None if phase in ("compare", "prepare") else PAIR)
        if phase in ("prepare", "load_literal"):
            assert events.order.count(phase) == 1 + int(delay == 1)
    assert "synthetic-private" not in caplog.text


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "synthetic-private",
        Pair(N + 1, PLAIN, LEAD),
        Pair(N, Marks(1, 0, 1, 2), LEAD),
        Pair(N, PLAIN, (2, 0, 1, 1)),
    ],
)
async def test_no_partial_invalid_or_mismatched_pair(lane, bad, caplog):
    worker, events = lane
    events.reader.pair = lambda n: bad
    q = grant()
    await native.transcribe(worker, signal(), q)
    assert "compare" in events.order and q.spanish_pair is None
    assert q.literal == LITERAL and q.rates == native.RATES and q.result == native.BASE
    assert "synthetic-private" not in caplog.text


@pytest.mark.parametrize("stage", [10, 11, 12, "base", "rates"])
async def test_require_valid_base_and_both_rates_before_probes(lane, stage):
    worker, events = lane
    if stage == "base":
        worker._wake.evaluate = lambda *a, **k: review.Peaks(0.75, float("nan"), 1, 1)
    elif stage == "rates":
        worker._wake.evaluate_rate = lambda *a, **k: (0.75, 900)
    else:
        events.hooks[stage] = failure
    q = grant()
    result = await native.transcribe(worker, signal(), q)
    assert result.model_id == review.REVIEW_MODEL_ID and q.literal is q.spanish_pair is None
    assert not {"literal", "compare"}.intersection(events.order)


@pytest.mark.parametrize(
    ("base", "wn9", "before", "after", "budget"),
    [
        (0.0, 0.875, 9, 9, 0.210),
        (0.0, 0.910, 9, 9, 0.210),  # WN9 returned late, but no native call remains.
        (1.625, 0.250, 9, 9, 0.125),
        (0.0, 0.375, 0.6, 9, 0.125),  # A later RPC check cannot renew the old horizon.
        (0.0, 0, 9, 0.15, 0.05),
        (0.0, 0, 9, 0.1, None),
        (0.0, 0, 9, None, None),
        (1.5, 0.5, 9, 9, None),
    ],
)
async def test_only_remaining_window_no_renewal_of_any_stop(lane, clock, base, wn9, before, after, budget):
    worker, events = lane
    events.reader.ready = True
    events.literal._session = object()
    events.hooks[10] = lambda: setattr(clock, "now", clock.now + base)
    events.hooks["literal"] = lambda: setattr(clock, "now", clock.now + wn9)
    old_stops = []

    def compare():
        clock.now += 0.040
        old_stops.append(events.stops["literal"]())

    events.hooks["compare"] = compare
    times = iter([18, 18, 9, 9, 9, before, after, 9])
    q = grant()
    q.remaining = lambda: next(times)
    await native.transcribe(worker, signal(), q)
    assert q.result == native.BASE and q.rates == native.RATES
    assert ("compare" in events.order) == (budget is not None)
    assert q.spanish_pair == (PAIR if budget is not None else None)
    assert q.literal == (LITERAL if wn9 < min(0.9, 2 - base) and after != 0.1 else None)
    if budget is not None:
        assert clock.waits[-1] == pytest.approx(budget)
        assert old_stops == [wn9 + 0.040 >= 0.900]


@pytest.mark.parametrize("last", [18, 0.1, 0.0])
async def test_late_comparison_never_published_even_when_the_reader_returns(lane, clock, last):
    worker, events = lane
    q = grant()

    def late():
        clock.now += 0.211
        q.remaining = lambda: last

    events.hooks["compare"] = late
    await native.transcribe(worker, signal(), q)
    assert q.spanish_pair is None
    assert q.literal == (LITERAL if last else None)
    assert q.rates == (native.RATES if last else None)
    assert q.result == (native.BASE if last else None)
    assert q.status == ("ok" if last else "deadline")


async def test_complete_late_model_only_serves_future_requests(lane, clock):
    worker, events = lane
    old = []

    def late():
        clock.now += 1.001
        old.append(events.stops["prepare"]())

    events.hooks["prepare"] = late
    q = grant()
    await native.transcribe(worker, signal(), q)
    assert old == [True] and q.spanish_pair is None and q.literal == LITERAL
    assert q.elapsed_ms in (1000, 1001) and events.reader.ready
    next_grant = grant(3)
    await native.transcribe(worker, signal(), next_grant)
    assert next_grant.spanish_pair == PAIR and events.order.count("prepare") == 1


@pytest.mark.parametrize("stage", ["prepare", "compare"])
@pytest.mark.parametrize("action", ["cancel", "revoke", "close"])
async def test_cancellation_and_revocation_clear_all_pending_outputs_and_drain(lane, stage, action, caplog):
    caplog.set_level("DEBUG", logger="nexa_ml")
    worker, events = lane
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    stops = []

    def block():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)
        stops.append(events.stops[stage]())

    events.hooks[stage] = block
    q = grant()
    task = asyncio.create_task(native.transcribe(worker, signal(), q))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        assert q.result is q.rates is q.literal is q.spanish_pair is None
        if action == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif action == "revoke":
            q.revoked.set()
        else:
            worker.close()
        assert worker._permit.locked()
        busy = grant()
        await worker.trial_replay(signal(), busy)
        assert busy.status == ("closing" if action == "close" else "busy")
        with pytest.raises(SlotUnavailableError if action == "close" else ResourceExhaustedError):
            await native.transcribe(worker, signal(), grant())
    finally:
        release.set()
    if action != "cancel":
        await task
    worker.close()
    await worker.wait_closed()
    assert q.status == ("closing" if action == "close" else "cancelled")
    assert q.result is q.rates is q.literal is q.spanish_pair is None
    assert stops == [True] and not worker._permit.locked() and worker._spanish is None
    native.check_drain_log(caplog)
    assert events.order.count("decode") == 1


@pytest.mark.parametrize("stage", ["literal", "prepare", "compare"])
async def test_native_timeout_keeps_permit_and_does_not_queue_or_publish(lane, clock, stage):
    worker, events = lane
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()
    stops = []

    def block():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)
        stops.append(events.stops[stage]())

    events.hooks[stage] = block
    q = grant()
    task = asyncio.create_task(native.transcribe(worker, signal(), q))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        clock.handles[-1].reschedule(loop.time())
        await asyncio.wait_for(task, GATE_TIMEOUT_S / 2)
        assert q.result == native.BASE and q.rates == native.RATES and q.spanish_pair is None
        assert q.literal == (LITERAL if stage != "literal" else None)
        assert worker._permit.locked()
        with pytest.raises(ResourceExhaustedError):
            await native.transcribe(worker, signal(), grant())
        worker.close()
        assert not worker._drain.done()
    finally:
        release.set()
    await worker.wait_closed()
    assert stops == [True] and events.order[-1] == stage
    assert events.order.count("compare") == int(stage == "compare")
    assert q.spanish_pair is None and not worker._permit.locked()


async def test_cancelled_cold_load_has_no_pcm_or_request_reachable_by_worker(lane):
    worker, events = lane
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()

    def block():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)

    events.hooks["prepare"] = block

    async def cancel():
        x, q = signal(), grant()
        refs = weakref.ref(x), weakref.ref(q)
        task = asyncio.create_task(native.transcribe(worker, x, q))
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return refs

    try:
        refs = await cancel()
        await asyncio.sleep(0)
        gc.collect()
        assert worker._permit.locked() and all(ref() is None for ref in refs)
        assert events.order == ["load_literal", "decode", 10, 11, 12, "literal", "prepare"]
    finally:
        release.set()


@pytest.mark.parametrize("last", [None, 0.1, True, 18.1, float("inf")])
async def test_no_pair_publication_without_current_rpc_margin(lane, last):
    worker, events = lane
    q = grant()
    events.hooks["compare"] = lambda: setattr(q, "remaining", lambda: last)
    await native.transcribe(worker, signal(), q)
    assert "compare" in events.order and q.spanish_pair is None
    assert q.literal == LITERAL and q.rates == native.RATES and q.result == native.BASE


@pytest.mark.parametrize("withdraw", [False, True])
async def test_real_reader_wipes_private_copy_even_if_revoked_between_views(lane, monkeypatch, withdraw):
    from nexa_ml import review_spanish

    worker, events = lane
    worker._spanish = review_spanish.SpanishReader("/synthetic")
    q, audio = grant(), signal()
    before = audio.tobytes()
    calls = []

    def decode(x, lead, stop):
        calls.append((lead, x, stop(), threading.get_ident()))
        if withdraw:
            q.revoked.set()
        return ""

    monkeypatch.setattr(review_spanish, "_open", lambda *args: SimpleNamespace(decode=decode))
    await native.transcribe(worker, audio, q)
    assert [lead for lead, *_ in calls] == ([0] if withdraw else [0, 2560])
    assert all(not x.any() and not stop and thread == events.threads[0] for _, x, stop, thread in calls)
    assert audio.tobytes() == before
    if withdraw:
        assert q.status == "cancelled" and q.result is q.rates is q.literal is q.spanish_pair is None
    else:
        assert q.spanish_pair == Pair(N, PLAIN, PLAIN)


@pytest.mark.parametrize("stage", ["load_literal", "decode", 10, 11, 12, "literal", "prepare", "compare"])
async def test_replacing_the_grant_cannot_resume_or_publish_previous_generation(lane, stage):
    worker, events = lane
    q = grant()
    first = q.revoked
    events.hooks[stage] = lambda: setattr(q, "revoked", threading.Event())
    if stage == "load_literal":
        with pytest.raises(SlotUnavailableError):
            await native.transcribe(worker, signal(), q)
    else:
        await native.transcribe(worker, signal(), q)
    assert q.revoked is not first and events.order[-1] == stage
    assert q.status == "cancelled" and q.result is q.rates is q.literal is q.spanish_pair is None
    events.hooks.clear()
    fresh = grant()
    await native.transcribe(worker, signal(), fresh)
    assert fresh.spanish_pair == PAIR and fresh.literal == LITERAL


@pytest.mark.parametrize("cause", ["revoked", "expired", "replaced"])
async def test_no_setup_or_permit_leak_for_an_already_invalid_review(lane, cause):
    worker, events = lane
    request = grant()
    if cause == "revoked":
        request.revoked.set()
    elif cause == "expired":
        request.remaining = lambda: 0.0
    else:

        def replace():
            request.revoked = threading.Event()
            return 18.0

        request.remaining = replace
    with pytest.raises(review.SlotUnavailableError):
        await native.transcribe(worker, signal(), request)
    assert events.order == [] and worker._executor is None and not worker._permit.locked()
    assert request.status == ("deadline" if cause == "expired" else "cancelled")
    assert request.result is request.rates is request.literal is request.spanish_pair is None
    current = grant()
    await native.transcribe(worker, signal(), current)
    assert current.literal == LITERAL and current.spanish_pair == PAIR
