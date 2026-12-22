"""RV385. Auxiliary outcomes on a synthetic, serial review lane without RPCs."""

import asyncio
import logging
import threading
from dataclasses import fields
from unittest.mock import Mock

import pytest
import test_review_spanish_lane as lab
from conftest import GATE_TIMEOUT_S

from nexa_ml import review
from nexa_ml.pb import ml_pb2
from nexa_ml.server import _write_replay

lane = lab.lane
clock = lab.clock
_WARNING = "Private review auxiliary model preparation failed reason=%s reader=%s"
_LOADS = {"load_literal": "literal", "prepare": "spanish"}
_STANDARD = vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys() | {"message", "asctime"}


@pytest.fixture
def probe_logs(caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="nexa_ml")
    return caplog


def check_warning(logs, phase, reason):
    assert "synthetic-private" not in logs.text
    # Other loggers can have their own fields, but not a hidden fixture diagnostic.
    assert not any("synthetic-private" in repr(vars(record)) for record in logs.records)
    records = [r for r in logs.records if r.name == "nexa_ml" or r.name.startswith("nexa_ml.")]
    if phase not in _LOADS:
        assert not records
        return
    assert len(records) == 1
    record = records[0]
    assert record.name == review.__name__ and record.levelno == logging.WARNING
    assert type(record.msg) is str and record.msg == _WARNING
    assert type(record.args) is tuple and record.args == (reason, _LOADS[phase])
    assert all(type(value) is str for value in record.args)
    assert vars(record).keys() <= _STANDARD
    assert record.exc_info is record.exc_text is record.stack_info is None


@pytest.mark.parametrize("logger", [None, "synthetic.backend"])
@pytest.mark.parametrize("phase", ["literal", "prepare"])
def test_warning_check_rejects_private_diagnostics_from_any_logger(probe_logs, logger, phase):
    if phase == "prepare":
        review.logger.warning(_WARNING, "late", "spanish")
    check_warning(probe_logs, phase, "late")
    logging.getLogger(logger).debug("diagnostic=%s", "synthetic-private-diagnostic")
    with pytest.raises(AssertionError):
        check_warning(probe_logs, phase, "late")


@pytest.mark.parametrize("logger", [None, "synthetic.backend"])
@pytest.mark.parametrize("hidden", ["args", "extra"])
def test_warning_check_rejects_unrendered_canary_from_any_logger(probe_logs, logger, hidden):
    backend = logging.getLogger(logger)
    for value in ("ordinary", "synthetic-private-diagnostic"):
        args = {"state": "fallback", "unused": value if hidden == "args" else "ok"}
        extra = {"context": {"detail": value if hidden == "extra" else "ok"}}
        backend.debug("diagnostic=%(state)s", args, extra=extra)
        assert probe_logs.records[-1].getMessage() == "diagnostic=fallback"
        if value == "ordinary":
            check_warning(probe_logs, None, "late")
    assert "synthetic-private" not in probe_logs.text
    with pytest.raises(AssertionError):
        check_warning(probe_logs, None, "late")


def test_warning_check_requires_emission_and_closed_arguments(probe_logs):
    with pytest.raises(AssertionError):
        check_warning(probe_logs, "prepare", "late")
    review.logger.warning(_WARNING, "late", "spanish")
    check_warning(probe_logs, "prepare", "late")
    (record,) = [r for r in probe_logs.records if r.name == review.__name__]
    record.hidden = "synthetic-private"
    with pytest.raises(AssertionError):
        check_warning(probe_logs, "prepare", "late")
    del record.hidden
    message = record.getMessage()
    record.msg = "%(public)s"
    record.args = {"public": message, "other": "synthetic-private"}
    assert record.getMessage() == message
    with pytest.raises(AssertionError):
        check_warning(probe_logs, "prepare", "late")


def stages(q):
    assert type(q.literal_stage) is type(q.spanish_stage) is review.ProbeStage
    return q.literal_stage.value, q.spanish_stage.value


def wire(q):
    response = ml_pb2.TranscribeResponse()
    _write_replay(response, q, lab.N, include_rates=True, include_literal=True, spanish_pair_recipe=1)
    return response.SerializeToString(deterministic=True)


async def test_identical_success_status_and_duration_hide_two_distinct_absences(lane, clock):
    worker, events = lane
    events.literal._session = object()
    replies = []
    for warm, literal, spanish, expected in (
        (False, 0.8125, 0, "skipped"),  # <1 s left for cold preparation
        (True, 0.5625, 0.250, "late"),  # >210 ms for comparison
        (True, 0.625, 0.1875, "finished"),
    ):
        queries = []
        start = clock.now
        q = lab.grant()
        q.remaining = lambda queries=queries, start=start: queries.append("rpc") or 18 - (clock.now - start)
        review.time.monotonic = lambda queries=queries: queries.append("clock") or clock.now
        events.order.clear()
        events.reader.ready = warm
        events.hooks[10] = lambda: setattr(clock, "now", clock.now + 0.25)
        events.hooks["literal"] = lambda cost=literal: setattr(clock, "now", clock.now + cost)
        events.hooks["compare"] = lambda cost=spanish: setattr(clock, "now", clock.now + cost)
        await lab.native.transcribe(worker, lab.signal(), q)
        # The original callbacks include one stop() per fake native call.
        assert (queries.count("clock"), queries.count("rpc")) == ((32, 8) if warm else (28, 10))
        assert events.order == ["decode", 10, 11, 12, "literal"] + (["compare"] if warm else [])
        assert (q.status, q.elapsed_ms, q.result, q.rates) == ("ok", 1062, lab.native.BASE, lab.native.RATES)
        assert q.literal == lab.LITERAL and q.spanish_pair == (lab.PAIR if expected == "finished" else None)
        replies.append(wire(q))
        assert stages(q) == ("finished", expected)
    assert replies[0] == replies[1] != replies[2]


@pytest.mark.parametrize(
    "phase,literal,spanish",
    [
        ("load_literal", "unavailable", "finished"),
        ("prepare", "finished", "unavailable"),
        ("literal", "unavailable", "finished"),
        ("compare", "finished", "unavailable"),
    ],
)
async def test_failure_is_local_and_never_retried_in_place(lane, clock, phase, literal, spanish, probe_logs):
    worker, events = lane
    events.hooks[phase] = lab.failure
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.status == "ok" and events.order.count(phase) == 1
    assert stages(q) == (literal, spanish)
    if phase in ("load_literal", "prepare"):
        await lab.native.transcribe(worker, lab.signal(), q)
        assert events.order.count(phase) == 1  # Same 60 s backoff.
        assert stages(q) == (literal, spanish)
    check_warning(probe_logs, phase, "unavailable")


@pytest.mark.parametrize("phase", ["load_literal", "prepare", "literal", "compare"])
async def test_late_setup_or_read_does_not_count_as_completion(lane, clock, phase, probe_logs):
    worker, events = lane
    events.hooks[phase] = lambda: setattr(clock, "now", clock.now + 1.75)
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.status == "ok" and events.order.count(phase) == 1
    check_warning(probe_logs, phase, "late")
    if phase in ("load_literal", "literal"):
        assert stages(q) == ("late", "finished" if phase == "load_literal" else "skipped")
        assert q.literal is None
    else:
        assert stages(q) == ("finished", "late")
        assert q.spanish_pair is None


@pytest.mark.parametrize("missing", [True, False])
async def test_absence_differs_from_returned_value_rejected_by_validation(lane, clock, missing):
    worker, events = lane
    events.reader.pair = lambda n: None if missing else lab.Pair(n + 1, lab.PLAIN, lab.LEAD)
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.spanish_pair is None and events.order.count("compare") == 1
    assert stages(q) == ("finished", "unavailable" if missing else "finished")


async def test_reset_legacy_and_eligibility_are_private_and_per_request(lane, clock):
    worker, events = lane
    q = lab.grant()
    assert stages(q) == ("none", "none")
    assert {f.name for f in fields(q) if not f.init and not f.repr} >= {"literal_stage", "spanish_stage"}
    await lab.native.transcribe(worker, lab.signal(), q)
    assert stages(q) == ("finished", "finished")
    assert "stage" not in repr(q)
    q.reset()
    assert stages(q) == ("none", "none")
    q.spanish_pair_recipe = 0
    await lab.native.transcribe(worker, lab.signal(), q)
    assert stages(q) == ("finished", "none")
    q.include_literal = False
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.rates == lab.native.RATES and stages(q) == ("none", "none")
    assert events.order.count("compare") == 1 and events.order.count("literal") == 2


async def test_cold_no_margin_is_distinct_from_missing_readers(lane, clock):
    worker, events = lane
    q = lab.grant(11)
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.rates == lab.native.RATES and stages(q) == ("skipped", "skipped")
    worker._literal = worker._spanish = None
    await lab.native.transcribe(worker, lab.signal(), q)
    assert q.rates == lab.native.RATES and stages(q) == ("unavailable", "unavailable")
    assert events.order == ["decode", 10, 11, 12] * 2


@pytest.mark.parametrize("action", ["cancel", "revoke", "replace", "close", "deadline"])
async def test_neither_pending_nor_revoked_stages_can_be_consumed(lane, clock, action):
    worker, events = lane
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()

    def block():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)

    events.hooks["compare"] = block
    q = lab.grant()
    task = asyncio.create_task(lab.native.transcribe(worker, lab.signal(), q))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        assert stages(q) == ("none", "none")
        if action == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif action == "revoke":
            q.revoked.set()
        elif action == "replace":
            q.revoked = threading.Event()
        elif action == "close":
            worker.close()
        else:
            q.remaining = lambda: 0
    finally:
        release.set()
    if action != "cancel":
        await task
    assert q.status == {"close": "closing", "deadline": "deadline"}.get(action, "cancelled")
    assert q.literal is q.spanish_pair is None and stages(q) == ("none", "none")
    assert events.order.count("compare") == 1


@pytest.mark.parametrize(
    "phase,warm", [("literal", False), ("literal", True), ("prepare", False), ("compare", True)]
)
async def test_async_timeout_is_late_and_busy_lane_never_queues_a_sibling(
    lane, clock, phase, warm, probe_logs
):
    worker, events = lane
    events.reader.ready = warm
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), threading.Event()

    def block():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)

    events.hooks[phase] = block
    q = lab.grant()
    task = asyncio.create_task(lab.native.transcribe(worker, lab.signal(), q))
    try:
        await asyncio.wait_for(entered.wait(), GATE_TIMEOUT_S)
        # Expire the real asyncio timeout independently of our fake monotonic clock.
        frozen = clock.now
        timer = clock.handles[-1]
        timer.reschedule(loop.time())
        await asyncio.wait_for(task, GATE_TIMEOUT_S / 2)
        assert q.status == "ok" and worker._permit.locked() and events.order[-1] == phase
        assert stages(q) == (("late", "unavailable") if phase == "literal" else ("finished", "late"))
        assert timer.expired() and clock.now == frozen
        check_warning(probe_logs, phase, "late")
        assert q.spanish_pair is None
    finally:
        release.set()
    worker.close()
    await worker.wait_closed()
    assert events.order[-1] == phase and events.order.count(phase) == 1


@pytest.mark.parametrize("phase", ["prepare", "compare"])
async def test_native_timeout_error_before_the_budget_is_unavailable(lane, clock, phase, probe_logs):
    worker, events = lane

    def fail():
        raise TimeoutError

    events.hooks[phase] = fail
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(), q)
    assert stages(q) == ("finished", "unavailable")
    assert events.order.count(phase) == 1
    check_warning(probe_logs, phase, "unavailable")


@pytest.mark.parametrize("phase", ["load_literal", "prepare"])
@pytest.mark.parametrize("reason", ["unavailable", "late"])
async def test_failed_auxiliary_warning_cannot_discard_ordinary_read(
    lane, clock, monkeypatch, phase, reason, probe_logs, capsys
):
    worker, events = lane
    if reason == "late":
        events.hooks[phase] = lambda: setattr(clock, "now", clock.now + 1.75)
    else:
        events.hooks[phase] = lab.failure
    # Model a sink that propagates an exception to the logging caller.
    sink = Mock(side_effect=OSError("synthetic-private"))
    monkeypatch.setattr(review.logger, "warning", sink)
    q = lab.grant()
    result = await lab.native.transcribe(worker, lab.signal(), q)
    sink.assert_called_once_with(_WARNING, reason, _LOADS[phase])
    # The failed sink must not re-log its exception or print a fallback.
    check_warning(probe_logs, None, reason)
    assert capsys.readouterr() == ("", "")
    assert events.order.count(phase) == 1 and result.text == "review hola mundo"
    assert q.status == "ok" and q.result == lab.native.BASE and q.rates == lab.native.RATES
    if phase == "prepare":
        assert stages(q) == ("finished", reason)
        assert q.literal == lab.LITERAL and q.spanish_pair is None
    else:
        assert stages(q) == (reason, "finished")
        assert q.literal is None and q.spanish_pair == lab.PAIR


@pytest.mark.parametrize("length", [5119, 5120, 64000, 64001, 112000, 112001])
async def test_legacy_literal_reader_and_length_boundaries(lane, clock, length):
    worker, events = lane

    class Legacy:
        evaluate = events.literal.evaluate

    worker._literal = Legacy()
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(length), q)
    assert "load_literal" not in events.order
    assert stages(q) == (
        "finished" if 5120 <= length <= 112000 else "none",
        "finished" if 5120 <= length <= 64000 else "none",
    )


@pytest.mark.parametrize("bad", ["base", "rates", "missing", "trial", "no_grant"])
async def test_no_preparation_status_without_private_replay_prerequisites(lane, clock, bad):
    worker, events = lane
    q = lab.grant(11)
    if bad == "base":
        worker._wake.evaluate = lambda *a, **k: review.Peaks(0.5, float("nan"), 1, 1)
    elif bad == "rates":
        worker._wake.evaluate_rate = lambda *a, **k: (0.75, 900)
    elif bad == "missing":
        events.hooks[12] = lab.failure
    elif bad == "no_grant":
        q.revoked = None
    if bad == "trial":
        await lab.native.transcribe(worker, lab.signal(), q)
        assert stages(q) == ("skipped", "skipped")
        await worker.trial_replay(lab.signal(), q)
    else:
        await lab.native.transcribe(worker, lab.signal(), q)
    assert stages(q) == ("none", "none")
    assert not {"literal", "compare", "load_literal", "prepare"}.intersection(events.order)


@pytest.mark.parametrize("phase", ["literal", "prepare", "compare"])
async def test_margin_expires_during_one_read_and_cannot_start_another(lane, clock, phase):
    worker, events = lane
    q = lab.grant()
    events.hooks[phase] = lambda: setattr(q, "remaining", lambda: review._REPLY_MARGIN_S)
    await lab.native.transcribe(worker, lab.signal(), q)
    assert events.order[-1] == phase and q.status == "ok"
    assert (
        stages(q)
        == {
            "literal": ("late", "skipped"),
            "prepare": ("finished", "skipped"),
            "compare": ("finished", "late"),
        }[phase]
    )
    assert q.literal == (None if phase == "literal" else lab.LITERAL)
    assert q.spanish_pair is None


async def test_reusing_a_revoked_grant_clears_completed_stages_before_admission(lane, clock):
    worker, events = lane
    q = lab.grant()
    await lab.native.transcribe(worker, lab.signal(), q)
    assert stages(q) == ("finished", "finished")
    q.revoked.set()
    with pytest.raises(review.SlotUnavailableError):
        await lab.native.transcribe(worker, lab.signal(), q)
    assert q.status == "cancelled" and stages(q) == ("none", "none")
    assert events.order.count("decode") == 1
