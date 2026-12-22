"""RV385-T. Final REVIEW projections and independent batches over a synthetic UDS."""

import logging
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_review_rates as native
import test_spanish_service as lab

from nexa_ml import literal_probe, review, review_spanish, server

config, ort, clock = lab.config, lab.ort, native.clock
_SERVER = "nexa_ml.server"
_STANDARD = vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys() | {"message", "asctime"}
_CANARY = "private-synthetic-canary"
_LITERAL = "ml_review_probes reader=literal n=32 skipped=0 late=0 unavailable=0 rejected=0 measured=32"
_SPANISH = "ml_review_probes reader=spanish n=32 skipped=0 late=0 unavailable=0 rejected=0 measured=32"


def reports(caplog):
    messages = []
    for record in caplog.records:
        if record.name != _SERVER:
            continue
        message = record.getMessage()
        if message.startswith("ml_rpc "):
            assert "reader=" not in message and "stage=" not in message
            continue
        assert record.levelno == logging.INFO and message.startswith("ml_review_probes ")
        assert record.exc_info is record.exc_text is record.stack_info is None
        # Check retained LogRecord arguments too, not just their rendering.
        assert type(record.msg) is str and type(record.args) in (dict, tuple)
        allowed = dict(item.split("=") for item in message.split()[1:])
        if type(record.args) is dict:
            assert record.args.keys() <= allowed.keys()
            args = record.args.values()
        else:
            args = record.args
        for arg in args:
            assert type(arg) in (int, str) and str(arg) in allowed.values()
        for key in vars(record).keys() - _STANDARD:
            value = vars(record)[key]
            assert type(value) in (int, str) and allowed[key] == str(value)
        messages.append(message)
    assert not any(value in caplog.text for value in (_CANARY, "review hola", lab.ROOT, "Nexa,"))
    return messages


@pytest.fixture
def send(harness, ort, clock, monkeypatch, caplog):
    """Use the real preparation, lane, cancellation, pair checks and RPC writer."""
    caplog.set_level(logging.DEBUG, logger=_SERVER)
    fault = None

    def measure(session, samples, stop):
        if fault == "literal_error":
            raise RuntimeError(_CANARY)
        if fault == "literal_late":
            clock.now += 1
        return literal_probe.LiteralReading(len(samples), 1, 0 if fault == "invalid" else 3)

    def decode(samples, lead, stop):
        if lead and fault == "spanish_error":
            raise RuntimeError(_CANARY)
        if lead and fault == "spanish_late":
            clock.now += 0.25
        return "Nexa, apagá la luz"

    monkeypatch.setattr(literal_probe, "_open", lambda root, stop: object())
    monkeypatch.setattr(literal_probe, "_measure", measure)
    monkeypatch.setattr(review_spanish, "_open", lambda root, stop: SimpleNamespace(decode=decode))

    async def call(*, issue=None, enabled=True, literal=True, spanish=True, timeout=18):
        nonlocal fault
        fault = issue
        try:
            response = await harness.stub.Transcribe(lab.request(enabled=enabled), timeout=timeout)
        finally:
            fault = None
            ort.buffers.clear()
        wake = response.wake_replay
        assert wake.HasField("rates")
        assert wake.HasField("literal_probe") is literal
        assert wake.HasField("spanish_pair") is spanish

    return call


async def test_reader_batches_advance_independently_and_restart_at_zero(send, harness, monkeypatch, caplog):
    for _ in range(30):
        await send()
    lane = harness.runtime.review
    transcribe = lane.transcribe

    async def unsolicited(*args, replay, **kwargs):
        result = await transcribe(*args, replay=replay, **kwargs)
        # A worker stage cannot opt a client into either reader.
        replay.literal_stage = replay.spanish_stage = review.ProbeStage.FINISHED
        return result

    with monkeypatch.context() as patch:
        patch.setattr(lane, "transcribe", unsolicited)
        await send(enabled=False, spanish=False)
        out = await harness.stub.Transcribe(lab.rates.request(5120), timeout=3)
        assert out.wake_replay.HasField("rates") and not out.wake_replay.HasField("literal_probe")
    trial = await harness.stub.Transcribe(lab.trial.tx(5120), timeout=3)
    assert trial.HasField("wake_replay") and not trial.wake_replay.HasField("literal_probe")
    assert reports(caplog) == []
    await send(issue="spanish_error", spanish=False)
    assert reports(caplog) == [_LITERAL]
    await send(issue="literal_error", literal=False)
    first = [
        _LITERAL,
        "ml_review_probes reader=spanish n=32 skipped=0 late=0 unavailable=1 rejected=0 measured=31",
    ]
    assert reports(caplog) == first
    for _ in range(30):
        await send(enabled=False, spanish=False)
    assert reports(caplog) == first
    await send(enabled=False, spanish=False)
    assert reports(caplog) == [
        *first,
        "ml_review_probes reader=literal n=32 skipped=0 late=0 unavailable=1 rejected=0 measured=31",
    ]


async def test_lane_causes_and_returned_but_rejected_pair_cross_the_service_boundary(
    send, monkeypatch, caplog
):
    # The first cold review cannot fund either preparation. No real sleeps.
    await send(timeout=3, literal=False, spanish=False)
    await send(issue="literal_late", literal=False)
    await send(issue="spanish_late", spanish=False)
    for _ in range(28):
        await send()
    assert reports(caplog) == []
    compare = review_spanish.SpanishReader.compare

    def wrong_length(reader, pcm, *, stop):
        return replace(compare(reader, pcm, stop=stop), samples=len(pcm) + 1)

    monkeypatch.setattr(review_spanish.SpanishReader, "compare", wrong_length)
    await send(spanish=False)
    assert sorted(reports(caplog)) == [
        "ml_review_probes reader=literal n=32 skipped=1 late=1 unavailable=0 rejected=0 measured=30",
        "ml_review_probes reader=spanish n=32 skipped=1 late=1 unavailable=0 rejected=1 measured=29",
    ]


async def test_no_credit_to_either_sibling_before_final_wire_and_grant_checks(
    harness, send, caplog, monkeypatch
):
    for _ in range(31):
        await send()
    assert reports(caplog) == []
    # Invalid literal output preserves the valid Spanish field but invalidates the RPC observation.
    await send(issue="invalid", literal=False)
    assert caplog.records[-1].replay_status == "invalid_output"
    assert reports(caplog) == []

    write = server._write_replay

    def withdraw(response, replay, *args, **kwargs):
        write(response, replay, *args, **kwargs)
        assert response.wake_replay.HasField("literal_probe")
        assert response.wake_replay.HasField("spanish_pair")
        if _replace_grant:
            replay.revoked = threading.Event()
        else:
            replay.revoked.set()

    with monkeypatch.context() as patch:
        patch.setattr(server, "_write_replay", withdraw)
        for _replace_grant in (False, True):
            result = await harness.stub.Transcribe(lab.request(), timeout=18)
            assert not result.HasField("wake_replay")
            assert caplog.records[-1].replay_status == "cancelled"
            assert reports(caplog) == []

    # A replay can remain valid without the optional rates. Even a completed
    # pair in the worker cannot count without those fields in the final result.
    lane = harness.runtime.review
    transcribe = lane.transcribe

    async def incomplete(*args, replay, **kwargs):
        result = await transcribe(*args, replay=replay, **kwargs)
        assert replay.literal is not None and replay.spanish_pair is not None
        if gap == "rates":
            replay.rates = None
        elif gap == "status":
            replay.status = "deadline"
        else:
            # A legacy worker can populate the old fields without classifying an attempt.
            replay.literal_stage = replay.spanish_stage = review.ProbeStage.NONE
        return result

    with monkeypatch.context() as patch:
        patch.setattr(lane, "transcribe", incomplete)
        for gap in ("rates", "status", "stages"):
            result = await harness.stub.Transcribe(lab.request(), timeout=18)
            assert result.HasField("wake_replay")
            assert result.wake_replay.HasField("rates") is (gap != "rates")
            assert caplog.records[-1].replay_status == ("deadline" if gap == "status" else "ok")
            assert reports(caplog) == []

    await send()
    assert sorted(reports(caplog)) == [_LITERAL, _SPANISH]
