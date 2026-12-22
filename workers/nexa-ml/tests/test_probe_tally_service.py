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
_SINK_CANARY = "synthetic-private"
_TALLY_FORMAT = "ml_review_probes reader=%s n=32 skipped=%d late=%d unavailable=%d rejected=%d measured=%d"
_LITERAL = "ml_review_probes reader=literal n=32 skipped=0 late=0 unavailable=0 rejected=0 measured=32"
_SPANISH = "ml_review_probes reader=spanish n=32 skipped=0 late=0 unavailable=0 rejected=0 measured=32"
_RPC_FIELDS = (
    "rpc slot mode voice audio_ms input_count rpc_ms infer_ms inference_finished "
    "ttfa_ms chunks status error_kind replay_status replay_ms"
).split()


def _check_rpc(record):
    # This fixture sends only successful, 320 ms Transcribe RPCs and shares
    # the command slot for the synthetic signal trial. Bind structured and text fields.
    assert vars(record).keys() - _STANDARD == set(_RPC_FIELDS)
    assert (record.mode, record.slot) in (("review", "stt-review"), ("signal_trial", "stt-command"))
    assert record.rpc == "Transcribe" and record.status == "OK"
    assert record.replay_status in ("ok", "invalid_output", "cancelled", "deadline")
    assert record.voice is record.input_count is record.ttfa_ms is record.chunks is record.error_kind is None
    assert record.inference_finished is True and record.audio_ms == 320
    for name in ("mode", "slot", "rpc", "status", "replay_status"):
        assert type(vars(record)[name]) is str
    for name in ("rpc_ms", "infer_ms", "audio_ms", "replay_ms"):
        value = vars(record)[name]
        assert type(value) is int and value >= 0
    payload = " ".join(f"{key}={vars(record)[key]}" for key in _RPC_FIELDS)
    assert record.args == (payload,) and type(record.args[0]) is str


def reports(caplog):
    messages = []
    markers = (_CANARY, _SINK_CANARY, "review hola", lab.ROOT, "Nexa,", "apagá la luz")
    for record in caplog.records:
        # Formatting can omit args and structured fields even on the root logger.
        raw = repr(vars(record))
        assert not any(marker in raw for marker in markers)
        if record.name != "nexa_ml" and not record.name.startswith("nexa_ml."):
            continue
        assert record.name == _SERVER and record.levelno == logging.INFO
        assert record.exc_info is record.exc_text is record.stack_info is None
        assert type(record.msg) is str and type(record.args) is tuple
        if record.msg == "ml_rpc %s":
            _check_rpc(record)
            continue
        assert record.msg == _TALLY_FORMAT and vars(record).keys() <= _STANDARD
        assert len(record.args) == 6
        reader, *counts = record.args
        assert type(reader) is str and reader in ("literal", "spanish")
        assert all(type(n) is int and n >= 0 for n in counts) and sum(counts) == 32
        messages.append(record.getMessage())
    assert not any(marker in caplog.text for marker in markers)
    return messages


@pytest.fixture
def rpc(harness, ort, caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="nexa_ml")

    async def call(request, *, timeout=18, status="ok"):
        before = len(caplog.records)
        try:
            result = await harness.stub.Transcribe(request, timeout=timeout)
        finally:
            ort.buffers.clear()
        current = [r for r in caplog.records[before:] if r.name == _SERVER and r.msg == "ml_rpc %s"]
        assert len(current) == 1 and current[0].replay_status == status
        return result

    return call


@pytest.fixture
def send(rpc, clock, monkeypatch):
    """Substitute only model loading and inference within the real private lane and RPC writer."""
    fault = None

    def measure(session, samples, stop):
        if fault == "literal_error":
            raise RuntimeError(_CANARY)
        if fault == "literal_late":
            clock.now += 1
        if fault == "replay_late":
            clock.now += 2  # Exhaust the replay deadline before Spanish can start.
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
            status = "invalid_output" if issue == "invalid" else "ok"
            response = await rpc(lab.request(enabled=enabled), timeout=timeout, status=status)
        finally:
            fault = None
        wake = response.wake_replay
        assert wake.HasField("rates")
        assert wake.HasField("literal_probe") is literal
        assert wake.HasField("spanish_pair") is spanish

    return call


async def test_reader_batches_advance_independently_and_restart_at_zero(
    send, rpc, harness, monkeypatch, caplog
):
    for _ in range(30):
        await send()
    lane = harness.runtime.review
    transcribe = lane.transcribe
    opted_in = []

    async def unsolicited(*args, replay, **kwargs):
        result = await transcribe(*args, replay=replay, **kwargs)
        opted_in.append(replay.include_literal)
        # A worker stage cannot opt a client into either reader.
        replay.literal_stage = replay.spanish_stage = review.ProbeStage.FINISHED
        return result

    with monkeypatch.context() as patch:
        patch.setattr(lane, "transcribe", unsolicited)
        await send(enabled=False, spanish=False)
        out = await rpc(lab.rates.request(5120), timeout=3)
        assert opted_in == [True, False] and out.wake_replay.HasField("rates")
    trial = await rpc(lab.trial.tx(5120), timeout=3)
    for response in (out, trial):
        assert response.HasField("wake_replay")
        assert not response.wake_replay.HasField("literal_probe")
        assert not response.wake_replay.HasField("spanish_pair")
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


async def test_original_rpc_controls_projection_and_counts_even_with_valid_unsolicited_payloads(
    send, rpc, harness, monkeypatch, caplog
):
    for _ in range(30):
        await send()
    lane = harness.runtime.review
    transcribe = lane.transcribe
    options, payload = [], []

    async def unsolicited(*args, replay, **kwargs):
        result = await transcribe(*args, replay=replay, **kwargs)
        assert replay.include_rates and not replay.include_voice
        options.append((replay.include_literal, replay.spanish_pair_recipe))
        if replay.spanish_pair_recipe == 1:
            # Keep only validated auxiliary values from the same synthetic input.
            assert replay.literal is not None and replay.spanish_pair is not None
            payload.append((replay.literal, replay.spanish_pair))
        else:
            assert replay.spanish_pair is None
            assert (replay.literal is not None) is replay.include_literal
            replay.include_literal = True
            replay.spanish_pair_recipe = 1
            replay.literal, replay.spanish_pair = payload[0]
            replay.literal_stage = replay.spanish_stage = review.ProbeStage.FINISHED
        return result

    with monkeypatch.context() as patch:
        patch.setattr(lane, "transcribe", unsolicited)
        complete = (await rpc(lab.request())).wake_replay
        assert all(complete.HasField(field) for field in ("rates", "literal_probe", "spanish_pair"))
        rates_request = lab.request(enabled=False)
        rates_request.include_literal_probe = False
        rates = (await rpc(rates_request)).wake_replay
        assert reports(caplog) == []  # 31 valid observations for each reader.
        literal = (await rpc(lab.request(enabled=False))).wake_replay
        assert options == [(True, 1), (False, 0), (True, 0)]
        complete.ClearField("spanish_pair")
        assert literal == complete
        complete.ClearField("literal_probe")
        assert rates == complete
        assert reports(caplog) == [_LITERAL]
    await send()
    assert reports(caplog) == [_LITERAL, _SPANISH]


async def test_lane_causes_and_returned_but_rejected_pair_cross_the_service_boundary(
    send, monkeypatch, caplog
):
    # Distinct totals per cause and reader make swapped counters observable.
    await send(timeout=3, literal=False, spanish=False)
    for _ in range(6):
        await send()
    for _ in range(2):
        await send(issue="literal_late", literal=False)
    await send(issue="replay_late", literal=False, spanish=False)
    for _ in range(4):
        await send(issue="spanish_late", spanish=False)
    for _ in range(5):
        await send(issue="literal_error", literal=False)
    for _ in range(6):
        await send(issue="spanish_error", spanish=False)
    compare = review_spanish.SpanishReader.compare

    def wrong_length(reader, pcm, *, stop):
        return replace(compare(reader, pcm, stop=stop), samples=len(pcm) + 1)

    monkeypatch.setattr(review_spanish.SpanishReader, "compare", wrong_length)
    for _ in range(6):
        await send(spanish=False)
    assert reports(caplog) == []
    await send(spanish=False)
    assert sorted(reports(caplog)) == [
        "ml_review_probes reader=literal n=32 skipped=1 late=3 unavailable=5 rejected=0 measured=23",
        "ml_review_probes reader=spanish n=32 skipped=2 late=4 unavailable=6 rejected=7 measured=13",
    ]


async def test_no_credit_to_either_sibling_before_final_wire_and_grant_checks(
    harness, send, rpc, caplog, monkeypatch
):
    for _ in range(31):
        await send()
    assert reports(caplog) == []
    # Invalid literal output preserves the valid Spanish field but invalidates the RPC observation.
    await send(issue="invalid", literal=False)
    assert reports(caplog) == []

    write = server._write_replay
    withdrawals = []

    def withdraw(response, replay, *args, **kwargs):
        grant = replay.revoked
        assert grant is not None and not grant.is_set()
        write(response, replay, *args, **kwargs)
        assert replay.revoked is grant and not grant.is_set()
        assert response.wake_replay.HasField("literal_probe")
        assert response.wake_replay.HasField("spanish_pair")
        withdrawals.append(action)
        if action == "replace":
            replay.revoked = threading.Event()  # Unset, but not the RPC's original event.
        elif action == "remove":
            replay.revoked = None
        else:
            grant.set()

    with monkeypatch.context() as patch:
        patch.setattr(server, "_write_replay", withdraw)
        for action in ("revoke", "replace", "remove"):
            result = await rpc(lab.request(), status="cancelled")
            assert withdrawals[-1] == action
            # Withdrawal after writing suppresses the private projection only.
            assert result.text == "review hola mundo" and not result.HasField("wake_replay")
            assert reports(caplog) == []
    assert withdrawals == ["revoke", "replace", "remove"]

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
            result = await rpc(lab.request(), status="deadline" if gap == "status" else "ok")
            assert result.HasField("wake_replay")
            for field in ("rates", "literal_probe", "spanish_pair"):
                assert result.wake_replay.HasField(field) is (gap != "rates")
            assert reports(caplog) == []

    await send()
    assert sorted(reports(caplog)) == [_LITERAL, _SPANISH]


@pytest.mark.parametrize("logger", [None, "synthetic.backend"])
def test_reports_reject_a_sink_diagnostic_even_outside_the_worker(caplog, logger):
    caplog.set_level(logging.DEBUG)
    assert reports(caplog) == []
    logging.getLogger(logger).debug("sink=%s", "synthetic-private")
    with pytest.raises(AssertionError):
        reports(caplog)


@pytest.mark.parametrize("logger", [None, "synthetic.backend"])
@pytest.mark.parametrize("hidden", ["args", "extra"])
@pytest.mark.parametrize("canary", [_SINK_CANARY, _CANARY])
def test_reports_reject_unrendered_canary_outside_the_worker(caplog, logger, hidden, canary):
    caplog.set_level(logging.DEBUG)
    backend = logging.getLogger(logger)
    for value in ("ordinary", canary):
        args = {"state": "fallback", "unused": value if hidden == "args" else "ok"}
        extra = {"context": {"detail": value if hidden == "extra" else "ok"}}
        backend.debug("sink=%(state)s", args, extra=extra)
        assert caplog.records[-1].getMessage() == "sink=fallback"
        if value == "ordinary":
            assert reports(caplog) == []
    assert canary not in caplog.text
    with pytest.raises(AssertionError):
        reports(caplog)


@pytest.mark.parametrize(
    "leak", ["rpc_extra", "rpc_args", "rpc_drift", "rpc_stack", "tally_args", "tally_extra", "auxiliary"]
)
def test_unrendered_payload_is_rejected_even_if_the_public_line_does_not_change(caplog, leak):
    caplog.set_level(logging.DEBUG, logger="nexa_ml")
    timing = server.InferenceTiming()
    timing.wrap("stt-review", lambda _: None)(None)
    server.RpcObservation(timing, mode="review", audio_ms=320, replay_status="ok", replay_ms=0).log(
        "Transcribe"
    )
    server.logger.info(_TALLY_FORMAT, "literal", 0, 0, 0, 0, 32)
    assert reports(caplog) == [_LITERAL]
    rpc, tally = [r for r in caplog.records if r.name == _SERVER]
    original = rpc.getMessage()
    if leak == "rpc_extra":
        rpc.reader = _CANARY
    elif leak == "rpc_args":
        rpc.msg, rpc.args = "%(visible)s", {"visible": original, "hidden": _CANARY}
    elif leak == "rpc_drift":
        rpc.infer_ms += 1
    elif leak == "rpc_stack":
        rpc.stack_info = _CANARY
    elif leak == "tally_extra":
        tally.reader = "literal"
    elif leak == "tally_args":
        # A hidden, mismatched reader may look like another allowed counter.
        tally.msg = _LITERAL.replace("measured=32", "measured=%(measured)d")
        tally.args = {"reader": "0", "measured": 32}
    else:
        logging.getLogger("nexa_ml.review_spanish").debug("apagá la luz")
    assert rpc.getMessage() == original and tally.getMessage() == _LITERAL
    with pytest.raises(AssertionError):
        reports(caplog)


async def test_failed_literal_emission_keeps_the_spanish_batch_and_resets_both_windows(
    send, caplog, monkeypatch, capsys
):
    for _ in range(31):
        await send()
    assert reports(caplog) == []
    attempted = []
    info = server.logger.info

    def sink(message, *args, **kwargs):
        attempted.append((message, args, kwargs))
        if args[0] == "literal":
            raise OSError(_SINK_CANARY)
        info(message, *args, **kwargs)

    # Simulate a propagating sink failure at the same RPC that closes both batches.
    with monkeypatch.context() as patch:
        patch.setattr(server.logger, "info", sink)
        await send(issue="literal_error", literal=False)
    assert capsys.readouterr() == ("", "")
    assert attempted == [
        (_TALLY_FORMAT, ("literal", 0, 0, 1, 0, 31), {}),
        (_TALLY_FORMAT, ("spanish", 0, 0, 0, 0, 32), {}),
    ]
    assert reports(caplog) == [_SPANISH]
    for _ in range(31):
        await send()
    assert reports(caplog) == [_SPANISH]
    await send()
    assert sorted(reports(caplog)) == [_LITERAL, _SPANISH, _SPANISH]
