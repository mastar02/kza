"""Private opt-in and cancellation over grpc.aio. Synthetic UDS requests, no native models."""

import asyncio
import gc
import threading
import weakref
from dataclasses import replace
from types import SimpleNamespace

import grpc
import pytest
import test_signal_trial as trial
import test_trial_replay as replay
from conftest import GATE_TIMEOUT_S

from nexa_ml import review, server
from nexa_ml.pb import ml_pb2
from nexa_ml.trial_voice import Activity
from nexa_ml.wake_replay import Peaks, RatePeaks

config, ort = replay.config, replay.ort
REVIEW = ml_pb2.STT_MODE_REVIEW


def request(n=1281, **options):
    return trial.tx(n, REVIEW, **(dict(include_wake_rates=True) | options))


async def test_rates_only_on_explicit_private_review_with_no_cross_call_state(harness, ort, caplog):
    caplog.set_level("INFO", logger="nexa_ml.server")
    call = harness.stub.Transcribe
    before = await call(trial.tx(1281, REVIEW), timeout=3)
    assert before.HasField("wake_replay") and not before.wake_replay.HasField("rates")
    ort.names.clear()
    result = await call(request(), timeout=3)
    assert ort.names.count("melspectrogram.onnx") == 42 + 46 + 50
    assert ort.names.count("probe-12.onnx") == 12
    assert result.wake_replay.rates == ml_pb2.WakeRates(
        recipe="oww-tempo-v1", peak_11=0.75, frame_11=1, peak_12=0.25, frame_12=1
    )
    result.wake_replay.ClearField("rates")
    assert result.wake_replay == before.wake_replay
    assert result.text == before.text == "review hola mundo"
    for req in (request(include_wake_rates=False), trial.tx()):
        ort.names.clear()
        legacy = await call(req, timeout=3)
        assert legacy.HasField("wake_replay") and not legacy.wake_replay.HasField("rates")
        assert ort.names.count("melspectrogram.onnx") == (41 if req.mode == trial.TRIAL else 42)
    assert "oww-tempo" not in caplog.text and "review hola" not in caplog.text


async def test_flag_rejected_before_pcm_or_slots_in_every_other_mode(harness, monkeypatch, ort):
    def forbidden(*args, **kwargs):
        raise AssertionError("attempted decode")

    monkeypatch.setattr(server, "decode_pcm_f32le", forbidden)
    for mode in (trial.COMMAND, trial.AMBIENT, trial.TRIAL, 0, 99):
        await trial.reject(harness, trial.tx(mode=mode, include_wake_rates=True))
    assert not harness.fakes.review.loads and not ort.loaded


async def test_review_guards_still_apply_before_opt_in(harness, ort):
    for changes in (
        dict(beam_size=5),
        dict(language="en"),
        dict(hotwords="private-marker"),
        dict(initial_prompt="private-marker"),
        dict(sample_rate=8000),
        dict(n=192001),
    ):
        await trial.reject(harness, request(**changes))
    assert not harness.fakes.review.loads and not ort.loaded


@pytest.mark.parametrize(
    ("n", "last", "last_11", "last_12"),
    [(1, 11, 12, 13), (1280, 11, 12, 13), (1281, 12, 13, 14), (192000, 160, 176, 192)],
)
async def test_last_frame_in_each_view_and_presence_of_zero(harness, monkeypatch, n, last, last_11, last_12):
    engine = harness.runtime.review._wake
    monkeypatch.setattr(engine, "evaluate", lambda *a, **k: Peaks(0.0, 1.0, last, last))
    monkeypatch.setattr(
        engine, "evaluate_rate", lambda _, rate, **k: (0.0, last_11) if rate == 11 else (1.0, last_12)
    )
    result = await harness.stub.Transcribe(request(n), timeout=3)
    assert result.wake_replay.HasField("primary_peak")
    assert result.wake_replay.rates == ml_pb2.WakeRates(
        recipe="oww-tempo-v1", peak_11=0.0, frame_11=last_11, peak_12=1.0, frame_12=last_12
    )


@pytest.mark.parametrize(
    ("base", "field", "bad"),
    [
        (True, "recipe", "private-marker"),
        (True, "primary_peak", float("inf")),
        (True, "primary_peak", 0),
        (True, "probe_peak", False),
        (True, "probe_peak", -0.001),
        (True, "primary_frame", 0),
        (True, "probe_frame", 13),
        (False, "peak_11", float("nan")),
        (False, "peak_12", float("inf")),
        (False, "peak_11", 1.00000001),
        (False, "peak_12", -0.00000001),
        (False, "peak_11", True),
        (False, "peak_12", None),
        (False, "frame_11", 14),
        (False, "frame_12", 15),
        (False, "frame_12", True),
        (False, "frame_11", 1.0),
        (False, "frame_12", 0),
    ],
)
async def test_invalid_output_never_leaks_or_discards_valid_base(
    harness, monkeypatch, caplog, base, field, bad
):
    caplog.set_level("INFO", logger="nexa_ml.server")

    async def corrupt(work, audio, request, *args, **kwargs):
        request.result = replace(Peaks(0.25, 0.75, 1, 12), **({field: bad} if base else {}))
        request.rates = replace(RatePeaks(0.25, 13, 0.75, 14), **({} if base else {field: bad}))

    monkeypatch.setattr(harness.runtime.review, "_replay", corrupt)
    output = await harness.stub.Transcribe(request(), timeout=2)
    assert output.text == "review hola mundo"
    assert output.HasField("wake_replay") is not base
    assert not output.wake_replay.HasField("rates")
    assert "replay_status=invalid_output" in caplog.text
    assert "private-marker" not in caplog.text and output.text not in caplog.text


async def test_unrequested_or_orphan_rates_are_ignored_even_if_supplied_by_the_lane(
    harness, monkeypatch, ort
):
    await replay.warm(harness, ort)
    calls = []

    async def injected(work, audio, request, limit, *, include_rates=False, include_voice=False):
        calls.append((len(audio), include_rates, include_voice))
        orphan = include_rates or (include_voice and len(audio) == 1280)
        request.result = None if orphan else Peaks(0.25, 0.75, 1, 2)
        request.rates = RatePeaks(0.0, 1, 1.0, 2)
        request.include_rates = True
        request.voice = Activity(1, 1, 1, 1)
        request.include_voice = True

    monkeypatch.setattr(harness.runtime.review, "_replay", injected)
    for message, expect_base, expect_voice in [
        (trial.tx(), True, False),
        (trial.tx(1280), True, False),
        (request(include_wake_rates=False), True, False),
        (request(), False, False),
        (trial.tx(1280, include_trial_voice=True), False, False),
        (trial.tx(1281, include_trial_voice=True), True, True),
    ]:
        wanted = (len(message.pcm_f32le) // 4, message.include_wake_rates, message.include_trial_voice)
        result = await harness.stub.Transcribe(message, timeout=2)
        assert calls == [wanted]
        calls.clear()
        assert result.text and result.HasField("wake_replay") == expect_base
        assert not result.wake_replay.HasField("rates")
        assert result.wake_replay.HasField("trial_voice") == expect_voice
        if expect_voice:
            assert result.wake_replay.trial_voice == ml_pb2.TrialVoice(
                recipe="silero80-v1", frames=1, voiced=1, strong=1, longest=1
            )


@pytest.mark.parametrize("cause", ["error", "deadline", "old_bindings", "missing"])
async def test_failed_second_view_preserves_original_pair(harness, monkeypatch, caplog, cause):
    now, called = [123.0], []

    def view(pcm, rate, *, stop):
        called.append(rate)
        if rate == 12:
            if cause == "error":
                raise RuntimeError("private-marker")
            if cause == "deadline":
                now[0] += 2.0
            if cause == "missing":
                return None
        return 0.125, 1

    caplog.set_level("INFO", logger="nexa_ml.server")
    lane = harness.runtime.review
    monkeypatch.setattr(lane._wake, "evaluate_rate", view)
    monkeypatch.setattr(review, "time", SimpleNamespace(monotonic=lambda: now[0]))
    if cause == "old_bindings":
        monkeypatch.delattr(ml_pb2, "WakeRates")
    result = await harness.stub.Transcribe(request(), timeout=3)
    assert called == [11, 12]
    assert result.text == "review hola mundo"
    assert result.wake_replay == ml_pb2.WakeReplay(
        recipe="oww-p12-v1", primary_peak=0.75, probe_peak=0.75, primary_frame=2, probe_frame=12
    )
    assert "private-marker" not in caplog.text and result.text not in caplog.text


@pytest.mark.parametrize("cancel", ["socket", "task", "completion"])
async def test_cancel_is_per_rpc_while_native_work_runs(harness, monkeypatch, cancel):
    events, callbacks, calls, refs = [], [], [], []
    entered, release = threading.Event(), threading.Event()

    def observe(*args, **kwargs):
        request = review.ReplayRequest(*args, **kwargs)
        if request.include_rates:
            events.append(request.revoked)
        return request

    def view(audio, rate, *, stop):
        refs.append(weakref.ref(audio))
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)
        calls.append((rate, stop()))
        return 0.5, 1

    class Context:
        # Keep the completion callback alive beyond the RPC, without cancelling
        # its task or reporting a deadline. This exercises the event alone.
        add_done_callback = staticmethod(callbacks.append)
        done = cancelled = staticmethod(lambda: False)
        time_remaining = staticmethod(lambda: None)

    lane = harness.runtime.review
    monkeypatch.setattr(server, "ReplayRequest", observe)
    monkeypatch.setattr(lane._wake, "evaluate_rate", view)
    context = Context()
    ctx_ref = weakref.ref(context)
    if cancel == "socket":
        call = harness.stub.Transcribe(request(), timeout=GATE_TIMEOUT_S)
    else:
        call = asyncio.create_task(server.MlServicer(harness.runtime).Transcribe(request(), context))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert not events[0].is_set()
        if cancel == "completion":
            callbacks[0](context)
        else:
            assert call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        assert await asyncio.to_thread(events[0].wait, 1)
        assert lane._permit.locked()
        await trial.reject(harness, request(include_wake_rates=False), grpc.StatusCode.RESOURCE_EXHAUSTED)
    finally:
        release.set()
    if cancel == "completion":
        result = await call
        assert result.text and not result.HasField("wake_replay")
    await trial.wait_for(lambda: not lane._permit.locked())
    assert calls == [(11, True)]
    del call, context
    if cancel == "completion":
        gc.collect()
        assert callbacks and ctx_ref() is None and refs[0]() is None
    next_result = await harness.stub.Transcribe(request(), timeout=3)
    assert next_result.wake_replay.HasField("rates")
    assert events[0] is not events[1] and calls[1:] == [(11, False), (12, False)]
