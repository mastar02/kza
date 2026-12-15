"""SIGNAL_TRIAL may reuse an idle, warm private CPU replay after a complete Turbo response."""

import asyncio
import gc
import threading
import time
import weakref
from dataclasses import replace
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
import test_signal_trial as trial
import test_wake_replay as wake
from conftest import GATE_TIMEOUT_S, Harness

from nexa_ml import review as review_module
from nexa_ml import server
from nexa_ml.config import MlConfig
from nexa_ml.observability import InferenceTiming
from nexa_ml.pb import ml_pb2

# Reuse the offline pinned model fixtures, including scratch-buffer inspection.
ort = wake.ort


@pytest.fixture
def config(ort):
    return MlConfig(
        paths_models_dir=str(ort.root),
        command_stt_device="cuda:0",
        command_stt_compute_type="float16",
        ambient_stt_model=trial.MODEL,
        ambient_stt_compute_type="float16",
        ambient_stt_workers=1,
    )


async def warm(harness, ort):
    result = await harness.stub.Transcribe(wake.request(), timeout=2)
    assert result.HasField("wake_replay") and not harness.runtime.review._permit.locked()
    ort.names.clear()


def unchanged(result):
    assert result.model_id == trial.MODEL
    assert result.text == "cmd hola mundo"
    assert (result.compression_ratio, result.avg_logprob, result.no_speech_prob) == pytest.approx(
        (1.8, -0.2, 0.05)
    )
    assert not result.HasField("wake_replay")


async def test_trial_cannot_initialize_either_cpu_model(harness: Harness, ort):
    review = harness.runtime.review
    unchanged(await harness.stub.Transcribe(trial.tx(), timeout=1))
    assert review._executor is None and not ort.loaded and not harness.fakes.review.loads
    # A private read that did not request peaks warms only Large.
    opts = review.options(language="es", beam_size=1, initial_prompt="", hotwords="")
    await review.transcribe(np.zeros(1600, np.float32), opts, timing=InferenceTiming())
    unchanged(await harness.stub.Transcribe(trial.tx(), timeout=1))
    assert not ort.loaded and harness.fakes.review.loads == 1


async def test_review_then_four_trial_signals_replay_only_their_own_pcm_off_gpu(
    harness: Harness, ort, caplog, monkeypatch
):
    caplog.set_level("INFO", logger="nexa_ml.server")
    await warm(harness, ort)
    review = harness.runtime.review
    evaluate = review._wake.evaluate
    refs, slots = [], []

    def observe(audio, *, stop):
        refs.append(weakref.ref(audio))
        slots.append(harness.runtime.command.slot.inflight)
        return evaluate(audio, stop=stop)

    monkeypatch.setattr(review._wake, "evaluate", observe)
    # The four transforms arrive as independent pre-quantized requests. No channel ID on this RPC.
    for index, size in enumerate([1, 1280, 1281, 7 * 16000]):
        vector = np.resize(np.array([-32768, index, 32767, -100 * index], "<f4") / 32768, size)
        ort.zero = index == 1
        result = await harness.stub.Transcribe(trial.tx(pcm_f32le=vector.tobytes()), timeout=2)
        peaks = result.wake_replay
        assert peaks.recipe == "oww-p12-v1"
        assert peaks.HasField("primary_peak") and peaks.HasField("probe_peak")
        assert peaks.primary_peak == peaks.probe_peak == (0.0 if ort.zero else 0.75)
        assert peaks.primary_frame == (1 if ort.zero else 2)
        assert peaks.probe_frame == (1 if ort.zero else 10 + (size + 1279) // 1280)
        original = np.concatenate([frame[480:] for frame in ort.inputs[30:]])
        np.testing.assert_array_equal(original[:size], np.trunc(vector * 32767))
        assert not original[size:].any() and not review._permit.locked()
        assert all(not array.any() for array in ort.buffers)
        assert result.model_id == trial.MODEL and result.text == "cmd hola mundo"
    assert slots == [0] * 4
    assert len(ort.loaded) == 4 and harness.fakes.review.loads == 1
    assert len(harness.fakes.review.models[0].calls) == 1
    assert set(ort.threads) == set(harness.fakes.review.models[0].thread_names)
    assert threading.current_thread().name not in ort.threads
    observed = [r for r in caplog.records if getattr(r, "mode", None) == "signal_trial"]
    assert len(observed) == 4
    assert all(r.replay_status == "ok" and 0 <= r.replay_ms <= r.rpc_ms for r in observed)
    assert all(marker not in caplog.text for marker in ("cmd hola", "oww-p12", "0.75", "primary_peak"))
    ort.names.clear()
    await wake.live(harness)
    assert not ort.names
    gc.collect()
    assert all(ref() is None for ref in refs)


async def test_busy_review_never_queues_trial_replay(harness, ort, caplog):
    caplog.set_level("INFO", logger="nexa_ml.server")
    await warm(harness, ort)
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)

    harness.fakes.review.hook = block
    active = harness.stub.Transcribe(wake.request(), timeout=3)
    try:
        await trial.wait_for(entered.is_set)
        unchanged(await harness.stub.Transcribe(trial.tx(), timeout=1))
        assert "replay_status=busy" in caplog.text and not ort.names
    finally:
        release.set()
        assert (await active).HasField("wake_replay")
    assert ort.names.count("melspectrogram.onnx") == 42  # only the active review


@pytest.mark.parametrize("phase", ["timeout", "cancel", "close"])
async def test_trial_abandonment_keeps_native_permit_but_releases_turbo(
    harness, ort, phase, caplog, monkeypatch
):
    caplog.set_level("INFO", logger="nexa_ml.server")
    await warm(harness, ort)
    review = harness.runtime.review
    entered, release = threading.Event(), threading.Event()

    evaluate = review._wake.evaluate
    refs = []

    def observe(audio, *, stop):
        refs.append(weakref.ref(audio))
        return evaluate(audio, stop=stop)

    monkeypatch.setattr(review._wake, "evaluate", observe)

    def block(name):
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)

    ort.before_run = block
    call = harness.stub.Transcribe(trial.tx(), timeout=2)
    try:
        await trial.wait_for(entered.is_set)
        assert harness.runtime.command.slot.inflight == 0
        if phase == "cancel":
            assert call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await trial.wait_for(lambda: "replay_status=cancelled" in caplog.text)
        elif phase == "timeout":
            unchanged(await call)
            assert "replay_status=deadline" in caplog.text
        else:
            review.close()
        assert review._permit.locked()
        await wake.live(harness)
        unchanged(await harness.stub.Transcribe(trial.tx(), timeout=1))
        await trial.reject(
            harness,
            wake.request(),
            grpc.StatusCode.UNAVAILABLE if phase == "close" else grpc.StatusCode.RESOURCE_EXHAUSTED,
        )
    finally:
        release.set()
    if phase == "close":
        unchanged(await call)
        await review.wait_closed()
    await trial.wait_for(lambda: not review._permit.locked())
    assert ort.names == ["melspectrogram.onnx"]
    assert all(not array.any() for array in ort.buffers)
    del call
    gc.collect()
    assert len(refs) == 1 and refs[0]() is None
    if phase != "close":
        ort.before_run = None
        assert (await harness.stub.Transcribe(trial.tx(), timeout=1)).HasField("wake_replay")


@pytest.mark.parametrize("phase", ["failed", "wrapper", "invalid", "old", "bad_head"])
async def test_optional_failure_never_discards_a_valid_trial(harness, ort, caplog, monkeypatch, phase):
    caplog.set_level("INFO", logger="nexa_ml.server")
    await warm(harness, ort)

    def fail(*args, **kwargs):
        raise RuntimeError("private-marker")

    async def broken_wrapper(audio, replay):
        replay.result = wake.wr.Peaks(0.4, 0.8, 1, 1)
        raise RuntimeError("private-marker")

    if phase == "wrapper":
        monkeypatch.setattr(harness.runtime.review, "trial_replay", broken_wrapper)
    elif phase == "failed":
        monkeypatch.setattr(harness.runtime.review._wake, "evaluate", fail)
    elif phase == "invalid":
        monkeypatch.setattr(harness.runtime.review._wake, "evaluate", lambda *args, **kwargs: object())
    elif phase == "old":
        monkeypatch.delattr(ml_pb2, "WakeReplay")
    else:
        ort.bad = "probe-12.onnx"
    unchanged(await harness.stub.Transcribe(trial.tx(), timeout=1))
    assert not harness.runtime.review._permit.locked()
    status = "unavailable" if phase in ("bad_head", "failed", "wrapper") else "invalid_output"
    assert f"replay_status={status}" in caplog.text
    assert "private-marker" not in caplog.text and "cmd hola" not in caplog.text
    assert all(not array.any() for array in ort.buffers)


async def test_trial_failure_or_model_mismatch_precedes_any_replay(harness, ort, monkeypatch):
    await warm(harness, ort)
    await trial.reject(harness, trial.tx(beam_size=1))
    target = harness.runtime.ambient
    transcribe = target.transcribe

    async def changed(*args, **kwargs):
        return replace(await transcribe(*args, **kwargs), model_id="wrong")

    monkeypatch.setattr(target, "transcribe", changed)
    await trial.reject(harness, trial.tx(), grpc.StatusCode.UNAVAILABLE)

    def fail():
        raise RuntimeError("private-marker")

    harness.fakes.command.hook = fail
    await trial.reject(harness, trial.tx(), grpc.StatusCode.INTERNAL)
    assert not ort.names


@pytest.mark.parametrize(
    ("rpc_remaining", "age_ms", "done", "allowed"),
    [
        (None, 0, False, True),
        (None, 1950, False, False),
        (9, 1950, False, False),
        (0.05, 0, False, False),
        (0.1, 0, False, False),
        (1, 0, True, False),
    ],
)
async def test_trial_accounts_for_elapsed_request_and_rpc_margin(
    harness, ort, monkeypatch, rpc_remaining, age_ms, done, allowed
):
    await warm(harness, ort)
    context = SimpleNamespace(
        done=lambda: done, cancelled=lambda: False, time_remaining=lambda: rpc_remaining
    )
    elapsed = SimpleNamespace(perf_counter_ns=lambda: time.perf_counter_ns() + age_ms * 1_000_000)
    monkeypatch.setattr(server, "time", elapsed)
    result = await server.MlServicer(harness.runtime).Transcribe(trial.tx(), context)
    assert result.HasField("wake_replay") == bool(ort.names) == allowed
    if not allowed:
        unchanged(result)


@pytest.mark.parametrize(("remaining", "age_ms", "cap"), [(None, 0, 0.350), (0.3, 0, 0.2), (3, 1750, 0.15)])
async def test_trial_timeout_is_capped_by_both_clocks(harness, ort, monkeypatch, remaining, age_ms, cap):
    await warm(harness, ort)
    budgets = []

    class Loop:
        def __getattr__(self, name):
            return getattr(asyncio, name)

        def timeout(self, seconds):
            budgets.append(seconds)
            return asyncio.timeout(seconds)

    monkeypatch.setattr(review_module, "asyncio", Loop())
    elapsed = SimpleNamespace(perf_counter_ns=lambda: time.perf_counter_ns() + age_ms * 1_000_000)
    monkeypatch.setattr(server, "time", elapsed)
    context = SimpleNamespace(done=lambda: False, cancelled=lambda: False, time_remaining=lambda: remaining)
    result = await server.MlServicer(harness.runtime).Transcribe(trial.tx(), context)
    assert result.text == "cmd hola mundo"
    assert len(budgets) == 1 and 0 < budgets[0] <= cap
