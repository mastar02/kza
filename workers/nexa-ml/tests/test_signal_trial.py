"""Private signal views over a local UDS. Synthetic PCM, real admission gate, fake Turbo."""

import asyncio
import gc
import logging
import threading
import weakref
from dataclasses import replace

import grpc
import numpy as np
import pytest
from conftest import GATE_TIMEOUT_S, Harness

from nexa_ml import whisper_slot
from nexa_ml.config import MlConfig
from nexa_ml.pb import common_pb2, ml_pb2
from nexa_ml.slot import InvalidInputError

MODEL = "whisper-v3-turbo"
LOCAL = "/synthetic/models/" + MODEL
TRIAL = ml_pb2.STT_MODE_SIGNAL_TRIAL
AMBIENT = ml_pb2.STT_MODE_AMBIENT
COMMAND = ml_pb2.STT_MODE_COMMAND


@pytest.fixture
def config(request) -> MlConfig:
    cfg = MlConfig(
        command_stt_device="cuda:0",
        command_stt_model=LOCAL,
        command_stt_compute_type="float16",
        ambient_stt_model=LOCAL,
        ambient_stt_compute_type="float16",
        ambient_stt_workers=1,
        ambient_beam_size=2,
        max_pending=1,
    )
    return replace(cfg, **getattr(request, "param", {}))


def tx(samples=160, mode=TRIAL, **changes):
    options = dict(
        pcm_f32le=bytes(samples * 4),
        sample_rate=16_000,
        language="es",
        beam_size=5 if mode == TRIAL else 0,
        mode=mode,
    )
    return ml_pb2.TranscribeRequest(**(options | changes))


async def reject(harness, message, status=grpc.StatusCode.INVALID_ARGUMENT):
    with pytest.raises(grpc.aio.AioRpcError) as err:
        await harness.stub.Transcribe(message, timeout=2)
    assert err.value.code() == status
    assert "private-marker" not in err.value.details()


@pytest.mark.parametrize(
    "config", [{}, dict(ambient_stt_model=MODEL, command_stt_model=MODEL)], indirect=True
)
async def test_trial_reuses_real_ambient_lane_without_modifying_the_signal_or_defaults(
    harness: Harness, monkeypatch, caplog
):
    assert TRIAL == 4
    caplog.set_level(logging.INFO)
    rt, fakes = harness.runtime, harness.fakes
    model = fakes.command.models[0]
    samples = np.resize(np.array([-32768, -1, 0, 1, 24576, 32767], dtype="<f4") / 32768, 7 * 16_000)
    refs = []
    decode = whisper_slot.transcribe_blocking

    def observe(actual_model, audio, opts, name):
        assert actual_model is model
        np.testing.assert_array_equal(audio, samples)
        result = decode(actual_model, audio, opts, name)
        refs.extend([weakref.ref(audio), weakref.ref(result)])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(whisper_slot, "transcribe_blocking", observe)
        result = await harness.stub.Transcribe(tx(pcm_f32le=samples.tobytes()), timeout=2)
    assert result.model_id == MODEL
    assert result.text == "cmd hola mundo"
    assert (result.compression_ratio, result.avg_logprob, result.no_speech_prob) == pytest.approx(
        (1.8, -0.2, 0.05)
    )
    assert not result.HasField("wake_replay")
    assert model.calls == [
        dict(
            samples=samples.size,
            language="es",
            beam_size=5,
            best_of=1,
            temperature=0.0,
            compression_ratio_threshold=2.0,
            log_prob_threshold=-3.0,
            repetition_penalty=1.05,
            no_repeat_ngram_size=4,
            initial_prompt=None,
            condition_on_previous_text=False,
            vad_filter=False,
        )
    ]
    for mode, beam, vad in ((AMBIENT, 2, True), (COMMAND, 1, False)):
        normal = await harness.stub.Transcribe(tx(mode=mode), timeout=2)
        assert normal.model_id == rt.config.ambient_stt_model
        assert model.calls[-1]["beam_size"] == beam and model.calls[-1]["vad_filter"] is vad
    assert fakes.command.loads == 1 and fakes.review.loads == 0
    assert not any(factory.loads for factory in fakes.ambient)
    assert len(set(model.thread_names)) == 1
    assert "mode=signal_trial" in caplog.text and result.text not in caplog.text
    gc.collect()
    assert refs and all(ref() is None for ref in refs)


async def test_invalid_options_or_pcm_never_reach_a_model(harness, caplog):
    unknown = tx()
    unknown.MergeFromString(b"\x40\x01")  # Future option: field 8, varint 1.
    messages = [
        unknown,
        tx(0),
        tx(7 * 16_000 + 1),
        tx(pcm_f32le=b"bad"),
        tx(sample_rate=0),
        tx(sample_rate=48_000),
        tx(language=""),
        tx(language="ES"),
        tx(language="en"),
        tx(beam_size=0),
        tx(beam_size=1),
        tx(initial_prompt="private-marker"),
        tx(hotwords="private-marker"),
    ]
    for invalid in (float("nan"), float("inf"), -1.0001, 1.0, 0.1, 1 / 65536):
        messages.append(tx(pcm_f32le=np.array([0, invalid], dtype="<f4").tobytes()))
    for msg in messages:
        await reject(harness, msg)
    assert "private-marker" not in caplog.text
    assert not harness.fakes.command.models[0].calls and not harness.fakes.review.loads


@pytest.mark.parametrize("config", [dict(max_audio_seconds=1.0)], indirect=True)
async def test_lower_worker_limit_still_applies(harness):
    await reject(harness, tx(16_001))
    await harness.stub.Transcribe(tx(16_000), timeout=2)


@pytest.mark.parametrize(
    "config",
    [
        dict(offline=False),
        dict(command_stt_model="other", ambient_stt_model="other"),
        dict(command_stt_model="relative/" + MODEL, ambient_stt_model="relative/" + MODEL),
        dict(command_stt_device="cpu", ambient_stt_device="cpu"),
        dict(command_stt_compute_type="int8", ambient_stt_compute_type="int8"),
        dict(command_stt_model="other"),
        dict(ambient_stt_workers=2),
    ],
    indirect=True,
)
async def test_ineligible_model_or_pool_rejects_only_trial(harness):
    await reject(harness, tx(), grpc.StatusCode.UNAVAILABLE)
    assert not harness.fakes.command.models[0].calls
    assert not any(m.calls for f in harness.fakes.ambient for m in f.models)
    assert not harness.fakes.review.loads
    health = await harness.stub.GetHealth(common_pb2.Empty(), timeout=1)
    assert health.base.state == common_pb2.HEALTH_STATE_OK
    for mode in (AMBIENT, COMMAND):
        assert (await harness.stub.Transcribe(tx(mode=mode), timeout=2)).text


async def test_refuse_mismatched_slot_or_returned_identifier(harness, monkeypatch, caplog):
    ambient = harness.runtime.ambient
    with monkeypatch.context() as patch:
        patch.setattr(ambient.slot, "model_name", "private-marker")
        await reject(harness, tx(), grpc.StatusCode.UNAVAILABLE)
    assert not harness.fakes.command.models[0].calls
    transcribe = ambient.transcribe

    async def changed(*args, **kwargs):
        return replace(await transcribe(*args, **kwargs), model_id="private-marker")

    monkeypatch.setattr(ambient, "transcribe", changed)
    await reject(harness, tx(), grpc.StatusCode.UNAVAILABLE)
    assert "private-marker" not in caplog.text


async def test_native_errors_cannot_echo_private_details(harness, caplog):
    for error, expected in (
        (InvalidInputError, grpc.StatusCode.INVALID_ARGUMENT),
        (ValueError, grpc.StatusCode.INTERNAL),
    ):

        def fail(error=error):
            raise error("private-marker")

        harness.fakes.command.hook = fail
        await reject(harness, tx(), expected)
    assert "private-marker" not in caplog.text


@pytest.fixture
def blocked(harness):
    release = threading.Event()

    def hold():
        if not release.wait(GATE_TIMEOUT_S):
            raise TimeoutError("test did not release synthetic model")

    harness.fakes.command.hook = hold
    try:
        yield release
    finally:
        release.set()


async def wait_for(condition):
    async with asyncio.timeout(GATE_TIMEOUT_S / 2):
        while not condition():
            await asyncio.sleep(0.001)


async def test_command_can_overtake_trial_even_with_full_ambient_queue(harness, blocked):
    gate = harness.runtime.command._gate
    call = harness.stub.Transcribe
    active = call(tx(100, AMBIENT), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: gate.slot.inflight == 1)
    waiting = call(tx(101), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: len(gate._ambient) == 1)
    await reject(harness, tx(102, AMBIENT), grpc.StatusCode.RESOURCE_EXHAUSTED)
    await reject(harness, tx(103), grpc.StatusCode.RESOURCE_EXHAUSTED)
    command = call(tx(104, COMMAND), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: len(gate._commands) == 1)
    blocked.set()
    await asyncio.gather(active, waiting, command)
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 104, 101]


async def test_expired_trial_leaves_no_work_in_ambient_queue(harness, blocked):
    gate = harness.runtime.command._gate
    call = harness.stub.Transcribe
    active = call(tx(100, COMMAND), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: gate.slot.inflight == 1)
    waiting = call(tx(101), timeout=0.2)
    await wait_for(lambda: len(gate._ambient) == 1)
    with pytest.raises(grpc.aio.AioRpcError) as error:
        await waiting
    assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    await wait_for(lambda: not gate._ambient)
    fresh = call(tx(102), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: len(gate._ambient) == 1)
    blocked.set()
    await asyncio.gather(active, fresh)
    assert [c["samples"] for c in harness.fakes.command.models[0].calls] == [100, 102]


async def test_cancelled_native_trial_cannot_free_the_lane_or_reorder_live_commands(
    harness, blocked, monkeypatch
):
    gate = harness.runtime.command._gate
    call = harness.stub.Transcribe
    refs = []
    model = harness.fakes.command.models[0]
    decode = model.transcribe

    def observe(audio, **kwargs):
        if audio.size == 100:
            refs.append(weakref.ref(audio))
        return decode(audio, **kwargs)

    monkeypatch.setattr(model, "transcribe", observe)
    active = call(tx(100), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: bool(model.calls))
    assert active.cancel()
    with pytest.raises(asyncio.CancelledError):
        await active
    ambient = call(tx(101, AMBIENT), timeout=GATE_TIMEOUT_S)
    command = call(tx(102, COMMAND), timeout=GATE_TIMEOUT_S)
    await wait_for(lambda: len(gate._ambient) == len(gate._commands) == 1)
    assert gate.slot.inflight == 1 and refs[0]() is not None
    blocked.set()
    await asyncio.gather(ambient, command)
    assert [c["samples"] for c in model.calls] == [100, 102, 101]
    assert gate.slot.inflight == 0
    gc.collect()
    assert refs[0]() is None
