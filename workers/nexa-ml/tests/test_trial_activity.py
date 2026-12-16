"""A private Silero measure shares the replay lane, never the live path."""

import asyncio
import threading
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
import test_signal_trial as trial
import test_trial_replay as replay
from conftest import GATE_TIMEOUT_S

from nexa_ml import review as review_module
from nexa_ml.pb import ml_pb2
from nexa_ml.review import ReplayRequest
from nexa_ml.trial_voice import Activity

ort = replay.ort
config = replay.config
GOOD = Activity(2, 1, 1, 1)


def request():
    return trial.tx(samples=3839, include_trial_voice=True)


@pytest.mark.parametrize("mode", [trial.AMBIENT, trial.COMMAND, ml_pb2.STT_MODE_REVIEW, 0])
async def test_voice_requires_explicit_signal_trial(harness, mode):
    with pytest.raises(grpc.aio.AioRpcError) as exc:
        await harness.stub.Transcribe(trial.tx(mode=mode, include_trial_voice=True), timeout=2)
    assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert harness.runtime.review._executor is None


async def test_only_requested_complete_trials_share_the_original_after_turbo(harness, ort, monkeypatch):
    lane = harness.runtime.review
    assert lane._voice is not None and lane._voice._session is None
    called = []
    event_loop = threading.get_ident()

    def observe(pcm, *, stop):
        assert not stop()
        assert threading.get_ident() != event_loop and lane._permit.locked()
        assert not harness.runtime.command.slot.inflight
        called.append(pcm.tobytes())
        return Activity(len(pcm) // 1280, 0, 0, 0)

    monkeypatch.setattr(lane, "_voice", SimpleNamespace(evaluate=observe))
    replay.unchanged(await harness.stub.Transcribe(request(), timeout=2))
    await replay.warm(harness, ort)
    for msg in [trial.tx(samples=1280), trial.tx(samples=1279, include_trial_voice=True)]:
        result = await harness.stub.Transcribe(msg, timeout=2)
        assert result.HasField("wake_replay") and not result.wake_replay.HasField("trial_voice")
    assert not called
    for n in [1280, 2559, 3839, 112000]:
        pcm = np.resize(np.array([-0.25, 0.25, 0, 0.5], "<f4"), n).tobytes()
        tx = trial.tx(pcm_f32le=pcm, include_trial_voice=True)
        result = await harness.stub.Transcribe(tx, timeout=2)
        assert result.text == "cmd hola mundo"
        assert result.wake_replay.trial_voice == ml_pb2.TrialVoice(
            recipe="silero80-v1", frames=n // 1280, voiced=0, strong=0, longest=0
        )
        assert not result.wake_replay.HasField("rates")
        assert called[-1] == pcm
    assert len(called) == 4


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "private-marker",
        True,
        Activity(2, True, 1, 1),
        Activity(3, 1, 1, 1),
        Activity(2, 0, 1, 1),
        Activity(2, 2, 2, 1),
        Activity(2, 1, -1, 1),
        Activity(2, 2, 0, 1),
        Activity(2, 3, 2, 2),
        Activity(2, 1, 1, 0),
    ],
)
async def test_invalid_or_failed_measure_preserves_completed_base(harness, ort, monkeypatch, caplog, bad):
    await replay.warm(harness, ort)

    def measure(*_args, **_kwargs):
        if bad is True:
            raise RuntimeError("private-marker")
        return bad

    monkeypatch.setattr(harness.runtime.review, "_voice", SimpleNamespace(evaluate=measure))
    result = await harness.stub.Transcribe(request(), timeout=2)
    assert result.text == "cmd hola mundo"
    assert result.wake_replay.recipe == "oww-p12-v1"
    assert not result.wake_replay.HasField("trial_voice")
    assert "private-marker" not in caplog.text


@pytest.mark.parametrize("why", ["timeout", "cancel", "revoked"])
async def test_abandoned_activity_holds_one_native_permit_and_drops_late_values(
    harness, ort, monkeypatch, why
):
    await replay.warm(harness, ort)
    lane = harness.runtime.review
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()

    def measure(_audio, *, stop):
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)
        if stop():
            stopped.set()
        return GOOD

    monkeypatch.setattr(lane, "_voice", SimpleNamespace(evaluate=measure))
    monkeypatch.setattr(review_module, "_TRIAL_VOICE_MAX_S", 0.045 if why == "timeout" else 0.250)
    revoked = threading.Event()
    packet = ReplayRequest(lambda: 1.8, revoked=revoked, include_voice=True, voice=GOOD)
    future = asyncio.create_task(lane.trial_replay(np.zeros(3839, np.float32), packet))
    try:
        await trial.wait_for(entered.is_set)
        assert packet.voice is None
        if why == "cancel":
            future.cancel()
            with pytest.raises(asyncio.CancelledError):
                await future
            assert packet.status == "cancelled" and packet.result is None
        elif why == "timeout":
            await future
            assert packet.status == "ok" and packet.result is not None
        else:
            revoked.set()
        assert lane._permit.locked()
        replay.unchanged(await harness.stub.Transcribe(request(), timeout=2))
    finally:
        release.set()
        if not future.cancelled():
            await future
    await trial.wait_for(lambda: not lane._permit.locked())
    assert stopped.is_set() and packet.voice is None
    if why == "revoked":
        assert packet.result is None and packet.status == "cancelled"
