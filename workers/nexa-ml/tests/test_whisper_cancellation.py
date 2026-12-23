"""Cancellation must not turn a bounded Whisper queue into retained inputs.

Exercise a separate COMMAND lane, the shared priority gate and a one-member
AMBIENT pool. Only the models are doubles. No RPC transport is involved.
"""

import asyncio
import gc
import threading
import weakref

import numpy as np
import pytest
from conftest import GATE_TIMEOUT_S, Fakes

from nexa_ml.config import MlConfig
from nexa_ml.runtime import MlRuntime
from nexa_ml.whisper_slot import WhisperSlot


async def _interrupt(task, deadline):
    assert not task.done()
    if deadline:
        # Expire on the next loop iteration, after admission.
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0):
                await task
    else:
        assert task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def _enqueue(target, audio):
    template = target if isinstance(target, WhisperSlot) else target.template
    opts = template.options(language="es", beam_size=1, initial_prompt="", hotwords="")
    return asyncio.create_task(target.transcribe(audio, opts))


async def _discard(target, samples, deadline):
    audio = np.zeros(samples, np.float32)
    task = _enqueue(target, audio)
    await asyncio.sleep(0)  # Register the waiter while the first call holds the model.
    await _interrupt(task, deadline)
    return weakref.ref(audio)


@pytest.mark.parametrize("lane", ["command", "shared", "pool"])
@pytest.mark.parametrize("deadline", [False, True], ids=["cancel", "timeout"])
async def test_reused_capacity_releases_waiting_inputs(fakes: Fakes, lane: str, deadline: bool):
    cfg = MlConfig(
        command_stt_device="cpu",
        ambient_stt_device="cpu",
        ambient_stt_model="whisper-v3-turbo" if lane == "shared" else "whisper-large-v3",
        ambient_stt_workers=1,
        max_pending=2,
    )
    runtime = MlRuntime(cfg, fakes.loaders(1))
    factory = fakes.ambient[0] if lane == "pool" else fakes.command
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def hold():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(GATE_TIMEOUT_S)

    factory.hook = hold
    target = runtime.ambient if lane == "pool" else runtime.command
    first = runtime.ambient if lane == "shared" else target
    slot = runtime.ambient.template.slot if lane == "pool" else runtime.command.slot
    try:
        await slot.load()
        active = _enqueue(first, np.zeros(100, np.float32))
        async with asyncio.timeout(GATE_TIMEOUT_S):
            await entered.wait()
            # The native call must keep its slot even after caller cancellation.
            await _interrupt(active, deadline)
            refs = [await _discard(target, n, deadline) for n in range(101, 105)]
            await asyncio.sleep(0)
            gc.collect()
            assert slot.inflight == 1
            assert [c["samples"] for c in factory.models[0].calls] == [100]
            retained = sum(ref() is not None for ref in refs)

            # Reuse a returned place while the original inference is still blocked.
            pending = []
            expected = [100, 105]
            if lane == "shared":
                # A new command must pass the earlier AMBIENT waiter.
                pending.append(_enqueue(runtime.ambient, np.zeros(106, np.float32)))
                expected.append(106)
            pending.append(_enqueue(target, np.zeros(105, np.float32)))
            await asyncio.sleep(0)
            assert all(not task.done() for task in pending)
            release.set()
            await asyncio.gather(*pending)
        assert slot.inflight == 0
        assert [c["samples"] for c in factory.models[0].calls] == expected
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert retained == 0
    finally:
        release.set()
        runtime.close()
