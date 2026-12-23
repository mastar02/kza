"""A stop during the last load or at its READY transition, with two RPCs already in the listener."""

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import GATE_TIMEOUT_S

from nexa_ml import server
from nexa_ml.config import MlConfig
from nexa_ml.notify import SdNotifier
from nexa_ml.pb import common_pb2, ml_pb2
from nexa_ml.runtime import HealthLevel, MlRuntime
from nexa_ml.slot import SlotState


@pytest.mark.parametrize("lane", ["speaker", "embed"])
@pytest.mark.parametrize("close_first", [False, True], ids=["cancel-first", "close-first"])
@pytest.mark.parametrize("pending", [True, False], ids=["loading", "ready-tie"])
def test_last_load_stop_with_caller_and_deadline_cancellation(fakes, monkeypatch, lane, close_first, pending):
    # The listener is published before READY. The last loader and the earlier
    # model's first inference hold separate gates until the test releases them.
    last = "speaker" if lane == "embed" else "embed"
    finish_load, finish_call = threading.Event(), threading.Event()
    loading, running, queued = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stop, drained, last_drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
    notices, calls, drops, workers, ready = [], [], [], [], []
    requests, timers, closing_counts = [], [], []

    class Model:
        def __init__(self, name):
            self.name = name
            workers.append(threading.current_thread())
            if name == last:
                loop.call_soon_threadsafe(loading.set)
                assert finish_load.wait(3 * GATE_TIMEOUT_S)

        def _hold(self, infer, *args, **kwargs):
            workers.append(threading.current_thread())
            calls.append("started")
            loop.call_soon_threadsafe(running.set)
            assert finish_call.wait(3 * GATE_TIMEOUT_S)
            result = infer(*args, **kwargs)
            calls.append("returned")
            return result

        def embed(self, audio):
            return self._hold(fakes.ecapa.embed, audio)

        def encode(self, texts, **kwargs):
            return self._hold(fakes.embedder.encode, texts, **kwargs)

        def close(self):
            workers.append(threading.current_thread())
            drops.append(self.name)
            if self.name == lane:
                calls.append("dropped")

    class Notifier(SdNotifier):
        def notify(self, *states):
            notices.append(states[0])
            return True

    async def withdraw(grace):
        notices.append("withdraw")
        if finish_call.is_set():  # Cleanup after a failed assertion already cancelled the requests.
            return
        # Queue both cancellation sources in the same turn, in opposite
        # orders on the running call and the one waiting for native capacity.
        for i, (task, timer) in enumerate(zip(requests, timers, strict=True)):
            if i == 0:
                loop.call_soon(task.cancel)
            timer.reschedule(loop.time())
            if i == 1:
                loop.call_soon(task.cancel)
        if not close_first:
            await asyncio.sleep(0)

    async def bind(runtime, path):
        return SimpleNamespace(stop=withdraw)

    cfg = MlConfig(max_pending=2)
    loaders = replace(
        fakes.loaders(cfg.ambient_stt_workers), speaker=lambda: Model("speaker"), embed=lambda: Model("embed")
    )
    runtime = MlRuntime(cfg, loaders)
    service = server.MlServicer(runtime)
    target, final = getattr(runtime, lane).slot, getattr(runtime, last).slot

    def last_changed():
        if final.state is SlotState.READY:
            ready.append(runtime.aggregate()[0])
            stop.set()
        if final.state is SlotState.UNAVAILABLE and not final.inflight:
            last_drained.set()

    def target_changed():
        if target.state is SlotState.UNAVAILABLE:
            closing_counts.append(target.inflight)
            if not target.inflight:
                drained.set()

    async def call():
        async with asyncio.timeout(None) as deadline:
            timers.append(deadline)
            if len(timers) == 2:
                queued.set()
            if lane == "embed":
                await service.EmbedText(ml_pb2.EmbedTextRequest(texts=["synthetic"]), None)
            else:
                req = ml_pb2.EmbedSpeakerRequest(pcm_f32le=bytes(8000 * 4), sample_rate=16000)
                await service.EmbedSpeaker(req, None)

    async def exercise():
        monkeypatch.setattr(loop, "add_signal_handler", lambda *_: None)
        monkeypatch.setattr(loop, "remove_signal_handler", lambda *_: False)
        monkeypatch.setattr(server, "start_server", bind)
        final.on_change = last_changed
        target.on_change = target_changed
        serving = asyncio.create_task(server.serve(runtime, Path("unused"), Notifier(env={}), stop))
        try:
            async with asyncio.timeout(GATE_TIMEOUT_S):
                await loading.wait()
                while any(
                    s.state is not SlotState.READY for s in runtime.snapshots() if s.slot_id != final.slot_id
                ):
                    await asyncio.sleep(0)
                assert (final.state, final.inflight) == (SlotState.LOADING, 1)
                requests.append(asyncio.create_task(call()))
                await running.wait()
                requests.append(asyncio.create_task(call()))
                await queued.wait()
                assert target.inflight == 2
                if pending:
                    stop.set()
                else:
                    finish_load.set()  # last_changed stops serve in the same turn as READY.
                # The watchdog must not manufacture shutdown by cancelling serve.
                done, _ = await asyncio.wait({serving, *requests}, timeout=GATE_TIMEOUT_S / 2)
                assert done == {serving, *requests}
                serving.result()
                assert final.inflight == int(pending)
                assert notices == ["STATUS=loading models", "STOPPING=1", "withdraw"]
                assert all(t.expired() for t in timers) and all(t.cancelled() for t in requests)
                assert closing_counts[0] == (2 if close_first else 1)
                health = await service.GetHealth(common_pb2.Empty(), None)
                assert "rpc_ok=0 rpc_errors=0 rpc_cancelled=2" in health.base.detail
                assert all(
                    s.state is SlotState.UNAVAILABLE and s.consecutive_failures == 0
                    for s in runtime.snapshots()
                )
                assert (target.inflight, calls) == (1, ["started"])
                finish_load.set()
                finish_call.set()
                await last_drained.wait()
                await drained.wait()
        finally:
            finish_call.set()
            finish_load.set()
            stop.set()
            for task in requests:
                task.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            await asyncio.wait_for(serving, GATE_TIMEOUT_S)

    with asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner:
        loop = runner.get_loop()
        runner.run(exercise())
    # CPU workers belong to the loop. Dedicated lanes shut down independently.
    for worker in set(workers):
        assert worker is not threading.current_thread()
        worker.join(GATE_TIMEOUT_S)
        assert not worker.is_alive()
    assert ready == ([] if pending else [HealthLevel.OK])
    assert calls == ["started", "returned", "dropped"]
    assert sorted(drops) == ["embed", "speaker"]
    assert final.inflight == target.inflight == 0
