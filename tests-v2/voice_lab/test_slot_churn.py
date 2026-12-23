"""ML771. Contract checks independent of which worker is on PYTHONPATH."""

import asyncio
import hashlib
import json
import threading
from pathlib import Path

import pytest
from nexa_ml import slot

import slot_churn as bench


def test_complete_run_on_selected_worker(capsys):
    assert bench.main([]) == 0
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert not output.err and "/" not in output.out
    assert (
        report["slot_sha256"]
        == hashlib.sha256(Path(slot.__file__).read_bytes()).hexdigest()
    )
    assert report["capacity"] == 8 and report["payload_bytes"] == 65536
    for kind in ("dedicated", "to_thread"):
        lane = report[kind]
        for name in ("control", "turn", "burst"):
            row = lane[name]
            attempts = 0 if name == "control" else 128
            assert row["admitted"] == row["cancelled"] == attempts - row["rejected"]
            assert 0 <= row["executed"] <= row["held"]["n"] <= row["admitted"]
            assert 0 <= row["post_join"]["n"] <= row["after"]["n"] <= row["held"]["n"]
            for stage in ("held", "after", "post_join"):
                assert row[stage]["bytes"] == row[stage]["n"] * 65536
            assert row["next_admitted"] == int(row["inflight_at_probe"] < 8)
            if row["next_admitted"]:
                assert row["next_ns"] > 0
            else:
                assert row["next_ns"] is None
            assert 4 + row["next_admitted"] <= row["inflight_blocked"] <= 8
            assert row["fifo"] in (0, 1) and row["recovery_ns"] > 0
        assert lane["control"]["inflight_at_probe"] == 4
        assert lane["control"]["next_admitted"] == 1
        assert lane["control"]["inflight_blocked"] == 5
        for path in ("slot", "control"):
            timing = lane["idle_ns"][path]
            assert timing["n"] == 512
            assert 0 < timing["p50"] <= timing["p95"] <= timing["p99"]


class _Delayed:
    """Deliberately holds cancelled inputs, runs them and reverses survivors."""

    def __init__(self):
        self.inflight = 0
        self.pending = []

    def submit(self, fn):
        if self.inflight == 8:
            raise slot.ResourceExhaustedError
        self.inflight += 1
        if self.inflight == 1:
            self.active = asyncio.create_task(asyncio.to_thread(fn, bench.MODEL))
            return self.active
        future = asyncio.get_running_loop().create_future()
        self.pending.append((fn, future))
        return future

    async def track(self, future):
        await self.active
        while self.pending:
            fn, result = self.pending.pop()
            value = fn(bench.MODEL)
            if not result.cancelled():
                result.set_result(value)
        self.inflight = 0
        return await future

    async def run(self, fn):
        return fn(bench.MODEL)


@pytest.mark.parametrize(
    "before,after", [(3, 5), (5, 5), (8, 8), (4, 6), (4.0, 5), (4, 5.0)]
)
def test_control_rejects_wrong_capacity_even_if_a_reply_is_correct(before, after):
    class Miscount(_Delayed):
        def submit(self, fn):
            if len(self.pending) == 3 and self.inflight < 8:
                # Restore the count so the bad pre-probe reading is isolated.
                self.inflight = 4
            job = super().submit(fn)
            if len(self.pending) == 3:
                self.inflight = before
            elif len(self.pending) == 4:
                self.inflight = after
            return job

    with pytest.raises(ValueError, match="incomplete measurement"):
        asyncio.run(bench._pressure(slot, Miscount(), "control"))


def test_control_rejects_missing_probe_even_with_four_then_five(monkeypatch):
    observations = []

    def lose_probe(api, lane, fn):
        observations.append(lane.inflight)
        lane.inflight += 1
        observations.append(lane.inflight)
        return None

    async def run():
        lane = _Delayed()
        with pytest.raises(ValueError, match="incomplete measurement"):
            await bench._pressure(slot, lane, "control")
        assert observations == [4, 5]
        assert await asyncio.wait_for(lane.active, 1) is True

    monkeypatch.setattr(bench, "_offer", lose_probe)
    asyncio.run(run())


def test_finished_cancelled_calls_and_lifo_are_measured_separately():
    row = asyncio.run(bench._pressure(slot, _Delayed(), "burst"))
    assert row["held"] == {"n": 4, "bytes": 262144}
    assert row["after"] == {"n": 0, "bytes": 0}
    assert row["cancelled"] == row["executed"] == 4
    assert row["rejected"] == 124 and row["fifo"] == 0
    assert row["next_admitted"] == 0 and row["next_ns"] is None


@pytest.mark.parametrize("retain", [False, True])
def test_cli_counts_survivors_only_after_default_pool_shutdown(
    monkeypatch, capsys, retain
):
    local = threading.local()
    pinned = []

    class Retaining(_Delayed):
        state = slot.SlotState.READY

        async def load(self):
            pass

        def close(self):
            pass

        def submit(self, fn):
            job = super().submit(fn)
            if self.inflight == 5:
                self.temporary = fn
            elif self.inflight == 6 and retain:
                pinned.append(fn)
            return job

        async def run(self, fn):
            # Keep a submitted call until the default worker exits. The final
            # burst is followed by no further writes to this thread-local.
            if hasattr(self, "temporary"):
                await asyncio.to_thread(setattr, local, "call", self.temporary)
                del self.temporary
            return await super().run(fn)

    original = slot.ModelSlot

    def factory(*args, **kwargs):
        if kwargs["executor_kind"] is slot.ExecutorKind.TO_THREAD:
            return Retaining()
        return original(*args, **kwargs)

    monkeypatch.setattr(slot, "ModelSlot", factory)
    monkeypatch.setattr(bench, "SAMPLES", 2)
    assert bench.main([]) == 0
    row = json.loads(capsys.readouterr().out)["to_thread"]["burst"]
    assert row["held"] == {"n": 4, "bytes": 262144}
    n = int(retain)
    assert row["after"] == {"n": 1 + n, "bytes": (1 + n) * 65536}
    assert row["post_join"] == {"n": n, "bytes": n * 65536}


def test_unconfirmed_cancellation_invalidates_the_run_and_opens_the_gate():
    class Gone(_Delayed):
        def submit(self, fn):
            job = super().submit(fn)
            if self.inflight == 5:
                job.set_result(None)
            return job

    async def run():
        lane = Gone()
        with pytest.raises(ValueError, match="incomplete measurement"):
            await bench._pressure(slot, lane, "burst")
        assert await asyncio.wait_for(lane.active, 1) is True

    asyncio.run(run())


def test_missing_reply_and_wrong_capacity_are_not_counted_as_pressure():
    class Broken(_Delayed):
        async def track(self, future):
            await super().track(future)
            return None

    with pytest.raises(ValueError, match="incomplete measurement"):
        asyncio.run(bench._pressure(slot, Broken(), "control"))

    class Reject:
        inflight = 4

        def submit(self, fn):
            raise slot.ResourceExhaustedError

    with pytest.raises(ValueError, match="incomplete measurement"):
        bench._offer(slot, Reject(), object())


def test_delayed_release_is_observed_without_inference_or_sleep():
    async def run():
        lane = _Delayed()
        lane.inflight = 1

        def release():
            lane.inflight = 0
            lane.on_change()

        asyncio.get_running_loop().call_soon(release)
        await asyncio.wait_for(bench._drain(lane), 1)
        assert lane.inflight == 0 and lane.on_change is None

    asyncio.run(run())


def test_nearest_rank_needs_complete_integer_samples():
    samples = list(range(512, 0, -1))
    assert bench._stats(samples) == {"n": 512, "p50": 256, "p95": 487, "p99": 507}
    for tail in ([], [0], [True], [1.0]):
        with pytest.raises(ValueError, match="incomplete measurement"):
            bench._stats(samples[:-1] + tail)


def test_no_partial_output_or_external_details(monkeypatch, capsys):
    async def incomplete(api, *, watches):
        raise TimeoutError("unpublishable")

    monkeypatch.setattr(bench, "report", incomplete)
    for args in ([], ["unpublishable"]):
        assert bench.main(args) == 2
        assert capsys.readouterr() == ('{"ok":false}\n', "")
