"""ML788. Exercise real CPU Whisper routing with only synthetic models."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nexa_ml import runtime, slot, whisper_slot

import slot_routes as bench


def test_real_caller_cancel_and_pressure_census_on_selected_worker(monkeypatch, capsys):
    probes = []
    request = bench._request

    def observe(target, audio, token, exhausted, entry=None):
        if entry is not None:
            probes.append((token, isinstance(target, whisper_slot.WhisperSlot)))
        return request(target, audio, token, exhausted, entry)

    monkeypatch.setattr(bench, "_request", observe)
    assert bench.main([]) == 0
    assert probes == [(bench.IMMEDIATE, True)] * 9
    out, err = capsys.readouterr()
    assert not err and "/" not in out
    result = json.loads(out)
    assert result["source"] == {
        name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for name, module in [
            ("slot", slot),
            ("runtime", runtime),
            ("whisper_slot", whisper_slot),
        ]
    }
    for route in ("shared_ambient", "shared_command", "dedicated_command"):
        shared = route != "dedicated_command"
        for mode in ("control", "turn", "burst"):
            row = result[route][mode]
            attempts = 0 if mode == "control" else 128
            assert row["active_cancelled"] == int(mode != "control")
            assert row["cancelled"] + row["rejected"] == attempts
            if mode == "burst":
                # An active AMBIENT uses no COMMAND ticket. Two valid COMMAND
                # callers are already waiting in all three routes.
                assert row["cancelled"] == (6 if route == "shared_ambient" else 5)
            else:
                assert row["rejected"] == 0
            assert row["command_fifo"] == row["ambient_fifo"] == 1
            assert row["executed_cancelled_waiters"] == 0
            assert row["later_completed"] == 1
            assert row["ambient_completed_while_blocked"] == (0 if shared else 2)
            assert row["closed_models"] == (1 if shared else 2)
            assert row["after_close"] == {"n": 0, "bytes": 0}
            assert row["active_after_close"] == 0
            held = row["held"]
            assert 0 <= held["n"] <= row["cancelled"]
            assert held["bytes"] == held["n"] * 65536
            assert (
                1
                <= row["native_at_probe"]
                <= row["native_at_schedule"]
                <= row["native_peak"]
                <= 8
            )
            if shared:
                assert row["command_before_ambient"] == 1
                assert (
                    row["native_peak"]
                    == row["native_at_probe"]
                    == row["native_blocked"]
                    == 1
                )
                assert row["immediate_admitted"] == 1 and held["n"] == 0
            else:
                assert row["command_before_ambient"] is None
                assert row["native_blocked"] == 4 + row["immediate_admitted"]
                if mode == "burst":
                    # The old worker may not release capacity until another turn.
                    assert row["native_peak"] == 8
                    assert row["immediate_admitted"] == int(row["native_at_probe"] < 8)
                else:
                    assert row["immediate_admitted"] == 1


@pytest.mark.parametrize("released", [False, True])
def test_probe_sees_release_between_scheduling_and_entry(released):
    async def run():
        lane = SimpleNamespace(inflight=8)
        release = asyncio.Event()

        async def transcribe(audio, options):
            if not released:
                assert lane.inflight == 8
                raise slot.ResourceExhaustedError
            assert lane.inflight == 7
            lane.inflight += 1
            await release.wait()
            return SimpleNamespace(text=str(bench.IMMEDIATE))

        target = SimpleNamespace(
            slot=lane, options=lambda **kw: None, transcribe=transcribe
        )

        def send(token, entry):
            assert token == bench.IMMEDIATE
            if released:
                asyncio.get_running_loop().call_soon(setattr, lane, "inflight", 7)
            return asyncio.create_task(
                bench._request(target, None, token, slot.ResourceExhaustedError, entry)
            )

        result = await bench._withdraw(send, "control", lane)
        assert lane.inflight == 8
        release.set()
        if released:
            assert await result[0]
        else:
            assert result[0] is None
        assert result[-2:] == (8, 7 if released else 8)

    asyncio.run(run())


@pytest.mark.parametrize(
    "samples, readings, reply",
    [
        # A bad first or second peak sample can be hidden by max().
        ((True, 1, 1), [1], False),
        ((1, 0, 1), [1], False),
        ((2, 1.0, 1), [1], False),
        ((1, 9, 1), [1], False),
        # Isolate the scheduling and entry samples from a valid peak.
        ((1, 1, 1), [], False),
        ((1, 1, 1), [1, 1], False),
        ((1, 1, 1), [True], False),
        ((1, 1, True), [1], False),
        ((1, 1, 1.0), [1], False),
        ((1, 1, 1), [1.0], False),
        ((1, 1, 1), [0], False),
        ((1, 1, 1), [2], False),
        ((8, 8, 9), [8], False),
        # A completed probe must be an explicit rejection.
        ((8, 8, 8), [8], None),
        ((8, 8, 8), [8], 0),
        ((8, 8, 8), [8], True),
    ],
)
def test_faulty_probe_cannot_look_like_rejection(monkeypatch, samples, readings, reply):
    counts = iter(samples)

    class Lane:
        @property
        def inflight(self):
            return next(counts)

    async def run():
        def send(token, entry=None):
            task = asyncio.get_running_loop().create_future()
            if entry is None:
                task.set_result(False)
            else:
                entry.extend(readings)
                task.set_result(reply)
            return task

        with pytest.raises(ValueError, match="incomplete measurement"):
            await bench._withdraw(send, "turn", Lane())

    monkeypatch.setattr(bench, "ATTEMPTS", 1)
    asyncio.run(run())


def test_entry_read_error_is_not_a_transcription_rejection():
    class Broken:
        @property
        def inflight(self):
            raise slot.ResourceExhaustedError("read failed")

    entry = []
    target = SimpleNamespace(slot=Broken(), options=lambda **kw: None)
    with pytest.raises(slot.ResourceExhaustedError, match="read failed"):
        asyncio.run(
            bench._request(
                target, None, bench.IMMEDIATE, slot.ResourceExhaustedError, entry
            )
        )
    assert entry == []


@pytest.mark.parametrize(
    "route, bad",
    [("shared_command", value) for value in (-1, 0, True, 1.0, 2, 9)]
    + [("dedicated_command", value) for value in (4, 5.0, 6)],
)
def test_control_rejects_corrupt_blocked_measurement(monkeypatch, route, bad):
    # Inject exactly one bad sample before the native call is released.
    live = bench._live
    observed = []

    def arm(refs):
        if not observed:
            observed.append("held")
        return live(refs)

    class Fault(slot.ModelSlot):
        @property
        def inflight(self):
            if observed == ["held"]:
                observed.append("read")
                return bad
            return super().inflight

    monkeypatch.setattr(runtime, "ModelSlot", Fault)
    monkeypatch.setattr(bench, "_live", arm)
    with pytest.raises(ValueError, match="incomplete measurement"):
        asyncio.run(bench._case(runtime, slot, route, "control"))
    assert observed == ["held", "read"]


@pytest.mark.parametrize("stuck", [True, False])
def test_close_after_timeout_or_caller_cancel(monkeypatch, stuck):
    async def run():
        reached = []
        loading, closing, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def load():
            loading.set()
            await asyncio.Event().wait()

        async def wait():
            closing.set()
            try:
                await closed.wait()
            except asyncio.CancelledError:
                reached.append("close timeout")
                raise
            reached.append("closed")

        lane = SimpleNamespace(slot=SimpleNamespace(load=load))
        worker = SimpleNamespace(
            command=lane,
            ambient=SimpleNamespace(template=lane),
            close=lambda: reached.append("close"),
        )
        model = SimpleNamespace(closed=SimpleNamespace(wait=wait))
        monkeypatch.setattr(bench, "_runtime", lambda *_: (worker, [model]))
        if stuck:
            monkeypatch.setattr(bench, "CLOSE_LIMIT", 0)

        async def attempt():
            async with asyncio.timeout(0 if stuck else None):
                await bench._case(runtime, slot, "shared_command", "control")

        task = asyncio.create_task(attempt())
        try:
            await asyncio.wait_for(loading.wait(), 1)
            if not stuck:
                assert task.cancel()
                await asyncio.wait_for(closing.wait(), 1)
                assert not task.done()
                closed.set()
            # A watchdog failure must not count as the deadline under test.
            done, _ = await asyncio.wait({task}, timeout=1)
            assert done == {task}
            with pytest.raises(TimeoutError if stuck else asyncio.CancelledError):
                task.result()
            assert reached == ["close", "close timeout" if stuck else "closed"]
        finally:
            closed.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_shielded_waiter_reaches_model_even_if_caller_cancelled(monkeypatch):
    original = bench._request
    orphan = []

    async def shield_first(target, audio, token, exhausted, entry=None):
        call = original(target, audio, token, exhausted, entry)
        if token == bench.FIRST_WAITER:
            orphan.append(asyncio.create_task(call))
            return await asyncio.shield(orphan[0])
        return await call

    async def run():
        async with asyncio.timeout(bench.LIMIT):
            row = await bench._case(runtime, slot, "shared_ambient", "turn")
            assert await orphan[0]
            return row

    monkeypatch.setattr(bench, "_request", shield_first)
    row = asyncio.run(run())
    assert row["held"]["n"] == row["executed_cancelled_waiters"] == 1
    assert row["after_close"]["n"] == 0


@pytest.mark.parametrize(
    "calls,fifo,priority",
    [
        ([0, 3, 4, 1, 2], 1, 1),
        ([0, 4, 3, 1, 2], 0, 1),
        ([0, 3, 1, 4, 2], 1, 0),
    ],
)
def test_priority_and_fifo_have_separate_oracles(calls, fifo, priority):
    observed = bench._order(calls, [3, 4], set(), True)
    assert observed["command_fifo"] == fifo
    assert observed["command_before_ambient"] == priority


@pytest.mark.parametrize(
    "calls", [[0, 1, 2, 3], [0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 9]]
)
def test_missing_duplicate_or_rejected_call_invalidates_run(calls):
    with pytest.raises(ValueError, match="incomplete measurement"):
        bench._order(calls, [3, 4], {7}, True)


def test_mismatched_reply_cannot_escape_as_partial_results(monkeypatch, capsys):
    original = bench._Model.transcribe

    def altered(model, audio, **options):
        segments, info = original(model, audio, **options)
        segment = next(segments)
        if segment.text == str(bench.LATER):
            segment.text = "synthetic-private"
        return iter([segment]), info

    monkeypatch.setattr(bench._Model, "transcribe", altered)
    assert bench.main([]) == 2
    assert capsys.readouterr() == ('{"ok":false}\n', "")
