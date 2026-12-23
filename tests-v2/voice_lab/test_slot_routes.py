"""ML788. Exercise real CPU Whisper routing with only synthetic models."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nexa_ml import runtime, slot, whisper_slot

import slot_routes as bench


def test_real_caller_cancel_and_pressure_census_on_selected_worker(capsys):
    assert bench.main([]) == 0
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


def test_probe_sees_release_between_scheduling_and_entry():
    async def run():
        lane = SimpleNamespace(inflight=8)
        release = asyncio.Event()

        async def transcribe(audio, options):
            assert lane.inflight == 7
            lane.inflight += 1
            await release.wait()
            return SimpleNamespace(text=str(bench.IMMEDIATE))

        target = SimpleNamespace(
            slot=lane, options=lambda **kw: None, transcribe=transcribe
        )

        def send(token, entry):
            assert token == bench.IMMEDIATE
            asyncio.get_running_loop().call_soon(setattr, lane, "inflight", 7)
            return asyncio.create_task(
                bench._request(target, None, token, slot.ResourceExhaustedError, entry)
            )

        result = await bench._withdraw(send, "control", lane)
        assert lane.inflight == 8
        release.set()
        assert await result[0]
        assert result[-2:] == (8, 7)

    asyncio.run(run())


def test_stuck_close_has_a_separate_deadline_after_outer_expiry(monkeypatch):
    reached = []

    async def load():
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            reached.append("outer")
            raise

    async def wait():
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            reached.append("inner")
            raise
        pytest.fail("cleanup ran beyond its own deadline")

    lane = SimpleNamespace(slot=SimpleNamespace(load=load))
    worker = SimpleNamespace(
        command=lane,
        ambient=SimpleNamespace(template=lane),
        close=lambda: reached.append("close"),
    )
    model = SimpleNamespace(closed=SimpleNamespace(wait=wait))
    monkeypatch.setattr(bench, "_runtime", lambda *_: (worker, [model]))
    monkeypatch.setattr(bench, "CLOSE_LIMIT", 0)

    async def run():
        async with asyncio.timeout(0):
            await bench._case(runtime, slot, "shared_command", "control")

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert reached == ["outer", "close", "inner"]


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
