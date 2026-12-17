"""LP5-G. Synthetic procfs and subprocess doubles only, no device access."""

import asyncio
from copy import deepcopy
import io
import json
from types import SimpleNamespace

import pytest

from experiment import Invalid
import journey_gauge as g

S = 1_000_000_000
SAFE = b"4096, 29, 76\n"
BUSY = b"1350,100,78\r\n"
MEM = b"MemTotal:    8388608 kB\nMemAvailable:    4194304 kB\n"


def _rows():
    pre = dict(
        phase="pre",
        at_ns=0,
        elapsed_ns=S,
        free_mib=4096,
        busy_pct=29,
        temp_c=76,
        mem_available_mib=4096,
    )
    during = dict(
        pre, phase="during", at_ns=11 * S, free_mib=1350, busy_pct=100, temp_c=78
    )
    return [pre, during, dict(during, phase="post", at_ns=12 * S)]


def test_exact_endpoints_cadence_and_replay_are_pure():
    rows = _rows()
    assert g.validate(rows) is None
    assert g.validate([rows[0], rows[-1]]) is None
    # Loading may occupy the loop. The next deadline still counts from pre.
    rows[1].update(at_ns=15 * S, elapsed_ns=4 * S)
    rows.insert(2, dict(rows[1], at_ns=21 * S))
    rows[3].update(at_ns=25 * S)
    before = deepcopy(rows)
    assert g.validate(rows) is None and rows == before
    g.validate(json.loads(json.dumps(rows)))
    for i, when in ((1, 15 * S + 1), (2, 21 * S - 1), (3, 25 * S - 1), (3, 35 * S + 1)):
        bad = deepcopy(rows)
        bad[i]["at_ns"] = when
        with pytest.raises(Invalid):
            g.validate(bad)
    with pytest.raises(Invalid):
        g.validate(rows[:1] + rows[2:])


@pytest.mark.parametrize(
    "i,changes",
    [
        (0, dict(free_mib=4095)),
        (0, dict(busy_pct=30)),
        (0, dict(temp_c=77)),
        (0, dict(at_ns=1)),
        (0, dict(phase="during")),
        (0, dict(elapsed_ns=4 * S + 1)),
        (1, dict(free_mib=1349)),
        (1, dict(temp_c=79)),
        (1, dict(busy_pct=101)),
        (1, dict(busy_pct=-1)),
        (1, dict(temp_c=-1)),
        (1, dict(mem_available_mib=4095)),
        (1, dict(phase="post")),
        (1, dict(at_ns=11 * S - 1)),
        (1, dict(elapsed_ns=0)),
        (2, dict(free_mib=1349)),
        (2, dict(temp_c=79)),
        (2, dict(phase="during")),
        (2, dict(at_ns=25 * S + 1)),
        (2, dict(mem_available_mib=2**31)),
        (2, dict(free_mib=2**31)),
        (2, dict(message="private_canary")),
    ],
)
def test_no_threshold_or_shape_drift_on_replay(i, changes):
    rows = _rows()
    rows[i].update(changes)
    with pytest.raises(Invalid):
        g.validate(rows)


def test_types_cardinality_and_final_slot():
    rows = _rows()
    for bad in (None, [], rows[:1], tuple(rows), [None, rows[-1]], rows * 342):
        with pytest.raises(Invalid):
            g.validate(bad)
    for key in rows[0]:
        for value in (False, 1.0, float("nan"), None):
            with pytest.raises(Invalid):
                g.validate([dict(rows[0], **{key: value}), rows[2]])
        with pytest.raises(Invalid):
            g.validate([{k: v for k, v in rows[0].items() if k != key}, rows[2]])
    full = [rows[0]] + [dict(rows[1], at_ns=(1 + 10 * i) * S) for i in range(1, 1024)]
    full[-1]["phase"] = "post"
    g.validate(full)
    with pytest.raises(Invalid):
        g.validate(full + [full[-1]])


class Child:
    def __init__(self, raw, code=0, stall=None):
        self.returncode = None
        self.code = code
        self.stall = stall
        self.stdout = asyncio.StreamReader(limit=128)
        self.stdout.feed_data(raw)
        if stall != "read":
            self.stdout.feed_eof()
        self.kills = 0
        self.waited = False
        self.stopped = asyncio.Event()

    def kill(self):
        self.kills += 1
        self.returncode = -9
        self.stdout.feed_eof()
        self.stopped.set()

    async def wait(self):
        if self.stall == "wait":
            await self.stopped.wait()
        if self.returncode is None:
            self.returncode = self.code
        self.waited = True
        return self.returncode


def _fake(monkeypatch, *outcomes, mem=MEM):
    children = []
    calls = []
    launched = asyncio.Event()

    async def spawn(*args, **kwargs):
        calls.append((args, kwargs))
        result = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if isinstance(result, Exception):
            raise result
        child = Child(*result) if type(result) is tuple else Child(result)
        children.append(child)
        if len(children) >= 2:
            launched.set()
        return child

    monkeypatch.setattr(
        g, "_MEMINFO", SimpleNamespace(open=lambda mode: io.BytesIO(mem))
    )
    monkeypatch.setattr(g.asyncio, "create_subprocess_exec", spawn)
    return SimpleNamespace(calls=calls, children=children, launched=launched)


def test_normal_exit_preserves_original_live_list_and_closed_command(monkeypatch):
    mock = _fake(monkeypatch, SAFE, BUSY)
    monkeypatch.setenv("EXTERNAL_SECRET", "private_canary")

    async def run():
        async with g.watch() as readings:
            assert len(readings) == 1 and readings[0]["phase"] == "pre"
        return readings

    result = asyncio.run(run())
    assert [r["phase"] for r in result] == ["pre", "post"]
    assert result[1]["busy_pct"] == 100 and result[1]["free_mib"] == 1350
    assert result[1]["mem_available_mib"] == 4096
    assert all(p.waited and not p.kills for p in mock.children)
    args, kw = mock.calls[0]
    assert args == (
        "nvidia-smi",
        "--id=0",
        "--query-gpu=memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    )
    assert kw["stdin"] == kw["stderr"] == asyncio.subprocess.DEVNULL
    assert kw["stdout"] == asyncio.subprocess.PIPE and kw["limit"] == 128
    assert kw["env"] == {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    assert "private_canary" not in json.dumps(result)
    g.validate(result)


def test_periodic_probe_finishes_before_post(monkeypatch):
    mock = _fake(monkeypatch, SAFE, BUSY)
    monkeypatch.setattr(g, "_PERIOD", 10_000_000)

    async def run():
        async with asyncio.timeout(2):
            async with g.watch() as samples:
                await mock.launched.wait()
            assert samples[1]["phase"] == "during" and samples[-1]["phase"] == "post"
            assert len(samples) == len(mock.calls)
            assert all(p.waited and not p.kills for p in mock.children)
            g.validate(samples)

    asyncio.run(run())


@pytest.mark.parametrize(
    "mem",
    [
        b"MemFree: 8388608 kB\n",
        MEM * 2,
        MEM.replace(b"kB", b"MB"),
        MEM.replace(b"4194304", b"4194303"),
        MEM.replace(b"4194304", b"-1"),
        MEM + b"x" * 65536,
    ],
)
def test_memory_rejected_before_spawning_or_entering(monkeypatch, mem):
    mock = _fake(monkeypatch, SAFE, mem=mem)

    async def run():
        with pytest.raises(Invalid):
            async with g.watch():
                pytest.fail("unsafe preflight")
        assert not mock.calls

    asyncio.run(run())


@pytest.mark.parametrize(
    "failed",
    [
        b"4096, 30, 76\n",
        b"4096, 29, 77\n",
        b"4095,0,0\n",
        b"4096,N/A,36\n",
        b"",
        SAFE * 2,
        SAFE + b"private_canary",
        b"4096.0,1,1\n",
        b"-4096,1,1\n",
        b"x" * 8192,
        (SAFE, 1),
        (SAFE, -9),
        OSError("private_canary"),
    ],
)
def test_only_one_valid_gpu_row_and_zero_exit(monkeypatch, failed, capsys):
    mock = _fake(monkeypatch, failed)

    async def run():
        with pytest.raises(Invalid) as error:
            async with g.watch():
                pytest.fail("unsafe preflight")
        assert "private_canary" not in str(error.value)
        assert all(p.waited for p in mock.children)
        if failed == b"x" * 8192:
            assert mock.children[0].kills == 1 and mock.children[0].stdout.at_eof()

    asyncio.run(run())
    assert not any(capsys.readouterr())


def test_live_subprocess_is_reaped_on_external_cancel_before_body(monkeypatch):
    # The executable here is a harmless sleeper, never nvidia-smi. Also
    # exercise the real asyncio transport, signal and wait on this platform.
    launched = asyncio.Event()
    spawn = asyncio.create_subprocess_exec
    children = []

    async def sleeper(*_, **kwargs):
        children.append(await spawn("sleep", "15", **kwargs))
        launched.set()
        return children[0]

    monkeypatch.setattr(g, "_available", lambda: 4096)
    monkeypatch.setattr(g.asyncio, "create_subprocess_exec", sleeper)

    async def start():
        async with g.watch():
            pytest.fail("no complete reading")

    async def run():
        task = asyncio.create_task(start())
        try:
            async with asyncio.timeout(3):
                await launched.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert children[0].returncode < 0
        finally:
            for child in children:
                if child.returncode is None:
                    child.kill()
                    await child.wait()

    asyncio.run(run())


def test_inflight_danger_not_discarded_when_body_exits(monkeypatch):
    entered, finish = asyncio.Event(), asyncio.Event()
    n = 0

    async def reading():
        nonlocal n
        n += 1
        if n == 2:
            entered.set()
            await finish.wait()
            return (1, 0, 0)
        return (4096, 0, 50)

    monkeypatch.setattr(g, "_available", lambda: 4096)
    monkeypatch.setattr(g, "_gpu", reading)
    monkeypatch.setattr(g, "_PERIOD", 5_000_000)

    async def run():
        async with asyncio.timeout(2):
            with pytest.raises(Invalid, match="fj_gauge_budget"):
                async with g.watch():
                    await entered.wait()
                    finish.set()
        assert n == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    "failed",
    [
        b"1349,100,78",
        b"1350,100,79",
        b"1350,101,77",
        b"malformed",
        (SAFE, 11),
        OSError("private_canary"),
        (b"", 0, "read"),
        (SAFE, 0, "wait"),
    ],
)
def test_probe_failure_cancels_all_four_clients_and_reaps_the_query(
    monkeypatch, failed
):
    mock = _fake(monkeypatch, SAFE, failed)
    monkeypatch.setattr(g, "_PERIOD", 10_000_000)
    monkeypatch.setattr(g, "_TIMEOUT", 100_000_000)
    stopped = set()

    async def client(i):
        try:
            await asyncio.Future()
        finally:
            stopped.add(i)

    async def run():
        async with asyncio.timeout(2):
            with pytest.raises(Invalid) as error:
                async with g.watch() as samples:
                    async with asyncio.TaskGroup() as clients:
                        for i in range(4):
                            clients.create_task(client(i))
            assert "private_canary" not in str(error.value)
            assert [r["phase"] for r in samples] == ["pre"]
            assert stopped == set(range(4))
            assert len(mock.calls) == 2 and all(p.waited for p in mock.children)
            if type(failed) is tuple and len(failed) == 3:
                assert mock.children[-1].kills == 1

    asyncio.run(run())


def test_monitor_failure_survives_cancellation_swallowed_by_body(monkeypatch):
    _fake(monkeypatch, SAFE, b"1, 0, 0")
    monkeypatch.setattr(g, "_PERIOD", 5_000_000)

    async def run():
        cancelled = False
        async with asyncio.timeout(2):
            with pytest.raises(Invalid, match="fj_gauge_budget"):
                async with g.watch():
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        cancelled = True
            assert cancelled

    asyncio.run(run())


def test_external_cancellation_during_probe_leaves_no_child(monkeypatch):
    mock = _fake(monkeypatch, SAFE, (b"", 0, "read"))
    monkeypatch.setattr(g, "_PERIOD", 5_000_000)

    async def work():
        async with g.watch():
            await asyncio.Future()

    async def run():
        task = asyncio.create_task(work())
        async with asyncio.timeout(2):
            await mock.launched.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(mock.children) == 2
            assert mock.children[-1].kills == 1 and mock.children[-1].waited

    asyncio.run(run())


def test_runner_error_is_not_disguised_as_a_measurement_fault(monkeypatch):
    mock = _fake(monkeypatch, SAFE)
    body = RuntimeError("command failed")

    async def run():
        with pytest.raises(RuntimeError) as failure:
            async with g.watch():
                raise body
        assert failure.value is body and len(mock.calls) == 1

    asyncio.run(run())


def test_post_danger_invalidates_run(monkeypatch):
    mock = _fake(monkeypatch, SAFE, b"1350,90,79")
    monkeypatch.setattr(g, "_PERIOD", 10_000_000)

    async def run():
        with pytest.raises(Invalid, match="fj_gauge_budget"):
            async with g.watch():
                pass
        assert len(mock.calls) == 2

    asyncio.run(run())


def test_host_memory_loss_alone_stops_ongoing_work(monkeypatch):
    mock = _fake(monkeypatch, SAFE)
    ram = iter((4096, 4095))
    monkeypatch.setattr(g, "_available", lambda: next(ram))
    monkeypatch.setattr(g, "_PERIOD", 5_000_000)

    async def run():
        with pytest.raises(Invalid, match="fj_gauge_budget"):
            async with asyncio.timeout(2):
                async with g.watch():
                    await asyncio.Future()
        assert len(mock.calls) == 1

    asyncio.run(run())


@pytest.mark.parametrize("limit", ["late", "long", "capacity"])
def test_incomplete_coverage_cannot_be_published(monkeypatch, limit):
    mock = _fake(monkeypatch, SAFE)
    if limit == "capacity":
        monkeypatch.setattr(g, "_MAX", 2)
        monkeypatch.setattr(g, "_PERIOD", 5_000_000)
    else:
        # No actual sleep. Simulate a long load or an unresponsive query.
        values = iter(
            (0, S, 15 * S + 1, 15 * S + 2)
            if limit == "late"
            else (0, S, 2 * S, 6 * S + 1)
        )
        monkeypatch.setattr(g, "_now", lambda: next(values))

    async def run():
        with pytest.raises(Invalid, match="fj_gauge_(time|count)"):
            async with asyncio.timeout(2):
                async with g.watch():
                    if limit == "capacity":
                        await asyncio.Future()
        assert len(mock.calls) == (2 if limit == "long" else 1)

    asyncio.run(run())


def test_mutating_the_return_list_cannot_rewrite_accepted_evidence(monkeypatch):
    _fake(monkeypatch, SAFE)

    async def run():
        with pytest.raises(Invalid, match="fj_gauge_changed"):
            async with g.watch() as samples:
                samples[0]["busy_pct"] = 1

    asyncio.run(run())
