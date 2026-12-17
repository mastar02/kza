"""LP5-G. One live resource guard around the shared synthetic CUDA worker.

Times are monotonic nanoseconds relative to the start of pre. Probe starts
are scheduled from the end of pre, without accumulating measurement time.
Post can replace a final pending tick within the same four-second allowance.
"""

import asyncio
from builtins import BaseExceptionGroup
from contextlib import asynccontextmanager
from pathlib import Path
import re
import time

from experiment import Invalid, require

_SECOND = 1_000_000_000
_PERIOD = 10 * _SECOND
_GRACE = 4 * _SECOND
_TIMEOUT = 4 * _SECOND
_MAX = 1024
_PIPE_LIMIT = 128
_MEMINFO = Path("/proc/meminfo")
_FIELDS = {
    "phase",
    "at_ns",
    "elapsed_ns",
    "free_mib",
    "busy_pct",
    "temp_c",
    "mem_available_mib",
}


def _check(row, phase, index, anchor, previous):
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and type(row["phase"]) is str
        and row["phase"] == phase
        and all(type(row[k]) is int for k in _FIELDS - {"phase"}),
        "fj_gauge_shape",
    )
    at, duration = row["at_ns"], row["elapsed_ns"]
    due = anchor + index * _PERIOD
    require(
        0 < duration <= _TIMEOUT
        and at >= previous
        and (at == 0 if phase == "pre" else at <= due + _GRACE)
        and (phase != "during" or at >= due),
        "fj_gauge_time",
    )
    pre = phase == "pre"
    require(
        4096 <= row["mem_available_mib"] < 2**31
        and (4096 if pre else 1350) <= row["free_mib"] < 2**31
        and 0 <= row["busy_pct"] < (30 if pre else 101)
        and 0 <= row["temp_c"] < (77 if pre else 79),
        "fj_gauge_budget",
    )
    return at + duration


def validate(samples):
    """Replay all budget and coverage checks without invoking a system tool."""
    require(type(samples) is list and 2 <= len(samples) <= _MAX, "fj_gauge_count")
    anchor = previous = _check(samples[0], "pre", 0, 0, 0)
    for i in range(1, len(samples)):
        phase = "post" if i == len(samples) - 1 else "during"
        previous = _check(samples[i], phase, i, anchor, previous)


def _available():
    with _MEMINFO.open("rb") as handle:
        raw = handle.read(65537)
    require(len(raw) <= 65536, "fj_gauge_memory")
    lines = [line for line in raw.splitlines() if line.startswith(b"MemAvailable:")]
    require(len(lines) == 1, "fj_gauge_memory")
    match = re.fullmatch(rb"MemAvailable:[ \t]+([0-9]{1,13})[ \t]+kB[ \t]*", lines[0])
    require(match is not None, "fj_gauge_memory")
    return int(match[1]) // 1024


async def _reap(child):
    # Only the process we created. A full pipe may keep wait() blocked until
    # its remaining bytes have been drained, even after a successful kill.
    if child.returncode is None:
        try:
            child.kill()
        except ProcessLookupError:
            pass
    async with asyncio.timeout(2):
        while await child.stdout.read(65536):
            pass
        await child.wait()


async def _gpu():
    child = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "--id=0",
        "--query-gpu=memory.free,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=_PIPE_LIMIT,
    )
    reaped = False
    try:
        try:
            await child.stdout.readexactly(_PIPE_LIMIT + 1)
        except asyncio.IncompleteReadError as end:
            raw = end.partial
        else:
            raise Invalid("fj_gauge_output")
        rc = await child.wait()
        reaped = True
        match = re.fullmatch(
            rb"([0-9]{1,10}), *([0-9]{1,3}), *([0-9]{1,3})(?:\r?\n)?", raw
        )
        require(type(rc) is int and rc == 0 and match is not None, "fj_gauge_output")
        return tuple(map(int, match.groups()))
    finally:
        if not reaped:
            await _reap(child)


def _now():
    try:
        t = time.monotonic_ns()
    except Exception:
        raise Invalid("fj_gauge_time") from None
    require(type(t) is int and t >= 0, "fj_gauge_time")
    return t


async def _record(rows, phase, origin):
    start = origin if phase == "pre" else _now()
    index = len(rows)
    require(index < _MAX - int(phase == "during"), "fj_gauge_count")
    anchor = rows[0]["elapsed_ns"] if rows else 0
    previous = rows[-1]["at_ns"] + rows[-1]["elapsed_ns"] if rows else 0
    require(start - origin <= anchor + index * _PERIOD + _GRACE, "fj_gauge_time")
    try:
        async with asyncio.timeout(_TIMEOUT / _SECOND):
            ram = await asyncio.to_thread(_available)
            require(type(ram) is int and 4096 <= ram < 2**31, "fj_gauge_budget")
            free, busy, temp = await _gpu()
    except Invalid:
        raise
    except Exception:
        raise Invalid("fj_gauge_unavailable") from None
    row = dict(
        phase=phase,
        at_ns=start - origin,
        elapsed_ns=_now() - start,
        free_mib=free,
        busy_pct=busy,
        temp_c=temp,
        mem_available_mib=ram,
    )
    _check(row, phase, index, anchor, previous)
    rows.append(row)


async def _poll(rows, samples, origin, stop):
    try:
        base = origin + rows[0]["elapsed_ns"]
        while not stop.is_set():
            left = base + len(rows) * _PERIOD - _now()
            if left > 0:
                try:
                    async with asyncio.timeout(left / _SECOND):
                        await stop.wait()
                except TimeoutError:
                    pass
                continue
            await _record(rows, "during", origin)
            samples.append(rows[-1].copy())
    except asyncio.CancelledError:
        if stop.is_set():
            raise
        raise Invalid("fj_gauge_interrupted") from None


@asynccontextmanager
async def watch():
    """Cover the whole run. Invalid polls immediately cancel the caller.

    TaskGroup also propagates a failed probe if the body catches cancellation.
    On an ordinary exit, finish any in-flight probe before sampling post.
    """
    rows = []
    origin = _now()
    await _record(rows, "pre", origin)
    # The consumer's list cannot postpone a deadline or rewrite a reading.
    samples = [rows[0].copy()]
    stop = asyncio.Event()
    try:
        async with asyncio.TaskGroup() as jobs:
            guard = jobs.create_task(_poll(rows, samples, origin, stop))
            try:
                yield samples
            finally:
                stop.set()
    except BaseExceptionGroup as errors:
        if not guard.cancelled() and guard.exception() is not None:
            error = guard.exception()
            if type(error) is Invalid:
                raise error from None
            raise Invalid("fj_gauge_interrupted") from None
        if len(errors.exceptions) == 1:
            # Preserve a failure of the runner, including its original type.
            raise errors.exceptions[0] from None
        raise
    require(not guard.cancelled(), "fj_gauge_interrupted")
    await _record(rows, "post", origin)
    samples.append(rows[-1].copy())
    validate(samples)
    require(rows == samples, "fj_gauge_changed")
