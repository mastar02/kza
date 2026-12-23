"""ML771. Synthetic slot pressure and dispatch cost on the imported worker."""

import asyncio
import gc
import hashlib
import json
import sys
import threading
import weakref
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from time import perf_counter_ns

LIMIT = 15
CAPACITY = 8
ATTEMPTS = 128
SIZE = 64 * 1024
WARM = 32
SAMPLES = 512
MODEL = object()
KINDS = ("dedicated", "to_thread")
MODES = ("control", "turn", "burst")


class _Payload(bytearray):
    """Weak-referenceable storage. Only a queued callable keeps it alive."""


def _require(ok):
    if not ok:
        raise ValueError("incomplete measurement")


async def _drain(slot):
    # A fast result can reach the caller before its release notification.
    if slot.inflight:
        drained = asyncio.Event()
        slot.on_change = lambda: drained.set() if slot.inflight == 0 else None
        try:
            await drained.wait()
        finally:
            slot.on_change = None
    _require(slot.inflight == 0)


@asynccontextmanager
async def _ready(api, kind):
    slot = api.ModelSlot(
        "churn",
        "synthetic",
        "cpu",
        lambda: MODEL,
        executor_kind=kind,
        max_pending=CAPACITY,
    )
    try:
        async with asyncio.timeout(LIMIT):
            await slot.load()
            await _drain(slot)
            _require(slot.state is api.SlotState.READY)
            yield slot
            await _drain(slot)
            _require(slot.state is api.SlotState.READY)
    finally:
        slot.on_change = None
        slot.close()


def _offer(api, slot, fn):
    _require(0 <= slot.inflight <= CAPACITY)
    full = slot.inflight == CAPACITY
    try:
        future = slot.submit(fn)
    except api.ResourceExhaustedError:
        _require(full)
        return None
    _require(not full and future is not None)
    return future


def _live(refs):
    gc.collect()
    n = sum(ref() is not None for ref in refs.values())
    return {"n": n, "bytes": n * SIZE}


def _ping(model):
    return model


async def _pressure(api, slot, mode, *, refs=None):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    executed, order = [], []
    if refs is None:
        refs = {}

    def hold(model):
        loop.call_soon_threadsafe(entered.set)
        return model is MODEL and release.wait(LIMIT)

    def valid(index, model):
        order.append(index)
        return index if model is MODEL else None

    def consume(index, data, model):
        executed.append(index if model is MODEL and len(data) == SIZE else -1)

    _require(mode in MODES)
    attempts = 0 if mode == "control" else ATTEMPTS
    try:
        active = slot.submit(hold)
        await entered.wait()
        survivors = [slot.submit(partial(valid, i)) for i in range(3)]
        for i in range(attempts):
            data = _Payload(SIZE)
            job = _offer(api, slot, partial(consume, i, data))
            if job is not None:
                refs[i] = weakref.ref(data)
                _require(job.cancel() and job.cancelled())
            del job, data
            if mode == "turn":
                await asyncio.sleep(0)

        # Probe before a deferred release can return capacity in the burst.
        at_probe = slot.inflight
        probe = _offer(api, slot, partial(valid, 3))
        for _ in range(2):
            await asyncio.sleep(0)
        held = _live(refs)
        _require(not executed and not order)
        blocked = slot.inflight
        _require(type(at_probe) is type(blocked) is int)
        _require(4 + int(probe is not None) <= blocked <= CAPACITY)
        if mode == "control":
            _require(at_probe == 4 and probe is not None and blocked == 5)
        start = perf_counter_ns()
    finally:
        release.set()

    next_ns = None
    if probe is not None:
        reply = await slot.track(probe)
        _require(type(reply) is int and reply == 3)
        next_ns = perf_counter_ns() - start
        _require(next_ns > 0)
    _require(await slot.track(active) is True)
    for i, survivor in enumerate(survivors):
        reply = await slot.track(survivor)
        _require(type(reply) is int and reply == i)
    await _drain(slot)
    start = perf_counter_ns()
    _require(await slot.run(_ping) is MODEL)
    recovery_ns = perf_counter_ns() - start
    await _drain(slot)
    expected = list(range(3 + int(probe is not None)))
    _require(sorted(order) == expected and recovery_ns > 0)
    _require(len(executed) == len(set(executed)) and set(executed) <= refs.keys())
    after = _live(refs)
    _require(max(after["n"], len(executed)) <= held["n"])
    return {
        "admitted": len(refs),
        "cancelled": len(refs),
        "rejected": attempts - len(refs),
        "executed": len(executed),
        "held": held,
        "after": after,
        "inflight_at_probe": at_probe,
        "inflight_blocked": blocked,
        "next_admitted": int(probe is not None),
        "next_ns": next_ns,
        "fifo": int(order == expected),
        "recovery_ns": recovery_ns,
    }


def _stats(samples):
    _require(len(samples) == SAMPLES and all(type(t) is int and t > 0 for t in samples))
    values = sorted(samples)
    return {
        "n": len(values),
        **{f"p{q}": values[(q * len(values) - 1) // 100] for q in (50, 95, 99)},
    }


async def _idle(slot):
    timers = {"slot": [], "control": []}
    for i in range(WARM + SAMPLES):
        for key in timers if i % 2 == 0 else reversed(timers):
            start = perf_counter_ns()
            if key == "slot":
                result = await slot.run(_ping)
            else:
                result = await asyncio.to_thread(_ping, MODEL)
            elapsed = perf_counter_ns() - start
            _require(result is MODEL)
            if i >= WARM:
                timers[key].append(elapsed)
    return {key: _stats(times) for key, times in timers.items()}


async def report(api, *, watches=None):
    path = Path(api.__file__)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {"slot_sha256": digest, "payload_bytes": SIZE, "capacity": CAPACITY}
    for kind in KINDS:
        lane = {}
        async with _ready(api, api.ExecutorKind(kind)) as slot:
            lane["idle_ns"] = await _idle(slot)
        for mode in MODES:
            refs = {}
            async with _ready(api, api.ExecutorKind(kind)) as slot:
                lane[mode] = await _pressure(api, slot, mode, refs=refs)
            if watches is not None:
                watches[kind, mode] = refs
        result[kind] = lane
    _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest)
    return result


def main(argv):
    try:
        _require(not argv)
        from nexa_ml import slot

        watches = {}
        result = asyncio.run(report(slot, watches=watches))
        # The runner has shut down its default pool. Dedicated workers belong
        # to their slots and have no equivalent join guarantee here.
        for kind in KINDS:
            for mode in MODES:
                refs = watches[kind, mode]
                row = result[kind][mode]
                _require(len(refs) == row["cancelled"])
                row["post_join"] = _live(refs)
                _require(row["post_join"]["n"] <= row["after"]["n"])
        output = json.dumps(result, sort_keys=True, allow_nan=False)
    except (Exception, asyncio.CancelledError):
        print('{"ok":false}')
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
