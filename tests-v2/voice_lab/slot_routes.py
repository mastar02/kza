"""ML788. Synthetic caller cancellations via the worker selected by PYTHONPATH.

The shared gate admits COMMAND and AMBIENT separately. A dedicated COMMAND
lane has an independent ambient pool. Block the first native call, register
two ambient requests before two commands, then withdraw command waiters.
'turn' acknowledges each cancellation before offering another request.
'burst' registers them all first and schedules a fresh command in the same
loop turn as cancellation, before awaiting acknowledgement. The reservations
at scheduling (native_at_schedule) can change before the fresh COMMAND
coroutine enters (native_at_probe). Timers only
bound failures. 'native' denotes reservations on the COMMAND slot, not thread
count. 'after_close' follows the models' close notifications, not a thread
join. This measures neither ASR quality nor RPC latency.
"""

import asyncio
import hashlib
import json
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slot_churn import ATTEMPTS, CAPACITY, LIMIT, SIZE, _live, _require

CLOSE_LIMIT = 1.0
SEED = 788
ACTIVE = 0
AMBIENT = (1, 2)
COMMANDS = (3, 4)
IMMEDIATE, LATER = 5, 6
FIRST_WAITER = 7
ROUTES = ("shared_ambient", "shared_command", "dedicated_command")


class _Model:
    def __init__(self, loop, release, ambient_first):
        self.loop, self.release = loop, release
        self.entered, self.closed = asyncio.Event(), asyncio.Event()
        self.calls = []
        self.closes = 0
        self.expired = self.invalid = False
        self.ambient_first = ambient_first

    def transcribe(self, audio, **options):
        token = int(audio[0] * 32768) - SEED
        ambient = token in AMBIENT or (token == ACTIVE and self.ambient_first)
        self.invalid |= options["vad_filter"] is not ambient or options[
            "beam_size"
        ] != (5 if ambient else 1)
        self.calls.append(token)
        if token == ACTIVE:
            self.loop.call_soon_threadsafe(self.entered.set)
            self.expired = not self.release.wait(LIMIT)
        segment = SimpleNamespace(
            text=str(token), compression_ratio=1.0, avg_logprob=-0.1, no_speech_prob=0.1
        )
        return iter([segment]), None

    def close(self):
        self.closes += 1
        self.loop.call_soon_threadsafe(self.closed.set)


def _runtime(api, route, release):
    shared = route != "dedicated_command"
    loop = asyncio.get_running_loop()
    models = []

    def load():
        model = _Model(loop, release, route == "shared_ambient")
        models.append(model)
        return model

    def unused():
        raise ValueError("unexpected loader")

    cfg = api.MlConfig(
        command_stt_device="cpu",
        command_stt_model="whisper-v3-turbo",
        ambient_stt_device="cpu",
        command_stt_compute_type="int8",
        ambient_stt_compute_type="int8",
        ambient_stt_model="whisper-v3-turbo" if shared else "whisper-large-v3",
        ambient_stt_workers=1,
        max_pending=CAPACITY,
    )
    loaders = api.ModelLoaders(load, lambda _: load, unused, unused, unused, unused)
    return api.MlRuntime(cfg, loaders), models


async def _request(target, audio, token, exhausted, entry=None):
    if entry is not None:
        entry.append(target.slot.inflight)
    options = getattr(target, "template", target).options(
        language="es", beam_size=0, initial_prompt="", hotwords=""
    )
    try:
        reply = await target.transcribe(audio, options)
    except exhausted:
        return False
    _require(reply.text == str(token))
    return True


def _count(value):
    # The first native call is still blocked at every sampling point.
    _require(type(value) is int and 1 <= value <= CAPACITY)
    return value


async def _withdraw(send, mode, slot):
    # A caller task must run up to its first suspension before cancellation.
    lengths = {"control": (), "turn": (1,) * ATTEMPTS, "burst": (ATTEMPTS,)}
    cancelled, rejected = set(), set()
    peak = _count(slot.inflight)
    index = FIRST_WAITER
    for size in lengths[mode]:
        tasks = {i: send(i) for i in range(index, index + size)}
        index += size
        await asyncio.sleep(0)
        peak = max(peak, _count(slot.inflight))
        for i, task in tasks.items():
            if task.done():
                _require(task.result() is False)
                rejected.add(i)
            else:
                _require(task.cancel())
                cancelled.add(i)
        if mode == "turn":
            await asyncio.sleep(0)
            _require(task.cancelled() or i in rejected)
    entry = []
    scheduled = slot.inflight
    probe = send(IMMEDIATE, entry)
    await asyncio.sleep(0)
    _require(len(entry) == 1 and type(entry[0]) is type(scheduled) is int)
    _require(1 <= entry[0] <= scheduled <= CAPACITY)
    if mode == "burst":
        _require(all(tasks[i].cancelled() for i in cancelled))
    if probe.done():
        _require(probe.result() is False)
        probe = None
    return probe, cancelled, rejected, peak, scheduled, entry[0]


def _order(calls, commands, cancelled, shared):
    expected = {ACTIVE, *commands, *AMBIENT}
    observed = set(calls)
    _require(calls and calls[0] == ACTIVE and len(calls) == len(observed))
    _require(expected <= observed <= expected | cancelled)
    return {
        "executed_cancelled_waiters": len(observed & cancelled),
        "command_fifo": int([t for t in calls if t in commands] == commands),
        "ambient_fifo": int(tuple(t for t in calls if t in AMBIENT) == AMBIENT),
        "command_before_ambient": (
            int(max(map(calls.index, commands)) < min(map(calls.index, AMBIENT)))
            if shared
            else None
        ),
    }


async def _case(api, slots, route, mode):
    _require(route in ROUTES)
    shared = route != "dedicated_command"
    release = threading.Event()
    runtime, models = _runtime(api, route, release)
    command, ambient = runtime.command, runtime.ambient
    slot = command.slot
    other = ambient.template.slot
    refs = {}

    def send(token, entry=None):
        target = (
            ambient
            if token in AMBIENT or (token == ACTIVE and route == "shared_ambient")
            else command
        )
        audio = np.full(SIZE // 4, (SEED + token) / 32768, np.float32)
        audio.flags.writeable = False
        refs[token] = weakref.ref(audio)
        return group.create_task(
            _request(target, audio, token, slots.ResourceExhaustedError, entry)
        )

    try:
        _require((other is slot) == shared)
        await slot.load()
        if not shared:
            await other.load()
        await asyncio.sleep(0)
        _require(
            slot.inflight == other.inflight == 0 and len(models) == (1 if shared else 2)
        )
        async with asyncio.TaskGroup() as group:
            active = send(ACTIVE)
            await models[0].entered.wait()
            if mode != "control":
                _require(active.cancel())
                await asyncio.sleep(0)
                _require(active.cancelled())
                del active
            _require(slot.inflight == 1)
            background = [send(i) for i in AMBIENT]
            if not shared:
                _require(all(await asyncio.gather(*background)))
            commands = list(COMMANDS)
            pending = [send(i) for i in commands]
            await asyncio.sleep(0)
            probe, cancelled, rejected, peak, scheduled, at_probe = await _withdraw(
                send, mode, slot
            )
            # Only the dedicated lane admits solely on native capacity.
            if not shared:
                _require((probe is not None) == (at_probe < CAPACITY))
            if probe is not None:
                commands.append(IMMEDIATE)
                pending.append(probe)
            await asyncio.sleep(0)
            commands.append(LATER)
            pending.append(send(LATER))
            await asyncio.sleep(0)
            _require(all(not task.done() for task in pending))
            ambient_done = sum(task.done() for task in background)
            _require(ambient_done == (0 if shared else len(AMBIENT)))
            _require(models[0].calls == [ACTIVE] and refs[ACTIVE]() is not None)
            waiting = {i: refs[i] for i in cancelled}
            held = _live(waiting)
            blocked = slot.inflight
            release.set()
            _require(all(await asyncio.gather(*pending, *background)))
            if mode == "control":
                _require(await active)
        await asyncio.sleep(0)
        _require(slot.inflight == other.inflight == 0)
    finally:
        release.set()
        runtime.close()
        # The outer deadline may already have fired while entering finally.
        async with asyncio.timeout(CLOSE_LIMIT):
            for model in models:
                await model.closed.wait()
    # The shared gate queues callers outside the native slot. On the dedicated
    # lane only cancelled callers can still hold additional reservations.
    expected = 1 if shared else 1 + len(commands)
    _require(
        expected <= _count(blocked) <= expected + (0 if shared else len(cancelled))
    )
    _require(slot.state is other.state is slots.SlotState.UNAVAILABLE)
    _require(all(m.closes == 1 and not m.expired and not m.invalid for m in models))
    if not shared:
        _require(set(models[1].calls) == set(AMBIENT))
    calls = [token for model in models for token in model.calls]
    return {
        "active_cancelled": int(mode != "control"),
        "cancelled": len(cancelled),
        "rejected": len(rejected),
        "held": held,
        "after_close": _live(waiting),
        "active_after_close": int(refs[ACTIVE]() is not None),
        "native_peak": max(peak, scheduled, blocked),
        "native_at_schedule": scheduled,
        "native_at_probe": at_probe,
        "native_blocked": blocked,
        "immediate_admitted": int(probe is not None),
        "later_completed": int(pending[-1].result()),
        "ambient_completed_while_blocked": ambient_done,
        "closed_models": len(models),
        **_order(calls, commands, cancelled, shared),
    }


async def report():
    from nexa_ml import runtime, slot, whisper_slot

    def identity():
        return {
            mod.__name__.split(".")[-1]: hashlib.sha256(
                Path(mod.__file__).read_bytes()
            ).hexdigest()
            for mod in (runtime, slot, whisper_slot)
        }

    source = identity()
    result = {
        "source": source,
        "capacity": CAPACITY,
        "seed": SEED,
        "attempts": ATTEMPTS,
        "payload_bytes": SIZE,
    }
    for route in ROUTES:
        result[route] = {}
        for mode in ("control", "turn", "burst"):
            async with asyncio.timeout(LIMIT):
                result[route][mode] = await _case(runtime, slot, route, mode)
    _require(source == identity())
    return result


def main(argv):
    try:
        _require(not argv)
        output = json.dumps(asyncio.run(report()), allow_nan=False, sort_keys=True)
    except (Exception, asyncio.CancelledError):
        print('{"ok":false}')
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
