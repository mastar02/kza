"""HF143. A distribution of status readings across common polls, never PCM.

Caller supplies the checked local UDS, a continuous review grant and the
same configuration and process guard as for the XVF routing study. No
subscriber, audio input, model, control path, disk writer or CLI here.
"""

import math
import struct
import time

import room_energy as meter

_STEP_NS = 239_000_000
_FIRST_NS = 320_000_000
_GAP_NS = 680_000_000
_BUDGET_NS = 166_000_000_000
_SLEW_NS = 8_000_000


def _require(ok):
    if not ok:
        raise ValueError("room_energy_invalid")


def _read(watch, raw, previous, *, voice=False):
    try:
        _require(type(voice) is bool and type(raw) is bytes and 0 < len(raw) <= 65536)
        return _parse(watch, raw, previous, voice)
    except (KeyError, ValueError, OverflowError, struct.error):
        pass
    finally:
        del raw
    raise ValueError("room_energy_invalid")


def _parse(watch, raw, previous, voice):
    stamps, levels, other = {}, {}, {}
    snapshot_times = set()
    for field, value in watch.fields(raw, watch._PC2_SNAPSHOT):
        if field != 3:
            _require(field not in other)
            other[field] = value
            continue
        status = watch.microphone_fields(value)
        room, row = watch.room_metrics_from_fields(status)
        age = row["age_ms"]
        _require(
            room in meter.ROOMS
            and room not in stamps
            and row["state"] == 2
            and row["stale"] is False
            and row["bad"] is False
            and type(age) is int
            and 0 <= age < 180
            and 18 not in status
        )
        frames = row["frames"]
        last = watch.number(status[8])
        faults = row["signal_faults"]
        signature = (
            row["recoveries"],
            row["failed"],
            faults["clipping"],
            faults["frozen"],
        )
        _require(0 < frames < 2**64 - 1 and 0 < last < 2**64 - 1)
        clock = watch.number(last + age)
        snapshot_times.add(clock)
        if previous is not None:
            f, stamp, key, prior_clock = previous[room]
            # The faster reader needs more than one poll per audio frame.
            # The aligner checks the level and counters on duplicate frames.
            duplicate = voice and frames == f and last == stamp
            advance = 0 < frames - f <= 12 and 0 < last - stamp <= 960
            _require(
                key == signature
                and (duplicate or advance)
                and 0 < clock - prior_clock <= 960
            )
        (value,) = struct.unpack("<f", status.get(5, bytes(4)))
        _require(
            math.isfinite(value) and 0 <= value <= 1 and math.copysign(1, value) > 0
        )
        stamps[room] = frames, last, signature, clock
        if voice:
            # Recheck the wire types and singular tags before interpreting
            # a change in a counter as a possible vote for a single frame.
            watch.singular(watch.fields(status[16], dict.fromkeys(range(1, 21), 0)))
            levels[room] = (frames, value, row["guard"])
        else:
            levels[room] = value
    _require(
        stamps.keys() == set(meter.ROOMS)
        and other.get(5) == 1
        and not other.get(2, 0)
        and other.get(4) == 2000
        and len(snapshot_times) == 1
    )
    ticks = [item[1] for item in stamps.values()]
    # The last writer updates observed_at under the lock. A more recent
    # frame on a peer can have acquired and released that lock first.
    _require(min(ticks) <= other.get(1, 0) <= snapshot_times.pop())
    return stamps, levels


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Sample all rooms at the same poll, abandoning an incomplete run."""
    report = meter.Energy()
    try:
        _collect(watch, channel, allowed, now, wait, voice=False, accept=report.add)
        return report.report()
    finally:
        del report


def measure_voice(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Compare VAD and RMS. Return totals only, potentially with sparse bins."""
    from room_voice_level import Alignment, INTERVAL_MS, POLLS

    _require(POLLS == 2400 and INTERVAL_MS == 55)
    reports = {room: Alignment() for room in meter.ROOMS}

    def accept(levels, readings=reports):
        for room, report in readings.items():
            report.add(*levels[room])

    try:
        _collect(watch, channel, allowed, now, wait, voice=True, accept=accept)
        return {k: r.report() for k, r in reports.items()}
    finally:
        while reports:
            reports.popitem()[1].abort()
        del reports, accept


def _collect(watch, channel, allowed, now, wait, *, voice, accept):
    # Shape, grant and alignment failures have one public error. Discard
    # the parser and accumulator tracebacks, including their payloads.
    try:
        return _sample(watch, channel, allowed, now, wait, voice, accept)
    except ValueError:
        failure = ValueError("room_energy_invalid")
    except OSError:
        failure = OSError("room_energy_transport")
    except Exception:
        # An unexpected dependency or RPC failure must surface separately
        # from a bad snapshot. Avoid reflecting its message or traceback.
        failure = RuntimeError("room_energy_unavailable")
    finally:
        del accept
    raise failure


def _sample(watch, channel, allowed, now, wait, voice, accept):
    _require(allowed() is True)
    start = now()
    _require(type(start) is int and start >= 0)
    fetch = channel.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    previous, end = None, start
    lower = upper = None
    step_ns = 55_000_000 if voice else _STEP_NS
    for index in range(2400 if voice else meter.POLLS):
        # Allow for one frame (80 ms) and the permitted age (<180 ms)
        # after the first check. The independent epoch guard spans the run.
        step = step_ns if index else _FIRST_NS
        wait(step / 1e9)
        before = now()
        _require(type(before) is int and before - end >= step)
        _require(end <= before <= start + _BUDGET_NS and before - end <= _GAP_NS)
        _require(allowed() is True)
        raw = levels = None
        try:
            raw = fetch(b"", timeout=0.35, wait_for_ready=False)
            tick = now()
            _require(allowed() is True)
            _require(
                type(tick) is int
                and before <= tick <= start + _BUDGET_NS
                and tick - end <= _GAP_NS
            )
            stamps, levels = _read(watch, raw, previous, voice=voice)
            # One offset must fit every RPC bracket throughout the run.
            # Allow 8 ms in total for truncation and slew, never per hop.
            remote = stamps[meter.ROOMS[0]][3] * 1_000_000
            lo, hi = before - remote, tick - remote
            lower = lo if lower is None else max(lower, lo)
            upper = hi if upper is None else min(upper, hi)
            _require(lower <= upper + _SLEW_NS)
            accept(levels)
        finally:
            del raw, levels
        previous, end = stamps, tick
    _require(allowed() is True)
    finished = now()
    _require(type(finished) is int and end <= finished <= start + _BUDGET_NS)
