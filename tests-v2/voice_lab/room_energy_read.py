"""HF143. A closed distribution of simultaneous status readings, never PCM.

Caller supplies the checked local UDS, a continuous review grant and the
same configuration and process guard as for the XVF routing study. No
subscriber, audio input, model, control path, disk writer or CLI here.
"""

import math
import struct
import time

import room_energy as meter

_STEP_NS = 239_000_000
_GAP_NS = 680_000_000
_BUDGET_NS = 166_000_000_000


def _require(ok):
    if not ok:
        raise ValueError("room_energy_invalid")


def _read(watch, raw, previous):
    stamps, levels, other = {}, {}, {}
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
        if previous is not None:
            f, stamp, key = previous[room]
            _require(
                key == signature and 0 < frames - f <= 12 and 0 < last - stamp <= 960
            )
        (value,) = struct.unpack("<f", status.get(5, bytes(4)))
        _require(math.isfinite(value) and 0 <= value <= 1)
        stamps[room] = frames, last, signature
        levels[room] = value
    _require(
        stamps.keys() == set(meter.ROOMS) and other[5] == 1 and not other.get(2, 0)
    )
    ticks = [item[1] for item in stamps.values()]
    _require(max(ticks) - min(ticks) < 180)
    return stamps, levels


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Sample all rooms at the same poll, abandoning an incomplete run."""
    start = now()
    _require(type(start) is int and start >= 0 and allowed() is True)
    fetch = channel.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    previous, end = None, start
    report = meter.Energy()
    for _ in range(meter.POLLS):
        # Also wait before sampling for the first time. A fresh status
        # snapshot cannot then correspond to a frame preceding this grant.
        wait(_STEP_NS / 1e9)
        before = now()
        _require(type(before) is int and before - end >= _STEP_NS)
        _require(end <= before <= start + _BUDGET_NS and before - end <= _GAP_NS)
        _require(allowed() is True)
        raw = fetch(b"", timeout=0.35, wait_for_ready=False)
        _require(allowed() is True)
        previous, levels = _read(watch, raw, previous)
        report.add(levels)
        del raw, levels
        tick = now()
        _require(
            type(tick) is int
            and before <= tick <= start + _BUDGET_NS
            and tick - end <= _GAP_NS
        )
        end = tick
    _require(allowed() is True)
    return report.report()
