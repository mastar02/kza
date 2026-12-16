"""QD1. Opt-in, local-only ten-minute RMS summary under a live PC2 grant."""

from array import array
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import NamedTuple


def _reader():
    # Isolated Python (-I) has no script directory on sys.path. An offline
    # stdin bundle supplies the same reviewed sibling in its own namespace.
    if __file__ == "<stdin>":
        return sys.modules["watch_audio"]
    sibling = Path(__file__).resolve().with_name("watch_audio.py")
    spec = spec_from_file_location("watch_audio", sibling)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


try:
    watch = _reader()
except Exception:
    raise SystemExit(1) from None


_SECONDS = 600
_NS = 1_000_000_000
_BLOCK = 750
_MAX_STEP = 32
_HORIZON = 6 * 60 * 60 * 1000 // 80
_ROOMS = tuple(name.decode("ascii") for name in watch.ROOMS)
_WAKE = dict.fromkeys(range(1, 21), 0)
_S16 = 32768


class _Meter(NamedTuple):
    frames: int
    recoveries: int
    counters: tuple
    pc2: dict


class _Histogram:
    def __init__(self):
        self.bins = array("H", [0]) * (_S16 + 1)
        self.n = self.zeros = self.ge_131 = self.ge_512 = 0

    def add(self, rms):
        units = rms * _S16
        self.bins[int(units + 0.5)] += 1
        self.n += 1
        self.zeros += units == 0
        self.ge_131 += units >= 131
        self.ge_512 += units >= 512

    def report(self, delta_frames, delta_quiet):
        if self.n != _SECONDS or not delta_frames:
            raise ValueError()
        counts = dict(
            n=self.n, zeros=self.zeros, ge_131=self.ge_131, ge_512=self.ge_512
        )
        total = 0
        level = -1
        for percentile in (10, 50, 90, 95, 99):
            while 100 * total < self.n * percentile:
                level += 1
                total += self.bins[level]
            counts[f"p{percentile}"] = level
        return dict(
            **counts,
            delta_quiet_no_speech=delta_quiet,
            delta_measured_frames=delta_frames,
        )


def _room(raw, previous_ms):
    data = watch.singular(watch.fields(raw, watch._PC2_MIC))
    room, metrics = watch.room_metrics(raw)
    wake = watch.singular(watch.fields(data[16], _WAKE))
    counters = tuple(wake.get(k, 0) for k in _WAKE) + (
        metrics["failed"],
        data.get(15, 0),
    )
    # Proto3 omits zero-valued non-optional floats, including digital silence.
    (rms,) = struct.unpack("<f", data.get(5, bytes(4)))
    if (
        metrics["state"] != 2
        or metrics["stale"]
        or not 0 <= data[10] < 2000
        or data[8] <= previous_ms
        or not 0 <= rms <= 1
        or "guard" not in metrics
        or sum(wake.get(k, 0) for k in (11, 12, 13)) > metrics["frames"]
        or (1 << 64) - 1 in (*counters, metrics["frames"], metrics["recoveries"])
    ):
        raise ValueError()
    if 17 in data:
        peak = watch.singular(watch.fields(data[17], {1: 5, 2: 5, 3: 0}))
        (score,) = struct.unpack("<f", peak.get(1, bytes(4)))
        (threshold,) = struct.unpack("<f", peak[2])
        if not 0 <= score <= 1 or not 0 < threshold <= 1 or peak.get(3, 0) >= 15000:
            raise ValueError()

    # The exact same room record must witness a complete PC2 grant. Neither
    # a previous reply nor another room can supply the missing coverage.
    pc2 = watch.coverage_block(data[18], starts=True)
    pc2.update(pc2.pop("starts"))
    n = pc2["measured_frames"]
    if n >= _HORIZON or n > metrics["frames"]:
        raise ValueError()
    return (
        room,
        data[8] + data[10],
        _Meter(metrics["frames"], metrics["recoveries"], counters, pc2),
        rms,
    )


def _advance(old, new):
    # A fresh PC2 generation needs 32 warm frames and a full block. Never
    # bridge even a short gap, recovery or ambiguous counter transition.
    if (
        not 0 < new.frames - old.frames <= _MAX_STEP
        or new.recoveries != old.recoveries
        or any(a < b for a, b in zip(new.counters, old.counters, strict=True))
    ):
        raise ValueError()
    delta = {key: value - old.pc2[key] for key, value in new.pc2.items()}
    if min(delta.values()) < 0:
        raise ValueError()
    if not delta["measured_frames"]:
        if any(delta.values()):
            raise ValueError()
        return

    # Endpoints and groups may close in the next block. Do not require all
    # new outcomes to have started inside this same publication.
    p, q, both = (
        delta[key] for key in ("primary_frames", "probe_frames", "both_frames")
    )
    joint = delta["together"] + delta["censored_both"]
    if (
        delta["measured_frames"] != _BLOCK
        or both > min(p, q)
        or p + q - both > _BLOCK
        or delta["primary_alone"] + delta["censored_primary"] + joint > p + 1
        or delta["probe_alone"] + delta["censored_probe"] + joint > q + 1
        or delta["observed"] > p
        or any(delta["quiet_" + key] > delta[key] for key in watch._STARTS[:4])
    ):
        raise ValueError()
    for prefix in ("", "quiet_"):
        closed = sum(delta[prefix + key] for key in watch._STARTS[1:4])
        if closed > delta[prefix + "observed"] + 1:
            raise ValueError()


def _snapshot(payload, before, after, previous_ms, listeners, old):
    if type(payload) is not bytes or len(payload) > 65536:
        raise ValueError()
    header, meters, levels = {}, {}, {}
    stamp = None
    for tag, raw in watch.fields(payload, watch._PC2_SNAPSHOT):
        if tag != 3:
            if tag in header:
                raise ValueError()
            header[tag] = raw
            continue
        room, now_ms, meter, rms = _room(raw, previous_ms)
        if room in meters or (stamp is not None and stamp != now_ms):
            raise ValueError()
        if old:
            _advance(old[room], meter)
        stamp = now_ms
        meters[room] = meter
        levels[room] = rms
    subscribers = watch.number(header[5], (1 << 32) - 1)
    if (
        meters.keys() != set(_ROOMS)
        or header.get(2, 0)
        or header[4] != 2000
        or subscribers in (0, (1 << 32) - 1)
        or (listeners is not None and subscribers != listeners)
        or not before <= stamp <= after
        or not max(previous_ms, stamp - 2000) < header[1] <= stamp
        or (previous_ms and stamp - previous_ms >= 2000)
    ):
        raise ValueError()
    return stamp, subscribers, meters, levels


def _observe(channel, clock):
    call = channel.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    histograms = {room: _Histogram() for room in _ROOMS}
    previous_ms, listeners, old = 0, None, {}
    max_gap = dict.fromkeys(_ROOMS, 0)
    origin = clock.monotonic_ns()
    for i in range(_SECONDS + 1):
        due = origin + i * _NS
        if (delay := due - clock.monotonic_ns()) > 0:
            clock.sleep(delay / _NS)
        if not 0 <= clock.monotonic_ns() - due < _NS // 2:
            raise ValueError()
        before = clock.time_ns() // 1_000_000
        payload = call(
            b"",
            timeout=0.75,
            wait_for_ready=False,
            metadata=(("x-nexa-probe-coverage", "pc2"),),
        )
        after = clock.time_ns() // 1_000_000
        if clock.monotonic_ns() - due >= _NS:
            raise ValueError()
        previous_ms, listeners, old, levels = _snapshot(
            payload, before, after, previous_ms, listeners, old
        )
        # For any two polls completed blocks cannot gain more than the
        # new frames plus one inherited partial block. Allow one extra
        # step because capture status and PC2 are read under separate locks.
        for room, meter in old.items():
            gap = meter.frames - meter.pc2["measured_frames"]
            if max_gap[room] - gap > _BLOCK + _MAX_STEP:
                raise ValueError()
            max_gap[room] = max(max_gap[room], gap)
        if not i:
            baseline = {
                room: (meter.pc2["measured_frames"], meter.pc2["quiet_no_speech"])
                for room, meter in old.items()
            }
        else:
            for room in levels:
                histograms[room].add(levels[room])
        del levels, payload
    return {
        room: histograms[room].report(
            old[room].pc2["measured_frames"] - baseline[room][0],
            old[room].pc2["quiet_no_speech"] - baseline[room][1],
        )
        for room in _ROOMS
    }


def _audio():
    import grpc

    path = Path("/run/user") / str(os.getuid()) / "nexa/audio.sock"
    return watch.local_channel(grpc, path)


def main(args, *, connect=_audio, clock=time):
    if args != ["--pc2-10min"]:
        return 2
    try:
        with connect() as channel:
            summary = _observe(channel, clock)
        print(json.dumps(summary, separators=(",", ":"), allow_nan=False), flush=True)
    except (Exception, KeyboardInterrupt):
        # Never copy gRPC status, server text, paths or partial data to output.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
