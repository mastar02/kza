#!/usr/bin/env python3
"""PR9. Read-only ALSA counter drift on the four configured XVF3800s.

No PCM handle, audio, voice events or per-read output. Only a completed
series can return aggregates. See tests-v2/voice_lab/CAPTURE_CLOCKS.md.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import NamedTuple

ROOMS = ("escritorio", "living", "cocina", "hall")
SECOND = 1_000_000_000
STEP_NS = 200_000_000
SAMPLE_NS = 62_500
RATE = 16_000
BUFFER = 5120


class Invalid(Exception):
    """Closed diagnostics only."""


def need(ok, why):
    if not ok:
        raise Invalid(why)


class Device(NamedTuple):
    room: str
    status: Path
    port: str
    owner: int
    start_ns: int


class Point(NamedTuple):
    clock: int
    read_ns: int
    hw: int
    app: int
    pending: int
    delay: int
    residual: int


def fields(text):
    result = {}
    for line in text.splitlines():
        if line == "-----":
            continue
        key, separator, value = line.partition(":")
        key = key.strip()
        need(key and separator and value.strip() and key not in result, "field")
        result[key] = value.strip()
    return result


def count(raw):
    need(re.fullmatch(r"[0-9]{1,19}", raw) is not None, "counter")
    return int(raw)


def identity(values):
    need({"state", "trigger_time", "owner_pid", "tstamp"} <= values.keys(), "capture")
    need(values["state"] == "RUNNING", "capture")
    seconds, sep, nanos = values["trigger_time"].partition(".")
    need(sep and len(nanos) == 9, "trigger")
    start = count(seconds) * SECOND + count(nanos)
    owner = count(values["owner_pid"])
    need(owner > 0 and start > 0 and values["tstamp"] == "0.000000000", "origin")
    return owner, start


def validate_params(hw, sw):
    expected = dict(
        access="RW_INTERLEAVED",
        format="S16_LE",
        channels="2",
        rate="16000 (16000/1)",
        period_size="320",
        buffer_size=str(BUFFER),
    )
    need(
        all(hw.get(k) == value for k, value in expected.items())
        and sw.get("tstamp_mode") == "NONE",
        "format",
    )


def resolve():
    rooms = tomllib.loads(Path("/etc/nexa/rooms.toml").read_text())["rooms"]
    ports = {r["mic_usb_port"]: r["room_id"] for r in rooms}
    need(
        len(rooms) == len(ports) == len(ROOMS) and set(ports.values()) == set(ROOMS),
        "rooms",
    )
    pid = count(
        subprocess.check_output(
            [
                "systemctl",
                "--user",
                "show",
                "-p",
                "MainPID",
                "--value",
                "nexa-audiod.service",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
    )
    need(pid > 0, "service")
    found = {}
    for card in Path("/sys/class/sound").glob("card[0-9]*"):
        if re.fullmatch(r"card[0-9]+", card.name) is None:
            continue
        try:
            device = (card / "device").resolve(strict=True)
        except FileNotFoundError:
            # Virtual or disconnected cards can lack a parent. A missing
            # configured port still fails the complete topology check below.
            continue
        port = device.parent.name
        if port not in ports:
            continue
        d = Path("/proc/asound") / card.name
        need(
            "XVF3800" in (d / "stream0").read_text()
            and device.name.startswith(port + ":"),
            "model",
        )
        room = ports[port]
        sub = d / "pcm0c/sub0"
        validate_params(
            fields((sub / "hw_params").read_text()),
            fields((sub / "sw_params").read_text()),
        )
        path = sub / "status"
        owner, start = identity(fields(path.read_text()))
        need((Path("/proc") / str(pid) / "task" / str(owner)).is_dir(), "owner")
        need(room not in found, "duplicate")
        found[room] = Device(room, path, port, owner, start)
    need(
        set(found) == set(ROOMS) and len({d.owner for d in found.values()}) == 4,
        "topology",
    )
    return pid, tuple(found[r] for r in ROOMS)


def _point(device, before, after, raw, prev):
    values = fields(raw)
    need(identity(values) == (device.owner, device.start_ns), "reopened")
    levels = ("hw_ptr", "appl_ptr", "avail", "delay")
    need(all(k in values for k in levels), "levels")
    hw, app, pending, delay = (count(values[k]) for k in levels)
    need(
        0 <= hw - app < BUFFER and pending < BUFFER and delay <= BUFFER + 320, "levels"
    )
    need(device.start_ns <= before <= after and after - before <= 10_000_000, "read")
    mid = (before + after) // 2
    if prev is not None:
        need(mid > prev.clock and hw >= prev.hw and app >= prev.app, "reversed")
    return Point(
        mid,
        after - before,
        hw,
        app,
        pending,
        delay,
        device.start_ns + hw * SAMPLE_NS - mid,
    )


def sample(device, before, after, raw, prev):
    point = _point(device, before, after, raw, prev)
    need(point.hw - point.app == point.pending, "levels")
    return point


def read_point(device, prev):
    # procfs may print availability and pointers from distinct instants.
    # Never fit a mismatched point. Retry at most one period of skew once,
    # retaining identity, chronology and the original round deadline.
    start = time.monotonic_ns()
    raw = device.status.read_text()
    end = time.monotonic_ns()
    first = _point(device, start, end, raw, prev)
    skew = abs(first.hw - first.app - first.pending)
    if not skew:
        return first, 0
    need(skew <= 320, "levels")
    start = time.monotonic_ns()
    raw = device.status.read_text()
    end = time.monotonic_ns()
    return sample(device, start, end, raw, first), skew


def q(values):
    s = sorted(values)
    need(s, "short")
    return {
        k: s[(len(s) * n + 99) // 100 - 1]
        for k, n in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
    }


def fit(clocks, residuals):
    need(len(clocks) == len(residuals) and len(clocks) >= 150, "short")
    need(all(left < right for left, right in itertools.pairwise(clocks)), "time")
    t0 = clocks[0]
    t = [v - t0 for v in clocks]
    xmean = statistics.fmean(t)
    ymean = statistics.fmean(residuals)
    slope = math.fsum(
        (x - xmean) * (y - ymean) for x, y in zip(t, residuals, strict=True)
    ) / math.fsum((x - xmean) ** 2 for x in t)
    deviations = [
        round(abs((y - ymean) - slope * (x - xmean)))
        for x, y in zip(t, residuals, strict=True)
    ]
    width = len(residuals) // 6
    first = statistics.median(residuals[:width])
    last = statistics.median(residuals[-width:])
    return dict(
        span_ns=t[-1],
        rate_ppm=round(slope * 1e6, 5),
        projected_7s_us=round(slope * 7e6, 2),
        first_ns=round(first),
        last_ns=round(last),
        change_ns=round(last - first),
        absolute_error_ns=q(deviations),
    )


def progress(trace):
    """Flag gross sustained counter anomalies without filtering the fit."""
    span = SECOND // STEP_NS
    limit = BUFFER * SAMPLE_NS
    alerts = set()
    jumps = {}
    for key in ("hw", "app"):
        # Differences of this series are the counter's advance minus the
        # elapsed midpoint time. No trigger timestamp or float is needed.
        errors = [getattr(p, key) * SAMPLE_NS - p.clock for p in trace]
        jumps[f"{key}_jump_steps"] = sum(
            abs(b - a) > limit for a, b in itertools.pairwise(errors)
        )
        # Try each alignment. Two adjacent windows share no increments,
        # so a single jump cannot trigger a sustained alert on its own.
        for i in range(span, len(trace) - span):
            first = errors[i] - errors[i - span]
            second = errors[i + span] - errors[i]
            if first > limit and second > limit:
                alerts.add(f"{key}_fast")
            elif first < -limit and second < -limit:
                frozen = getattr(trace[i - span], key) == getattr(trace[i + span], key)
                alerts.add(f"{key}_stalled" if frozen else f"{key}_slow")
    return dict(counter_alerts=sorted(alerts), **jumps)


def summary(series):
    need(
        tuple(series) == ROOMS and len({len(a) for a in series.values()}) == 1, "series"
    )
    result = {}
    for room, trace in series.items():
        curve = fit([v.clock for v in trace], [v.residual for v in trace])
        result[room] = dict(
            **curve,
            hw_delta=trace[-1].hw - trace[0].hw,
            app_delta=trace[-1].app - trace[0].app,
            read_ns=q(v.read_ns for v in trace),
            delay_frames=q(v.delay for v in trace),
            available_frames=q(v.pending for v in trace),
            nonadvancing=sum(a.hw == b.hw for a, b in itertools.pairwise(trace)),
            app_nonadvancing=sum(a.app == b.app for a, b in itertools.pairwise(trace)),
            delay_below_available=sum(v.delay < v.pending for v in trace),
            **progress(trace),
        )
    flagged = {room for room, row in result.items() if row["counter_alerts"]}
    pairs = {}
    for a, b in itertools.combinations(ROOMS, 2):
        points = list(zip(series[a], series[b], strict=True))
        curve = fit(
            [(i.clock + j.clock) // 2 for i, j in points],
            [i.residual - j.residual for i, j in points],
        )
        pairs[f"{a}-{b}"] = dict(
            **curve,
            max_spacing_ns=max(abs(i.clock - j.clock) for i, j in points),
            counter_anomaly=a in flagged or b in flagged,
        )
    return dict(rooms=result, pairs=pairs, counter_anomaly=bool(flagged))


def offset(i, last):
    return i * STEP_NS + (0 if i in (0, last) else ((i * 7919) % 33001 - 16500) * 1000)


def observe(seconds):
    need(type(seconds) is int and seconds in (30, 1200), "duration")
    pid, devices = resolve()
    series = {r: [] for r in ROOMS}
    rereads = {r: [] for r in ROOMS}
    durations = []
    starts = []
    steps = seconds * SECOND // STEP_NS
    begin = time.monotonic_ns()
    for i in range(steps + 1):
        target = begin + offset(i, steps)
        remaining = target - time.monotonic_ns()
        if remaining > 0:
            time.sleep(remaining / SECOND)
        before = time.monotonic_ns()
        need(0 <= before - target < 100_000_000, "late")
        starts.append(before - target)
        for j in range(4):
            d = devices[(i + j) % 4]
            t = series[d.room]
            point, skew = read_point(d, t[-1] if t else None)
            if skew:
                rereads[d.room].append(skew)
            t.append(point)
        duration = time.monotonic_ns() - before
        need(0 <= duration <= 10_000_000, "round")
        durations.append(duration)
    need(resolve() == (pid, devices), "changed")
    triggers = [d.start_ns for d in devices]
    metrics = summary(series)
    for room, errors in rereads.items():
        metrics["rooms"][room].update(
            pointer_rereads=len(errors), max_reread_skew_frames=max(errors, default=0)
        )
    return dict(
        schema="nexa-alsa-counters-v3",
        seconds=seconds,
        rounds=steps + 1,
        nominal_hz=RATE,
        trigger_spread_ns=max(triggers) - min(triggers),
        start_lateness_ns=q(starts),
        round_ns=q(durations),
        production_authorized_by_report=False,
        **metrics,
    )


def main(args):
    try:
        need(args in (["30"], ["1200"]), "arguments")
        report = observe(int(args[0]))
        print(
            json.dumps(
                report,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
        if report["counter_anomaly"]:
            print("PR9 counter_anomaly", file=sys.stderr)
            return 2
        return 0
    except Invalid as exc:
        print("PR9", str(exc), file=sys.stderr)
    except (
        KeyError,
        OSError,
        ValueError,
        TypeError,
        ArithmeticError,
        subprocess.SubprocessError,
        RuntimeError,
    ):
        print("PR9 incomplete", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
