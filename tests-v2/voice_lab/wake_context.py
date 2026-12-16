"""HF7. Contexto agregado de un solo prefijo watch_audio v1, sin E/S adicional."""

from collections import Counter
from dataclasses import dataclass
from typing import BinaryIO

import voice_health as health
from voice_boot import EXPIRES_MS

_EVENTS = ("detected", "silent", "published")
_QUIET = ("no_vad_local", "no_vad_any")
_AUDIO_BREAKS = (
    "capture_xruns",
    "ring_overruns",
    "watchdog_reboots",
    "capture_zero_runs",
    "capture_dc_runs",
    "capture_repeated_runs",
    "capture_clipping_runs",
    "utterances_lagged",
)
_BRAIN_BREAKS = ("stream_losses", "subscribe_failures")


@dataclass(frozen=True)
class _Delta:
    ms: int
    kind: str
    rooms: dict


def _room(a, b, ms):
    reason = health._room_edge("covered", a, b)
    if reason != "covered":
        return reason, None
    guard = health.GuardExposure()
    faults = health.SignalFaults()
    guard.observe(reason, ms, a, b)
    faults.observe(reason, ms, a, b)
    if any(b[k] == health.MAX_UINT for k in health.MIC):
        return "saturated", None
    if guard.counter_breaks or faults.counter_breaks:
        return "counter_break", None
    if not guard.intervals:
        return "missing_guard", None
    if not all(
        health._fresh(mic)
        and mic["age_ms"] < EXPIRES_MS
        and mic["signal"]
        and not mic["bad"]
        for mic in (a, b)
    ):
        return "unhealthy", None
    if faults.flagged_ms or any(a[k] != b[k] for k in ("recoveries", "failed")):
        return "device_fault", None
    # guard_frames is the number of vetoed crossings, not the denominator.
    n = sum(guard.totals[s] for s in health.GUARD_STATES)
    captured = b["frames"] - a["frames"]
    if abs(n - captured) > 1 or any(abs(c * 80 - ms) > 320 for c in (n, captured)):
        return "frame_cadence", None
    return None, dict(
        frames=n,
        voice_frames=sum(guard.totals[s + "_voice"] for s in health.GUARD_STATES),
        **{k: b[k] - a[k] for k in (*_EVENTS, "playback_frames")},
    )


def _delta(a, b, legacy):
    edge, ms = health._edge(a, b, health.DEFAULT_GAP_MS, Counter())
    if edge != "covered":
        return _Delta(ms, edge, {})
    # Validate all measurable guard and fault deltas even if another room
    # or a service would already exclude this interval.
    rooms = {}
    cut = None
    for name in health.ROOMS:
        reason, rooms[name] = _room(a["rooms"].get(name), b["rooms"].get(name), ms)
        cut = cut or reason
    if not 9000 <= ms <= 11000:
        return _Delta(ms, "cadence", {})
    if any(abs(b[k] - a[k] - ms) > 1000 for k in ("audio_ms", "brain_ms")):
        return _Delta(ms, "uptime", {})
    if not all(
        row["audio_state"] == row["brain_state"] == 1
        and row["connected"]
        and row["listeners"] == 1
        for row in (a, b)
    ):
        return _Delta(ms, "path", {})
    for service, counters in (("audio", _AUDIO_BREAKS), ("brain", _BRAIN_BREAKS)):
        if health.MAX_UINT in b[service].values():
            return _Delta(ms, "saturated", {})
        if any(a[service][k] != b[service][k] for k in counters):
            return _Delta(ms, "interrupted", {})
    if cut:
        return _Delta(ms, cut, {})
    flags = {"signal_faults" in m for row in (a, b) for m in row["rooms"].values()}
    if len(flags) != 1:
        return _Delta(ms, "mixed_signal_faults", {})
    if False in flags:
        return (
            _Delta(ms, "legacy", rooms)
            if legacy
            else _Delta(ms, "missing_signal_faults", {})
        )
    return _Delta(ms, "strict", rooms)


class _Totals:
    def __init__(self):
        self.ms = self.intervals = 0
        keys = (
            *_EVENTS,
            "frames",
            "voice_frames",
            *_QUIET,
            *(k + "_ms" for k in _QUIET),
        )
        self.rooms = {name: dict.fromkeys(keys, 0) for name in health.ROOMS}

    def add(self, center, context):
        self.ms += center.ms
        self.intervals += 1
        active = {
            name
            for d in context
            for name, counts in d.rooms.items()
            if counts["voice_frames"]
        }
        for name, counts in center.rooms.items():
            room = self.rooms[name]
            for key in (*_EVENTS, "frames", "voice_frames"):
                room[key] += counts[key]
            for key, quiet in zip(
                _QUIET, (name not in active, not active), strict=True
            ):
                if quiet:
                    room[key] += counts["detected"]
                    room[key + "_ms"] += center.ms

    def report(self):
        rooms = {}
        for name, room in self.rooms.items():
            rooms[name] = room | {
                k + "_per_hour": round(room[k] * 3_600_000 / self.ms, 6)
                if self.ms
                else None
                for k in (*_EVENTS, *_QUIET)
            }
        return dict(intervals=self.intervals, observed_ms=self.ms, rooms=rooms)


class _Stratum:
    def __init__(self):
        self.comparable = _Totals()
        self.windows = _Totals()
        self.no_playback_block = _Totals()
        self.lost = {
            reason: dict(
                intervals=0, observed_ms=0, detected=dict.fromkeys(health.ROOMS, 0)
            )
            for reason in ("edge", "gap")
        }

    def accept(self, left, center, right):
        self.comparable.add(center, (center,))
        if left is None or right is None:
            loss = self.lost["edge"]
        elif left.kind != center.kind or right.kind != center.kind:
            loss = self.lost["gap"]
        else:
            context = left, center, right
            self.windows.add(center, context)
            if not any(c["playback_frames"] for d in context for c in d.rooms.values()):
                self.no_playback_block.add(center, context)
            return
        loss["intervals"] += 1
        loss["observed_ms"] += center.ms
        for name, room in center.rooms.items():
            loss["detected"][name] += room["detected"]

    def report(self, name):
        return dict(
            signal_faults="present" if name == "strict" else "absent",
            comparable=self.comparable.report(),
            windows=self.windows.report(),
            no_playback_block=self.no_playback_block.report(),
            lost=self.lost,
        )


def summarize(stream: BinaryIO, *, include_legacy: bool = False) -> dict:
    """Consumir un prefijo. Los vecinos condicionan el centro, nunca se le suman."""
    if type(include_legacy) is not bool:
        raise ValueError("include_legacy")
    try:
        return _summary(stream, include_legacy)
    except (KeyError, ValueError, RecursionError):
        # A JSON or UTF-8 decoder exception could retain the source line.
        pass
    raise ValueError("invalid_watch_audio_v1")


def _summary(stream, include_legacy):
    strata = {"strict": _Stratum()}
    if include_legacy:
        strata["legacy"] = _Stratum()
    excluded = {}
    elapsed = 0
    previous = left = center = None
    for n, row in enumerate(health._records(stream), 1):
        if previous is not None:
            right = _delta(previous, row, include_legacy)
            elapsed += right.ms
            if right.kind not in strata:
                cut = excluded.setdefault(right.kind, dict(intervals=0, observed_ms=0))
                cut["intervals"] += 1
                cut["observed_ms"] += right.ms
            if center is not None and center.kind in strata:
                strata[center.kind].accept(left, center, right)
            left, center = center, right
        previous = row
    if center is not None and center.kind in strata:
        strata[center.kind].accept(left, center, None)
    return dict(
        schema="nexa-wake-context-v1",
        polls=n,
        elapsed_ms=elapsed,
        excluded=excluded,
        **{name: group.report(name) for name, group in strata.items()},
    )
