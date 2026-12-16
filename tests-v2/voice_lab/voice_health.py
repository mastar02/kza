"""Resumir una sesión JSONL de la sonda pasiva de voz sin acceder a servicios."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from contextlib import nullcontext
from statistics import median
from typing import BinaryIO

ROOMS = ("escritorio", "living", "cocina", "hall")
STATES = ("unspecified", "waiting", "receiving", "recovering", "muted", "offline")
HEALTH = ("unspecified", "ok", "degraded", "unavailable")
AUDIO = (
    "capture_xruns",
    "ring_overruns",
    "watchdog_reboots",
    "capture_zero_runs",
    "capture_dc_runs",
    "capture_repeated_runs",
    "capture_clipping_runs",
    "utterances_dropped",
    "utterances_lagged",
    "playbacks_failed",
)
BRAIN = (
    "stream_losses",
    "subscribe_failures",
    "voice_admitted",
    "voice_rejected",
    "unverified_wake",
    "voice_failed",
    "queue_full",
    "invalid_audio",
    "duplicate_captures",
    "stale_captures",
)
MIC = (
    "frames",
    "recoveries",
    "failed",
    "detected",
    "silent",
    "incomplete",
    "yielded",
    "selected",
    "published",
    "dropped",
    "recovered",
    "guard_frames",
    "playback_frames",
)
FLAGS = ("stale", "signal", "bad")
CAUSES = (
    "audio_rpc",
    "microphones_rpc",
    "brain_rpc",
    "payload",
    "restart",
    "transport",
)
ROOM_KEYS = {*MIC, *FLAGS, "state", "age_ms"}
SIGNAL_FAULTS = ("clipping", "frozen", "near_zero")
GUARD_STATES = ("normal", "strict", "cooldown")
GUARD = (
    "normal",
    "strict",
    "cooldown",
    "strict_blocked",
    "cooldown_blocked",
    "strict_blocked_voice",
    "cooldown_blocked_voice",
    "normal_voice",
    "strict_voice",
    "cooldown_voice",
)
SUCCESS = {
    "v",
    "ms",
    "audio_ms",
    "brain_ms",
    "audio_state",
    "brain_state",
    "listeners",
    "connected",
    "rooms",
    "audio",
    "brain",
}
MAX_ROWS = 8641
MAX_BYTES = 16384
MAX_UINT = (1 << 64) - 1
DEFAULT_GAP_MS = 15000


def _check(condition):
    if not condition:
        raise ValueError


def _unique(pairs):
    item = dict(pairs)
    _check(len(pairs) == len(item))
    return item


def _uint(x, limit=MAX_UINT):
    return type(x) is int and 0 <= x <= limit


def _guard_counts(g, total):
    _check(
        type(g) is dict and g.keys() == set(GUARD) and all(_uint(n) for n in g.values())
    )
    _check(min(MAX_UINT, g["strict_blocked"] + g["cooldown_blocked"]) == total)
    for state in GUARD_STATES:
        n, voice = g[state], g[state + "_voice"]
        blocked = g.get(state + "_blocked", 0)
        both = g.get(state + "_blocked_voice", 0)
        _check(both <= min(voice, blocked) and max(voice, blocked) <= n)
        _check(n == MAX_UINT or voice + blocked - both <= n)


def _fault_counts(counts, frames):
    _check(
        type(counts) is dict
        and counts.keys() == set(SIGNAL_FAULTS)
        and all(_uint(x) and x <= frames for x in counts.values())
        and (frames == MAX_UINT or counts["clipping"] + counts["near_zero"] <= frames)
    )


def _validate(row):
    _check(type(row) is dict and _uint(row["v"]) and row["v"] == 1 and _uint(row["ms"]))
    if "error" in row:
        _check(row["error"] is True and row.keys() <= {"v", "ms", "error", "cause"})
        if "cause" in row:
            _check(type(row["cause"]) is str and row["cause"] in CAUSES)
        return
    _check(
        row.keys() == SUCCESS
        and type(row["connected"]) is bool
        and _uint(row["listeners"], 2**32 - 1)
    )
    for name, keys in (("audio", AUDIO), ("brain", BRAIN)):
        stats = row[name]
        _check(
            _uint(row[name + "_ms"])
            and _uint(row[name + "_state"], 3)
            and type(stats) is dict
            and stats.keys() == set(keys)
            and all(_uint(v) for v in stats.values())
        )
    rooms = row["rooms"]
    _check(type(rooms) is dict and rooms.keys() <= set(ROOMS))
    for mic in rooms.values():
        _check(
            type(mic) is dict
            and ROOM_KEYS <= mic.keys() <= ROOM_KEYS | {"guard", "signal_faults"}
            and _uint(mic["state"], 5)
            and (mic["age_ms"] is None or _uint(mic["age_ms"]))
            and all(type(mic[k]) is bool for k in FLAGS)
            and all(_uint(mic[k]) for k in MIC)
        )
        if "guard" in mic:
            _guard_counts(mic["guard"], mic["guard_frames"])
            _check(any(mic["guard"][s] for s in GUARD_STATES))
        if "signal_faults" in mic:
            _fault_counts(mic["signal_faults"], mic["frames"])


def _records(f: BinaryIO):
    last = -1
    for i, line in enumerate(iter(lambda: f.readline(MAX_BYTES + 1), b"")):
        _check(i < MAX_ROWS and len(line) <= MAX_BYTES)
        row = json.loads(line.decode("utf8"), object_pairs_hook=_unique)
        _validate(row)
        _check(row["ms"] > last)
        last = row["ms"]
        yield row
    _check(last >= 0)


def _pct(n, d):
    return round(100 * n / d, 4) if d else None


def _stats(values):
    values = sorted(values)
    n = len(values)
    return dict(
        n=n,
        median=median(values) if n else None,
        **{f"p{q}": values[(n * q - 1) // 100] if n else None for q in (50, 95, 99)},
        max=values[-1] if n else None,
    )


class Episodes:
    """Bracket contiguous bad observations. A break can never prove restoration."""

    def __init__(self):
        self.good = self.start = self.detected = self.last = None
        self.left_censored = 0
        self.cuts = Counter()
        self.open_spans, self.restored_spans = [], []
        self.detected_spans = []
        self.lower, self.upper = [], []
        self.since_detection, self.bracket = [], []

    def observe(self, ms, bad, interval_start=None):
        if bad:
            if self.start is None:
                self.start = ms if interval_start is None else interval_start
                self.detected = ms
                self.left_censored += self.good is None
            self.last = ms
            return
        if self.start is not None:
            self.restored_spans.append(self.last - self.start)
            self.detected_spans.append(self.last - self.detected)
            self.since_detection.append(ms - self.detected)
            self.bracket.append(ms - self.last)
            if self.good is not None:
                self.lower.append(self.last - self.start)
                self.upper.append(ms - self.good)
            self.start = None
        self.good = ms

    def cut(self, reason):
        if self.start is not None:
            self.cuts[reason] += 1
            self.open_spans.append(self.last - self.start)
        self.start = self.good = None

    def report(self):
        self.cut("end")
        restored = len(self.bracket)
        return dict(
            episodes=restored + len(self.open_spans),
            restored=restored,
            left_censored=self.left_censored,
            right_censored=len(self.open_spans),
            cuts=dict(self.cuts),
            observed_span_ms=_stats(self.open_spans + self.restored_spans),
            censored_observed_span_ms=_stats(self.open_spans),
            first_bad_to_last_bad_ms=_stats(self.detected_spans),
            first_bad_to_good_ms=_stats(self.since_detection),
            last_bad_to_good_ms=_stats(self.bracket),
            bounded_duration_lower_ms=_stats(self.lower),
            bounded_duration_upper_ms=_stats(self.upper),
        )


class Intervals:
    """Partition elapsed time. Never count a broken edge as observed downtime."""

    def __init__(self):
        self.n, self.ms = Counter(), Counter()
        self.segments = 0
        self.gaps, self.pending = [], 0

    def add(self, reason, dt, eligible):
        if dt:
            self.n[reason] += 1
            self.ms[reason] += dt
        if eligible and reason != "covered":
            self.segments += 1
        excluded = reason in ("muted", "mute_boundary")
        if reason != "covered" and not excluded:
            self.pending += dt
        if (eligible or excluded) and self.pending:
            self.gaps.append(self.pending)
            self.pending = 0

    def report(self):
        covered = self.ms["covered"]
        excluded = self.ms["muted"] + self.ms["mute_boundary"]
        unknown = sum(self.ms.values()) - covered - excluded
        return dict(
            segments=self.segments,
            covered_ms=covered,
            mute_excluded_ms=excluded,
            unobserved_ms=unknown,
            unobserved_gaps_ms=_stats(
                self.gaps + ([self.pending] if self.pending else [])
            ),
            covered_pct_excluding_mute=_pct(covered, covered + unknown),
            n=dict(self.n),
            ms=dict(self.ms),
        )


def _regressed(a, b, keys):
    return any(b[k] < a[k] for k in keys)


def _accumulate(totals, a, b):
    for k in totals:
        totals[k] += b[k] - a[k]


def _edge(prev, now, limit, breaks):
    if prev is None:
        return "start", 0
    dt = now["ms"] - prev["ms"]
    if "error" in prev or "error" in now:
        return "poll_error", dt
    reasons = []
    for name, keys in (("audio", AUDIO), ("brain", BRAIN)):
        uptime = name + "_ms"
        if now[uptime] < prev[uptime]:
            breaks[name + "_uptime_regression"] += 1
            reasons.append("restart")
        elif now[uptime] < dt:
            # Start times of the requests are not exact server sample times.
            breaks[name + "_short_uptime"] += 1
            reasons.append("possible_restart")
        if _regressed(prev[name], now[name], keys):
            breaks[name + "_counter_regression"] += 1
            reasons.append("counter_reset")
    if dt > limit:
        return "long_gap", dt
    for reason in ("restart", "possible_restart", "counter_reset"):
        if reason in reasons:
            return reason, dt
    return "covered", dt


def _room_edge(reason, before, now):
    if reason != "covered":
        return reason
    if before is None or now is None:
        return "missing"
    if before["state"] == 4 or now["state"] == 4:
        return "muted" if before["state"] == now["state"] else "mute_boundary"
    return "counter_reset" if _regressed(before, now, MIC) else "covered"


class GuardExposure:
    """Counters are sampled at audio cadence, not inferred from polling time."""

    def __init__(self):
        self.seen = False
        self.observed_ms = self.intervals = self.counter_breaks = 0
        self.totals = dict.fromkeys(GUARD, 0)

    def observe(self, reason, dt, before, now):
        if now is not None and "guard" in now:
            self.seen = True
        if reason != "covered" or "guard" not in before or "guard" not in now:
            return
        a, b = before["guard"], now["guard"]
        if (
            _regressed(a, b, GUARD)
            or MAX_UINT in b.values()
            or now["guard_frames"] == MAX_UINT
        ):
            self.counter_breaks += 1
            return
        delta = {k: b[k] - a[k] for k in GUARD}
        _guard_counts(delta, now["guard_frames"] - before["guard_frames"])
        self.intervals += 1
        self.observed_ms += dt
        _accumulate(self.totals, a, b)

    def report(self):
        if not self.seen:
            return None
        g = self.totals
        frames = sum(g[s] for s in GUARD_STATES)
        voice = sum(g[s + "_voice"] for s in GUARD_STATES)
        return dict(
            intervals=self.intervals,
            observed_ms=self.observed_ms,
            counter_breaks=self.counter_breaks,
            frames=frames,
            voice_frames=voice,
            states={
                s: dict(
                    frames=g[s],
                    pct=_pct(g[s], frames),
                    voice_frames=g[s + "_voice"],
                    voice_pct=_pct(g[s + "_voice"], voice),
                    blocked_frames=g.get(s + "_blocked", 0),
                    blocked_voice_frames=g.get(s + "_blocked_voice", 0),
                )
                for s in GUARD_STATES
            },
        )


def _fresh(mic):
    return (
        mic["state"] == 2
        and not mic["stale"]
        and mic["age_ms"] is not None
        and mic["frames"] > 0
    )


class SignalFaults:
    """Observed faults per frame, and separately, intervals with no new fault."""

    def __init__(self):
        self.seen = False
        self.frames = self.intervals = self.counter_breaks = 0
        self.observed_ms = self.flagged_ms = self.unflagged_signal_ms = 0
        self.totals = dict.fromkeys(SIGNAL_FAULTS, 0)
        self.affected = dict.fromkeys(SIGNAL_FAULTS, 0)

    def observe(self, reason, dt, before, now):
        if now is not None and "signal_faults" in now:
            self.seen = True
        if (
            reason != "covered"
            or "signal_faults" not in before
            or "signal_faults" not in now
        ):
            return
        a, b = before["signal_faults"], now["signal_faults"]
        if (
            _regressed(a, b, SIGNAL_FAULTS)
            or MAX_UINT in b.values()
            or now["frames"] == MAX_UINT
        ):
            self.counter_breaks += 1
            return
        n = now["frames"] - before["frames"]
        delta = {k: b[k] - a[k] for k in SIGNAL_FAULTS}
        _fault_counts(delta, n)
        self.frames += n
        self.intervals += 1
        self.observed_ms += dt
        for name, count in delta.items():
            self.totals[name] += count
            self.affected[name] += count > 0
        # A positive delta somewhere between two polls is not a duration.
        # Count the whole interval as affected once, even for overlapping flags.
        if any(delta.values()):
            self.flagged_ms += dt
        elif (
            n and _fresh(before) and _fresh(now) and before["signal"] and now["signal"]
        ):
            self.unflagged_signal_ms += dt

    def report(self):
        if not self.seen:
            return None
        return dict(
            counter_breaks=self.counter_breaks,
            frames=self.frames,
            intervals=self.intervals,
            observed_ms=self.observed_ms,
            flagged_intervals_ms=self.flagged_ms,
            fresh_signal_without_flag_ms=self.unflagged_signal_ms,
            fresh_signal_without_flag_pct=_pct(
                self.unflagged_signal_ms, self.observed_ms
            ),
            affected_intervals=self.affected,
            deltas=self.totals,
            frame_pct={k: _pct(v, self.frames) for k, v in self.totals.items()},
        )


class Room:
    def __init__(self):
        self.previous = None
        self.intervals = Intervals()
        self.age, self.fresh_age = [], []
        self.states = dict.fromkeys(STATES, 0)
        self.polls = dict.fromkeys(
            (
                "poll_error",
                "missing",
                "muted",
                "eligible",
                "stale",
                "unknown_age",
                "fresh",
                "fresh_null_signal",
                "fresh_signal_path",
                "playback_degraded",
            ),
            0,
        )
        self.deltas = dict.fromkeys(MIC, 0)
        self.guard = GuardExposure()
        self.faults = SignalFaults()
        self.flat_ms = self.flat_n = self.advanced_null = 0
        self.fresh_advancing_ms = self.signal_advancing_ms = 0
        self.capture = Episodes()
        self.frames = Episodes()
        self.signal = Episodes()

    def observe(self, row, name, edge, dt):
        now = row.get("rooms", {}).get(name)
        before, self.previous = self.previous, now
        reason = _room_edge(edge, before, now)
        self.guard.observe(reason, dt, before, now)
        self.faults.observe(reason, dt, before, now)
        p, ms = self.polls, row["ms"]
        if now is not None:
            self.states[STATES[now["state"]]] += 1
        excluded = (
            "poll_error"
            if "error" in row
            else "missing"
            if now is None
            else "muted"
            if now["state"] == 4
            else None
        )
        self.intervals.add(reason, dt, not excluded)
        if reason != "covered":
            for episodes in (self.capture, self.frames, self.signal):
                episodes.cut(reason)
        if excluded:
            p[excluded] += 1
            return
        p["eligible"] += 1
        age = now["age_ms"]
        p["stale"] += now["stale"]
        p["unknown_age"] += age is None
        p["playback_degraded"] += now["bad"]
        if age is not None:
            self.age.append(age)
        fresh = _fresh(now)
        self.capture.observe(ms, not fresh)
        if fresh:
            p["fresh"] += 1
            self.fresh_age.append(age)
            p["fresh_null_signal"] += not now["signal"]
            p["fresh_signal_path"] += (
                now["signal"] and row["connected"] and row["listeners"] > 0
            )
            self.signal.observe(ms, not now["signal"])
        else:
            self.signal.cut("not_fresh")
        if reason == "covered":
            _accumulate(self.deltas, before, now)
            flat = now["frames"] == before["frames"]
            self.frames.observe(ms, flat, interval_start=ms - dt)
            if flat:
                self.flat_n += 1
                self.flat_ms += dt
            elif fresh:
                self.advanced_null += not now["signal"]
                if _fresh(before):
                    self.fresh_advancing_ms += dt
                    if before["signal"] and now["signal"]:
                        self.signal_advancing_ms += dt

    def report(self):
        p = self.polls
        covered = self.intervals.ms["covered"]
        # Unknown polls cannot certify the path. Exclude only observed pauses.
        nonmuted = p["eligible"] + p["poll_error"] + p["missing"]
        return dict(
            polls=p,
            states=self.states,
            age_ms=_stats(self.age),
            fresh_age_ms=_stats(self.fresh_age),
            fresh_pct=_pct(p["fresh"], p["eligible"]),
            fresh_signal_path_pct=_pct(p["fresh_signal_path"], p["eligible"]),
            verified_path_pct_excluding_mute=_pct(p["fresh_signal_path"], nonmuted),
            intervals=self.intervals.report(),
            advancing_ms=covered - self.flat_ms,
            no_advance_ms=self.flat_ms,
            advancing_pct_of_covered_ms=_pct(covered - self.flat_ms, covered),
            fresh_advancing_ms=self.fresh_advancing_ms,
            fresh_advancing_pct_of_covered_ms=_pct(self.fresh_advancing_ms, covered),
            fresh_signal_advancing_ms=self.signal_advancing_ms,
            no_advance_intervals=self.flat_n,
            advanced_fresh_null_signal_intervals=self.advanced_null,
            deltas=self.deltas,
            guard=self.guard.report(),
            **({"signal_faults": self.faults.report()} if self.faults.seen else {}),
            not_fresh=self.capture.report(),
            no_advance=self.frames.report(),
            fresh_null_signal=self.signal.report(),
        )


def summarize(stream: BinaryIO, max_gap_ms: int = DEFAULT_GAP_MS) -> dict:
    _check(_uint(max_gap_ms) and max_gap_ms > 0)
    intervals, issues = Intervals(), Counter()
    rooms = {name: Room() for name in ROOMS}
    services = {
        k: dict(states=dict.fromkeys(HEALTH, 0), deltas=dict.fromkeys(keys, 0))
        for k, keys in (("audio", AUDIO), ("brain", BRAIN))
    }
    path = dict.fromkeys(
        (
            "eligible",
            "no_listener",
            "multiple_listeners",
            "not_connected",
            "both_missing",
        ),
        0,
    )
    errors, listeners, stream_down = Episodes(), Episodes(), Episodes()
    gaps, oversized = [], []
    previous = None
    failed = 0
    causes = dict.fromkeys((*CAUSES, "unspecified"), 0)
    for n, row in enumerate(_records(stream), 1):
        edge, dt = _edge(previous, row, max_gap_ms, issues)
        if dt:
            gaps.append(dt)
        if dt > max_gap_ms:
            oversized.append(dt)
            errors.cut("long_gap")
        bad = "error" in row
        intervals.add(edge, dt, not bad)
        errors.observe(row["ms"], bad)
        failed += bad
        if bad:
            causes[row.get("cause", "unspecified")] += 1
        for name, room in rooms.items():
            room.observe(row, name, edge, dt)
        if edge != "covered":
            listeners.cut(edge)
            stream_down.cut(edge)
        if not bad:
            for name, stats in services.items():
                stats["states"][HEALTH[row[name + "_state"]]] += 1
                if edge == "covered":
                    _accumulate(stats["deltas"], previous[name], row[name])
            if any(m["state"] != 4 for m in row["rooms"].values()):
                absent, disconnected = row["listeners"] == 0, not row["connected"]
                path["eligible"] += 1
                path["no_listener"] += absent
                path["multiple_listeners"] += row["listeners"] > 1
                path["not_connected"] += disconnected
                path["both_missing"] += absent and disconnected
                listeners.observe(row["ms"], absent)
                stream_down.observe(row["ms"], disconnected)
            else:
                listeners.cut("no_active_room")
                stream_down.cut("no_active_room")
        previous = row
    return dict(
        schema="nexa-voice-health-summary-v1",
        max_gap_ms=max_gap_ms,
        polls=dict(
            total=n,
            ok=n - failed,
            failed=failed,
            error_causes=causes,
            elapsed_ms=sum(gaps),
            gaps_ms=_stats(gaps),
            long_gaps_ms=_stats(oversized),
            errors=errors.report(),
        ),
        intervals=intervals.report(),
        breaks=dict(issues),
        **services,
        path=dict(
            polls=path,
            no_listener=listeners.report(),
            not_connected=stream_down.report(),
        ),
        rooms={name: room.report() for name, room in rooms.items()},
    )


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Opciones inválidas. Consultá --help.\n")


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("file", help="Ruta JSONL o - para la entrada estándar")
    parser.add_argument(
        "--max-gap-ms",
        type=int,
        default=DEFAULT_GAP_MS,
        help="Máximo entre sondeos consecutivos, en ms (15000 por defecto)",
    )
    args = parser.parse_args(argv)
    try:
        with (
            nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb")
        ) as f:
            report = summarize(f, args.max_gap_ms)
    except (OSError, ValueError, KeyError, RecursionError):
        print("No se pudo validar la sesión de salud de voz.", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
