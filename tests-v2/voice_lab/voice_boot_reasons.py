"""HF14-S. Attribute exclusions of the existing voice_boot check, offline.

All counts refer to adjacent poll pairs, never to commands, seconds of downtime
or the identity of a listener. A reason is counted at most once per pair, even
when seen at both endpoints or in multiple rooms. No output grants readiness.
"""

from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations, pairwise

import voice_boot as boot
import voice_health as health


class _Counts:
    """Marginals, single-cause pairs and the upper triangle of co-occurrences."""

    def __init__(self):
        self.reasons = Counter(dict.fromkeys(health.SIGNAL_FAULTS, 0))
        self.only = self.reasons.copy()
        self.overlap = defaultdict(Counter)
        self.affected = self.multiple = 0

    def add(self, causes):
        if causes:
            self.affected += 1
            self.reasons.update(sorted(causes))
            if len(causes) == 1:
                self.only.update(causes)
            else:
                self.multiple += 1
                for a, b in combinations(sorted(causes), 2):
                    self.overlap[a][b] += 1

    def report(self):
        return dict(
            affected=self.affected,
            multiple=self.multiple,
            reasons=dict(self.reasons),
            only=dict(self.only),
            overlap={a: dict(counts) for a, counts in self.overlap.items()},
        )


def _system(before, after):
    breaks = Counter()
    edge, dt = health._edge(before, after, boot.MAX_GAP_MS, breaks)
    continuous = edge == "covered" and dt >= boot.MIN_GAP_MS
    causes = set(breaks)
    if dt < boot.MIN_GAP_MS:
        causes.add("short_gap")
    elif dt > boot.MAX_GAP_MS:
        causes.add("long_gap")
    if edge == "poll_error":
        return causes | {"poll_error"}, False, False

    # _edge reports regressions and possible restarts. Equal uptimes also
    # fail _stable even when both exceed the elapsed time.
    advancing = True
    for service in ("audio", "brain"):
        key = service + "_ms"
        if after[key] == before[key]:
            causes.add(service + "_clock_stalled")
            advancing = False
        if before[service + "_state"] != 1 or after[service + "_state"] != 1:
            causes.add(service + "_not_ok")
    for row in (before, after):
        if not row["connected"]:
            causes.add("disconnected")
        if row["listeners"] != 1:
            causes.add("no_listener" if not row["listeners"] else "multiple_listeners")
    usable = continuous and advancing
    if usable:
        previous = boot._counters(before)
        for name, count in boot._counters(after).items():
            if count == health.MAX_UINT:
                causes.add(name + "_saturated")
            elif count > previous[name]:
                causes.add(name)
    return causes, continuous, usable


def _faults(old, new, causes):
    """A reset is not an increment, even if a different flag rose with it."""
    a, b = old["signal_faults"], new["signal_faults"]
    if health._regressed(a, b, health.SIGNAL_FAULTS):
        causes.add("fault_reset")
        return False
    delta = {k: b[k] - a[k] for k in health.SIGNAL_FAULTS}
    try:
        # Individually valid v1 totals can still imply more affected frames
        # than were received. Preserve the failed pair without crediting flags.
        health._fault_counts(delta, new["frames"] - old["frames"])
    except ValueError:
        causes.add("inconsistent_fault_delta")
        return False
    causes.update(k for k, n in delta.items() if n)
    return True


def _fresh(mic):
    return health._fresh(mic) and mic["age_ms"] < boot.EXPIRES_MS


def _room(old, new, usable):
    edge = health._room_edge("covered", old, new)
    if edge in ("missing", "muted", "mute_boundary"):
        return {edge}, False, False
    causes = set()
    for mic in (old, new):
        if mic["state"] != 2:
            causes.add("state_" + health.STATES[mic["state"]])
        if mic["stale"]:
            causes.add("stale")
        if mic["age_ms"] is None:
            causes.add("unknown_age")
        elif mic["age_ms"] >= boot.EXPIRES_MS:
            causes.add("expired")
        if not mic["frames"]:
            causes.add("no_frames")
        # A missing or stale reading cannot establish a zero signal.
        if _fresh(mic) and not mic["signal"]:
            causes.add("no_signal")
        if mic["bad"]:
            causes.add("playback_degraded")
        if "signal_faults" not in mic:
            causes.add("missing_faults")

    if not usable:
        return causes, False, False
    if edge != "covered":
        return causes | {"room_counter_reset"}, False, False
    for k in ("dropped", "recoveries"):
        if new[k] > old[k]:
            causes.add(k + "_saturated" if new[k] == health.MAX_UINT else k)
    if new["frames"] == health.MAX_UINT:
        return causes | {"frames_saturated"}, False, False
    if new["frames"] == old["frames"]:
        causes.add("frames_stalled")
    valid = "missing_faults" not in causes and _faults(old, new, causes)
    advancing = new["frames"] > old["frames"]
    return causes, valid and advancing, advancing and _fresh(old) and _fresh(new)


def _polls(series, errors):
    # An error in the middle interrupts two pairs but is only one failed poll.
    for row in health._records(BytesIO(series)):
        if "error" in row:
            errors[row.get("cause", "unspecified")] += 1
        yield row


def _assess(series):
    overall, system = _Counts(), _Counts()
    rooms = {name: _Counts() for name in health.ROOMS}
    covered, exclusive, shared = Counter(), Counter(), Counter()
    fresh, flagged = Counter(), Counter()
    context = dict.fromkeys(("capture_xruns", "ring_overruns", "watchdog_reboots"), 0)
    confirmed = interrupted = clock = single = joint = pairs = 0
    errors = Counter()
    for prev, now in pairwise(_polls(series, errors)):
        pairs += 1
        global_causes, continuous, usable = _system(prev, now)
        interrupted += not continuous
        clock += usable
        # The original check is the only oracle. A new unexplained veto or
        # spurious cause must fail this diagnosis, never silently reclassify it.
        passed = (
            continuous
            and boot._eligible(prev)
            and boot._eligible(now)
            and boot._stable(prev, now)
        )
        confirmed += passed
        system.add(global_causes)
        causes = global_causes.copy()
        affected = []
        if usable:
            # These are telemetry, not additional conditions in voice_boot.
            for k in context:
                context[k] += prev["audio"][k] < now["audio"][k] < health.MAX_UINT
        if "poll_error" not in causes:
            for name, counts in rooms.items():
                local, observed, advancing = _room(
                    prev["rooms"].get(name), now["rooms"].get(name), usable
                )
                covered[name] += observed
                if advancing:
                    fresh[name] += 1
                    flagged[name] += not local.isdisjoint(health.SIGNAL_FAULTS)
                if local:
                    affected.append(name)
                    counts.add(local)
                    causes.update(local)
        health._check(passed == (not causes))
        overall.add(causes)
        if causes == {"near_zero"}:
            if len(affected) == 1:
                exclusive[affected[0]] += 1
                single += 1
            else:
                shared.update(affected)
                joint += 1

    return dict(
        polls=pairs + 1,
        errors=sum(errors.values()),
        error_polls=dict(errors),
        pairs=pairs,
        confirmed=confirmed,
        excluded=pairs - confirmed,
        interrupted_intervals=interrupted,
        clock_covered=clock,
        near_zero_only=single + joint,
        near_zero_only_one_room=single,
        near_zero_only_shared=joint,
        transport_context=context,
        **overall.report(),
        system=system.report(),
        rooms={
            name: dict(
                **counts.report(),
                fault_pairs=covered[name],
                fresh_advancing_pairs=fresh[name],
                fresh_advancing_with_fault=flagged[name],
                exclusive_near_zero=exclusive[name],
                shared_near_zero_only=shared[name],
            )
            for name, counts in rooms.items()
        },
    )


def assess(series: bytes) -> dict:
    """Summarize one v1 series using its fixed room labels and numeric counts.

    only.near_zero is local to each scope. exclusive_near_zero requires that
    room to be the sole failing room and the system to have no veto. Shared
    counts are per participating room but count once across the house.
    clock_covered also requires advancing service clocks. fault_pairs demands
    a comparable room, positive frame advance and consistent fault deltas.
    Fresh advancing pairs have fresh endpoints and increasing frames, even
    when fault counters are missing. They do not establish usable speech.
    """
    try:
        return _assess(series)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("invalid voice boot evidence") from None
