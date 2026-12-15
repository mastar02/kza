"""A single online acoustic gate. No clip offsets, IDs, closures or labels."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import causal_cover_stream as live
import rebind_reads as binder
from experiment import require


@dataclass(frozen=True, slots=True)
class Pulse:
    ordinary: bool
    probe: bool
    vad: bool
    voiced: bool
    blank: bool
    quiet: bool


def pulse(frame):
    require(frame.signal is not None, "missing_signal")
    vad, rms = frame.signal
    p, b, m = frame.primary, frame.bank, frame.merged
    require(
        all(binder.timing(x) and x <= 1 for x in (p, b, m, vad, rms))
        and (m == b or m > b and m >= binder.PROBE_MIN),
        "invalid_acoustic_frame",
    )
    ordinary = any(live.crossed(p, b))
    # The authenticated cache proves the H90 max rule. A masked probe
    # necessarily coincides with an ordinary hit, which always has priority.
    probe = m > b
    activity = vad >= live.VAD
    return Pulse(
        ordinary,
        probe,
        activity,
        activity and rms >= live.MIN_RMS,
        rms == 0,
        not (ordinary or probe or activity) and 0 < rms < live.MIN_RMS,
    )


@dataclass(frozen=True, slots=True)
class Event:
    result: str = ""
    wait: int = 0  # frames from this crossing to the expected trigger
    armed_after: int = 0  # frames since this lock, including the last quiet one


NONE = Event()


def observe(pulses):
    """Yield one decision per pulse. A lock starts at boot or on consumption."""
    lock, since, quiet = "cold", -1, 0
    history = deque(maxlen=live.HISTORY)
    for i, f in enumerate(pulses):
        event = NONE
        if f.ordinary or f.blank or f.probe:
            if not lock:
                since = i
            quiet = 0
            if f.ordinary:
                lock = "ordinary"
                event = Event(lock)
            elif f.blank:
                lock = "blank"
                event = Event(lock)
            elif lock:
                event = Event("blocked_" + lock)
            else:
                lock = "spent"
                if any(history):
                    elapsed = len(history) - history.index(True)
                    event = Event("reserved", min(10, max(3, 18 - elapsed)))
                else:
                    event = Event("no_prior_vad")
        elif lock:
            quiet = quiet + 1 if f.quiet else 0
            if quiet == live.TAIL:
                event = Event(armed_after=i - since)
                lock = ""
        history.append(f.vad)
        yield event
