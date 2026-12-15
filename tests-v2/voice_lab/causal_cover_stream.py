"""Audio-time selector. The stream has no final counters, wall times or labels."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import name_cover as base
import rebind_reads as binder
from experiment import require

FRAME = base.FRAME
HISTORY = base.PREROLL
TAIL = 24
MAX_POST_SAMPLES = 5 * 16000
MAX_POST_FRAMES = (MAX_POST_SAMPLES + FRAME - 1) // FRAME
VAD = base.native_score(0.35)
MIN_RMS = base.native_score(0.002)
READY = ("quiet_prefix", "needs_terminal_certificate")


@dataclass(frozen=True, slots=True)
class Close:
    start: int
    end: int
    kind: int
    score: float
    cut: bool


@dataclass(frozen=True, slots=True)
class Frame:
    primary: float
    bank: float
    merged: float
    ends: tuple[Close, ...] = ()
    signal: tuple[float, float] | None = None  # VAD, RMS from this frame


@dataclass(frozen=True, slots=True)
class Resolution:
    reason: str
    frame: int
    first_probe: int | None
    endpoint: int | None


def crossed(primary, bank):
    return (
        base.native_score(primary) >= binder.THRESHOLD,
        base.native_score(bank) >= base.BANK_MIN,
    )


def project(current, h90, signal=None):
    """Adapt ordered audio events. A crop exists only at its closing frame."""
    ends = {}
    previous = -1
    for c in h90["clips"]:
        i = (c["end"] - 1) // FRAME
        require(i >= previous, "nonchronological_clips")
        previous = i
        ends.setdefault(i, []).append(c)
    for i, ((p, b, _), (other, merged, _)) in enumerate(
        zip(current["trace"], h90["trace"], strict=True)
    ):
        require(
            all(binder.timing(x) and x <= 1 for x in (p, b, other, merged))
            and p == other
            and (merged == b or merged > b and merged >= binder.PROBE_MIN),
            "incompatible_trace",
        )
        observed = tuple(
            Close(c["start"], c["end"], c["kind"], c["score"], c["leading_speech_cut"])
            for c in ends.get(i, ())
        )
        yield Frame(p, b, merged, observed, None if signal is None else signal[i])


def anchored(c, frame, first, peaks, expected):
    """Prove the first secondary's delay and unchanged running score."""
    trigger = c.start // FRAME + HISTORY
    return (
        c.kind == 5
        and c.cut is False
        and c.start > 0
        and c.start % FRAME == 0
        and c.end == (frame + 1) * FRAME
        and 0 < (frame - trigger) * FRAME <= MAX_POST_SAMPLES
        and 3 <= trigger - first <= 10
        and (expected is None or trigger == expected)
        and c.score == max(peaks[: trigger - first + 1])
    )


def decide(frames):
    """Consume exactly one prefix. No second reservation, even after a veto."""
    first = end = expected = None
    previous = pair = blank = False
    history = deque(maxlen=HISTORY)
    peaks = []
    i = -1
    for i, f in enumerate(frames):
        primary, bank = crossed(f.primary, f.bank)
        if primary or bank:
            return Resolution(
                "primary_crossing" if primary else "bank_crossing", i, first, end
            )
        if i == 0:
            cached = f.signal is not None
        require(cached == (f.signal is not None), "partial_vad")
        if first is None and f.merged > f.bank and f.merged >= binder.PROBE_MIN:
            first = i
            if cached:
                # SecondaryWake::update uses history BEFORE this frame.
                if not any(history):
                    return Resolution("no_prior_vad", i, first, None)
                elapsed = len(history) - history.index(True)
                expected = i + min(10, max(3, 18 - elapsed))
        if first is not None and i - first <= 10:
            peaks.append(f.merged)
        if f.signal is not None:
            vad, rms = f.signal
            require(
                binder.timing(vad) and vad <= 1 and binder.timing(rms) and rms <= 1,
                "invalid_signal",
            )
            history.append(vad >= VAD)
        if f.ends:
            if end is not None or len(f.ends) != 1:
                return Resolution("overlap", i, first, end)
            if first is None or not anchored(f.ends[0], i, first, peaks, expected):
                return Resolution("unanchored_probe", i, first, i)
            end = i
        elif end is not None:
            # Monitor::frame runs BEFORE Monitor::begin, so the endpoint
            # frame itself can never count as the first tail observation.
            if f.signal is not None:
                vad, rms = f.signal
                voiced = vad >= VAD and rms >= MIN_RMS
                pair |= previous and voiced
                previous = voiced
                blank |= rms == 0
            if i - end == TAIL:
                if not cached:
                    reason = "needs_terminal_certificate"
                elif pair:
                    reason = "continued"
                elif blank:
                    reason = "digital_blank"
                elif previous:
                    reason = "final_voice"
                else:
                    reason = "quiet_prefix"
                return Resolution(reason, i, first, end)
        elif first is not None and i - first >= 10 + MAX_POST_FRAMES:
            return Resolution("no_endpoint_in_window", i, first, None)
    reason = (
        "insufficient_tail"
        if end is not None
        else "no_endpoint"
        if first is not None
        else "no_probe"
    )
    return Resolution(reason, i, first, end)
