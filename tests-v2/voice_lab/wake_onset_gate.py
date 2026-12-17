"""WE3. Acoustic part of an idle SecondaryWake, on one validated BA15 trace.

All positions are zero-based 80 ms frames. Neither source stamps, a wall
clock, other rooms nor playback are available. A pass leaves a missing
detection unexplained. It never predicts permission or delivery.
"""

from collections import deque
from math import sqrt

from experiment import Invalid, require
from name_cover import Acoustic, BANK_MIN, FRAME, PREROLL, native_score as f32
from rearm_proof_inputs import Tick
from rebind_reads import THRESHOLD

VOICE = f32(0.35)
BACKGROUND = f32(0.20)


def _check(ticks, event):
    """Rebind just the inputs used here. The caller authenticates the bank."""
    try:
        require(type(event) is dict and event.get("clips") == [], "we3_event")
        capture = Acoustic.from_event(event)
        require(
            not (capture.detected or capture.selected or capture.veto)
            and type(ticks) is list
            and len(ticks) == len(capture.trace),
            "we3_idle",
        )
        for tick, (primary, bank) in zip(ticks, capture.trace, strict=True):
            require(
                type(tick) is Tick
                and all(
                    type(v) is float and 0 <= v <= 1 and f32(v) == v
                    for v in (tick.primary, tick.bank, tick.vad, tick.rms)
                )
                and type(tick.energy) is int
                and 0 <= tick.energy <= FRAME * 32768**2
                and tick.rms == f32(sqrt(tick.energy / FRAME) / 32768),
                "we3_signal",
            )
            require(
                (tick.primary, tick.bank) == (f32(primary), f32(bank)),
                "we3_trace",
            )
            require(tick.primary < THRESHOLD, "we3_primary")
    except (KeyError, TypeError, OverflowError, ValueError):
        raise Invalid("we3_event") from None


def _floor(noise):
    # NoiseFloorTracker interpolates in f32, including the rank and product.
    if len(noise) < 13:
        return f32(0.002)
    levels = sorted(noise)
    rank = f32((len(levels) - 1) / 5)
    i = int(rank)
    lo, hi = levels[i : i + 2]
    value = f32(lo + f32(f32(hi - lo) * (rank - i)))
    return min(f32(0.05), max(f32(0.0006), value))


def _window(ticks, end, noise, last):
    """All testable predicates of independent_onset before the current tick."""
    start = max(0, end - PREROLL)
    history = ticks[start:end]
    floor = _floor(noise)
    quiet_limit = max(f32(floor * f32(1.8)), f32(0.002))
    strong_min = max(f32(floor * 3), f32(0.006))
    head = [t.rms for t in history[:2]]
    voice = []
    run = longest = 0
    for i, t in enumerate(history, start):
        voiced = t.vad >= VOICE
        if voiced:
            voice.append(i)
        run = run + 1 if voiced and t.rms >= strong_min else 0
        longest = max(longest, run)
    first = voice[0] if voice else None
    reject = [
        reason
        for reason, failed in (
            ("short_history", len(history) != PREROLL),
            ("no_prior_vad", not voice),
            ("short_lead", first is not None and first - start < 4),
            ("loud_head", any(level >= quiet_limit for level in head)),
            ("no_recent_vad", not voice or end - voice[-1] > 5),
            ("sparse_vad", len(voice) < 4),
            ("no_strong_pair", longest < 2),
        )
        if failed
    ]
    return dict(
        start=start,
        end=end,
        floor=floor,
        quiet_limit=quiet_limit,
        strong_min=strong_min,
        head_rms=head,
        first_voiced=first,
        age=None if last is None else end - last,
        voiced=len(voice),
        strong_run=longest,
        ok=not reject,
        reject=reject,
    )


def describe(ticks: list[Tick], event: dict) -> dict:
    """Replay only bank crossings with no primary crossing or native detection.

    One candidate per high frame while idle, even without prior VAD. A pending
    wait absorbs all later scores through its due frame. The crossing snapshot
    is descriptive only. Age counts from the last voiced tick in the stream
    (1 for the previous tick), while all vetoes use only the retained window.
    """
    _check(ticks, event)
    noise = deque(maxlen=125)
    last = pending = None
    crossings, candidates = [], []
    for i, tick in enumerate(ticks):
        if tick.bank >= BANK_MIN:
            crossings.append(i)
        if pending is not None:
            if tick.bank > pending["score"]:
                pending.update(score=tick.bank, peak_frame=i)
            if i == pending["due"]:
                after = _window(ticks, i, noise, last)
                old, new = pending["at_cross"]["reject"], after["reject"]
                pending.update(
                    fire=i,
                    at_fire=after,
                    status="onset_rejected" if new else "acoustic_pass",
                    lost=[k for k in new if k not in old],
                    recovered=[k for k in old if k not in new],
                )
                pending = None
        elif tick.bank >= BANK_MIN:
            before = _window(ticks, i, noise, last)
            first = before["first_voiced"]
            delay = None if first is None else min(10, max(3, 18 - (i - first)))
            candidate = dict(
                cross=i,
                cross_score=tick.bank,
                due=None if delay is None else i + delay,
                fire=None,
                score=tick.bank,
                peak_frame=i,
                status="no_prior_vad" if first is None else "unfinished",
                at_cross=before,
                at_fire=None,
                lost=None,
                recovered=None,
            )
            candidates.append(candidate)
            if first is not None:
                pending = candidate
        # runtime.rs updates ambient RMS and only then appends this tick to
        # pre-roll. Neither can change the just-tested opening.
        if tick.vad < BACKGROUND:
            noise.append(tick.rms)
        if tick.vad >= VOICE:
            last = i

    require(crossings, "we3_no_bank")
    return dict(frames=len(ticks), bank_crossings=crossings, candidates=candidates)
