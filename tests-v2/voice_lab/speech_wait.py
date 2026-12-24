"""HC1262. Synthetic pause replay with a provisional ASR cost and a later close.

All cut bounds are exclusive on the right, in samples at 16 kHz. The input
is one contiguous synthetic trace starting from idle. Neither voice activity
nor a close establishes a wake, a speaker, an addressee or authority.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from causal_voice import FRAME, _scores

_NS_PER_SAMPLE = 62_500
_OPEN_LEAD = 8
_QUIET = 9
_SEGMENT_CAP = 84
_MAX_SAMPLES = 7 * 16_000
_POLICIES = {(0, 12), (4, 12), (8, 12), (8, 20), (12, 20)}


@dataclass(frozen=True, slots=True)
class Cut:
    start: int
    stop: int
    decision: int
    segments: int


@dataclass(frozen=True, slots=True)
class Plan:
    provisional: Cut | None
    final: Cut | None
    reason: str


@dataclass(frozen=True, slots=True)
class Estimate:
    final: Cut | None
    sequential_ns: int | None
    overlap_ns: int | None
    work_ns: int
    calls: int


def _scan(frames, preview, settle, history):
    start = opened = closed = last_vote = provisional = None
    segments = quiet = 0
    for i, score in enumerate(frames):
        tick = i + 1
        if opened is None and score >= 0.5:
            if last_vote is not None and i - last_vote <= 2:
                # A pair that matures on a deadline wins over that deadline.
                opened = max(closed or 0, i - _OPEN_LEAD)
                if start is None:
                    start = max(0, opened - history)
                last_vote = None
                quiet = 0
            else:
                last_vote = i

        if opened is not None:
            quiet = quiet + 1 if score < 0.25 else 0
            if quiet < _QUIET:
                if tick - opened == _SEGMENT_CAP:
                    return Plan(provisional, None, "capacity")
                continue

            # A quiet completion exactly at the cap is valid. A continuation
            # shares the seven-second budget with the whole original prefix.
            if (tick - start) * FRAME > _MAX_SAMPLES:
                return Plan(provisional, None, "limit")
            segments += 1
            closed = tick
            opened = None

        if closed is None:
            continue
        if provisional is None and tick == closed + preview:
            provisional = Cut(start * FRAME, closed * FRAME, tick * FRAME, segments)
        if tick == closed + settle:
            final = Cut(start * FRAME, closed * FRAME, tick * FRAME, segments)
            return Plan(provisional, final, "closed")

    if opened is not None:
        return Plan(provisional, None, "incomplete")
    return Plan(provisional, None, "window" if closed else "absent")


def plan(
    scores: Iterable[float], *, preview: int = 8, settle: int = 12, history: int = 0
) -> Plan:
    """Locate one tentative and one stable cut in a single pass with constant space.

    Each score represents a complete 80 ms frame. No padding or forced end
    is added at exhaustion. Invalid data anywhere invalidates the replay.
    """
    if (
        any(type(v) is not int for v in (preview, settle, history))
        or (preview, settle) not in _POLICIES
        or history not in (0, 7)
    ):
        raise ValueError("speech_wait_policy")
    frames = _scores(scores)
    result = _scan(frames, preview, settle, history)
    # A committed cut never depends on the suffix, but a corrupt trace must
    # not be accepted as a valid measurement even after an early decision.
    for _ in frames:
        pass
    return result


def project(
    scores: Iterable[float],
    duration_ns: Callable[[int, int], int],
    *,
    preview: int = 8,
    settle: int = 12,
    history: int = 0,
    copies: int = 1,
) -> Estimate:
    """Estimate the last completion of identical jobs on one idle FIFO worker.

    The caller binds a lookup of measured durations for exactly this waveform
    and reader. Each distinct interval is looked up once. A superseded job
    runs to completion. Times are relative to the start of the input, before
    any routing, transport or speech. No interim result is returned.
    """
    if type(copies) is not int or copies not in (1, 2, 4):
        raise ValueError("speech_wait_copies")

    def workload(cut):
        duration = duration_ns(cut.start, cut.stop)
        if type(duration) is not int or duration <= 0:
            raise ValueError("speech_wait_duration")
        return copies * duration

    p = plan(scores, preview=preview, settle=settle, history=history)
    early, final = p.provisional, p.final
    if early is None:
        return Estimate(None, None, None, 0, 0)
    work = workload(early)
    if final is None:
        return Estimate(None, None, None, work, copies)
    finished = early.decision * _NS_PER_SAMPLE + work
    gate = final.decision * _NS_PER_SAMPLE
    ready = max(gate, finished)
    if (early.start, early.stop) == (final.start, final.stop):
        return Estimate(final, gate + work, ready, work, copies)
    retry = workload(final)
    return Estimate(final, gate + retry, ready + retry, work + retry, 2 * copies)
