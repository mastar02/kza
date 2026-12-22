"""CR192-C. Synthetic VAD geometry only, without labels or authority.

Intervals are half-open 16 kHz sample ranges. The decision is the exclusive
sample boundary where the interval becomes knowable in a streaming model.
The extra speculative crop does not change that boundary for the first cut.
This offline scorer returns all observations together after validating the
entire finite trace, including suffixes beyond the last decision.
"""

from collections.abc import Iterable
from itertools import islice

from causal_voice import FRAME, _LIMIT, _scores

_LEAD, _QUIET = 6, 14
_SHORT, _CONFIRM_GAP = 12, 32

Cut = tuple[int, int, bool, int]


def _open(frames):
    """First qualifying pair of fresh votes, including both frame indices."""
    vote = None
    for i, score in frames:
        if score >= 0.5:
            if vote is not None and i - vote <= 2:
                return vote, i
            vote = i
    return None


def _finish(frames, confirmed):
    """The fourteenth negative closes even at EOF or exactly at the cap."""
    last = i = confirmed
    for i, score in frames:
        if score >= 0.5:
            last = i
        elif i - last == _QUIET:
            return last, i + 1, True
    return last, i + 1, False


def cuts(scores: Iterable[float]) -> dict[str, Cut | None]:
    """Score one finite trace in constant space, using at most two openings."""
    stream = enumerate(_scores(scores))
    first = _open(stream)
    if first is None:
        return dict(pause=None, retain=None, resume=None)

    vote, confirmed = first
    start = max(0, vote - _LEAD)
    # Both openings share the first clip's cap, including its actual lead.
    window = islice(stream, start + _LIMIT - (confirmed + 1))
    last, decision, closed = _finish(window, confirmed)

    def initial(keep):
        end = last + 1 + keep if closed else decision
        return start * FRAME, end * FRAME, closed, decision * FRAME

    pause, retain = initial(4), initial(6)
    resume = retain
    if closed and last - vote + 1 <= _SHORT:
        second = _open(window)
        if second is not None and second[1] <= last + _CONFIRM_GAP:
            _, observed, complete = _finish(window, second[1])
            if complete:
                end = observed * FRAME
                resume = (start * FRAME, end, True, end)

    # Invalid scores anywhere, including beyond the cap, invalidate the batch.
    for _ in stream:
        pass
    return dict(pause=pause, retain=retain, resume=resume)
