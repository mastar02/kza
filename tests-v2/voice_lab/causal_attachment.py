"""CV162-A. First synthetic Silero interval relative to an existing native clip.

Ranges in 16 kHz samples are half-open. The observed end includes the ten
unretained frames needed to confirm closure. An attachment never changes
the native clip or grants authority.
"""

from dataclasses import dataclass

from causal_voice import FRAME, _LIMIT
from experiment import require
import sealed_wire

_LEAD, _QUIET, _KEEP = 6, 14, 4
_WAIT = 14


@dataclass(slots=True)
class _First:
    """One observer per stream. Freeze at the first closure or inclusive cap."""

    observed: int = 0
    vote: int | None = None
    start: int | None = None
    quiet: int = 0

    def push(self, score):
        # Even an invalid suffix invalidates the batch, as in lab_intervals.
        require(sealed_wire._float(score), "cv162_score")
        if self.start is not None and (
            self.quiet == _QUIET or self.observed - self.start == _LIMIT
        ):
            return
        i = self.observed
        self.observed += 1
        hit = score >= 0.5
        if self.start is None:
            if not hit:
                return
            if self.vote is None or i - self.vote > 2:
                self.vote = i
                return
            self.start = max(0, self.vote - _LEAD)
        self.quiet = 0 if hit else self.quiet + 1

    def result(self, clip):
        if self.start is None:
            return dict(start=None, end=None, observed=None, closed=False, route="none")
        start = self.start * FRAME
        observed = self.observed * FRAME
        closed = self.quiet == _QUIET
        end = observed - (_QUIET - _KEEP) * FRAME if closed else observed
        if not closed:
            route = "open"
        elif clip is None:
            route = "shadow"
        elif start >= clip["end"] or clip["start"] >= end:
            route = "disjoint"
        else:
            native_frame = (clip["end"] + FRAME - 1) // FRAME
            route = "late" if self.observed > native_frame + _WAIT else "attached"
        return dict(start=start, end=end, observed=observed, closed=closed, route=route)


def attach(scores: list[float], clip: dict | None) -> dict:
    """Observe a prefix. The caller validates the native wire and wave bounds."""
    require(type(scores) is list, "cv162_scores")
    if clip is not None:
        require(
            type(clip) is dict
            and type(clip.get("start")) is type(clip.get("end")) is int
            and 0 <= clip["start"] < clip["end"]
            and clip["start"] % FRAME == 0
            and clip["end"] % (FRAME // 2) == 0,
            "cv162_clip",
        )
    stream = _First()
    for score in scores:
        stream.push(score)
    return stream.result(clip)
