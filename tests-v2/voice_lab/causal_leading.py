"""CV163-T. Synthetic first-interval starts, in 16 kHz samples.

The caller binds scores and the first enabled LP159-Q clip to the same wave.
All three views retain its exact end and every original veto. These are
geometry measurements only and confer no authorization.
"""

from causal_attachment import attach
from causal_voice import FRAME
from experiment import require
import sealed_wire

_EXTRA = 6 * FRAME
_PAIR = 64_000
_REVIEW = 112_000


def choose(scores: list[float], clip: dict | None) -> dict[str, int | None]:
    """Use only complete score frames inside the available native prefix."""
    require(type(scores) is list, "cv163_scores")
    if clip is None:
        return dict(native=None, early=None, bounded=None)

    require(type(clip) is dict and type(clip.get("end")) is int, "cv163_clip")
    end = clip["end"]
    n, partial = divmod(end, FRAME)
    # Check wire shape locally. The partial last frame may have no score yet.
    sealed_wire._clip(clip, n + bool(partial))
    require(n <= len(scores), "cv163_short")
    first = attach(scores[:n], clip)

    native = early = bounded = clip["start"]
    if first["start"] is not None and first["start"] < end and first["end"] > native:
        early = min(native, first["start"])

    # As in quiet_context, protect the Spanish pair for commands still in
    # range. Never shorten a tail or trim an oversized prefix to make it fit.
    limit = _PAIR if end - native <= _PAIR else _REVIEW
    if (
        0 < native - early <= _EXTRA
        and clip["kind"] == 1
        and clip["solo"]
        and not clip["ambiguous"]
        and not clip["leading_speech_cut"]
        and clip["parent"] is None
        and end - early <= limit
    ):
        bounded = early
    return dict(native=native, early=early, bounded=bounded)
