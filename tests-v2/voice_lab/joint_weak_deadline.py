"""NV718. Time one closed NV712 window without delaying ordinary P12."""

import time

from experiment import Invalid, require
from hybrid_run import sha
import segmental_grid as grid
import weak_window as weak

_FRAME = 2 * 1280


def decide(
    raw: bytes, p12: int | None, tick: int | None, window: str | None, reader
) -> dict:
    """Return one-based frame clocks. A rejected read still incurs its full cost."""
    require(type(raw) is bytes and raw and len(raw) % _FRAME == 0, "nv718_pcm")
    frames = len(raw) // _FRAME
    require(p12 is None or type(p12) is int and 12 <= p12 <= frames, "nv718_p12")
    if tick is None:
        require(window is None, "nv718_window")
        return dict(
            tick=None,
            window=None,
            votes=None,
            probabilities=None,
            elapsed_ns=None,
            completion=None,
            first=grid._first(p12, None),
        )

    require(
        type(tick) is int and 16 <= tick <= frames and (p12 is None or tick < p12),
        "nv718_tick",
    )
    require(type(window) is str, "nv718_window")
    start = time.perf_counter_ns()
    clip = raw[max(0, tick - 19) * _FRAME : tick * _FRAME].rjust(19 * _FRAME, b"\0")
    require(sha(clip) == window, "nv718_window")
    try:
        result = reader(clip)
    except Invalid:
        raise
    except Exception:
        raise Invalid("nv718_reader") from None
    require(
        type(result) is tuple
        and len(result) == 3
        and all(type(p) is float and 0 <= p <= 1 for p in result[:2])
        and type(result[2]) is bool,
        "nv718_result",
    )
    votes = result[0] >= 0.99, result[1] >= 0.99, result[2]
    accepted = all(votes)
    end = time.perf_counter_ns()
    require(type(start) is type(end) is int, "nv718_clock")
    elapsed = end - start
    completion = weak.completion(tick, elapsed, frames)
    return dict(
        tick=tick,
        window=window,
        votes=votes,
        probabilities=result[:2],
        elapsed_ns=elapsed,
        completion=completion,
        first=grid._first(p12, completion if accepted else None),
    )
