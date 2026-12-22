"""NV686. One optional synthetic IPA window, without replay or authorization."""

import numpy as np

from experiment import Invalid, require
import wake_address_front as front

_LOW, _HIGH = float(np.float32(0.55)), float(np.float32(0.90))
_FRAME_NS = 80_000_000


def _s16(pcm):
    return (pcm * np.float32(32768)).astype("<i2")


def _window(vad, raw, pcm):
    try:
        reply = front.window(vad, raw)
    except Exception:
        raise Invalid("nv686_vad") from None
    require(type(reply) is tuple and len(reply) == 2, "nv686_vad")
    first, window = reply
    frames = pcm.size // front.FRAME
    require(first is None or type(first) is int and 0 <= first < frames, "nv686_vad")
    if first is None or first + front.AFTER >= frames:
        require(window is None, "nv686_vad")
        return None

    tick = first + front.AFTER + 1
    left = max(0, first - front.BEFORE)
    source = pcm[left * front.FRAME : tick * front.FRAME]
    # WN4 returns an independent allocation. Check exact bits (including
    # positive zero padding) before any S16 conversion or score-based veto.
    require(
        type(window) is np.ndarray
        and window.dtype == pcm.dtype
        and window.dtype.metadata is None
        and window.shape == (front.FRAMES * front.FRAME,)
        and window.flags.owndata
        and window.flags.c_contiguous
        and window.tobytes() == source.tobytes().rjust(window.nbytes, b"\0"),
        "nv686_vad",
    )
    return left, tick, window


def candidate(
    pcm: np.ndarray, scores: tuple[float, ...], vad
) -> tuple[int, bytes] | None:
    """Return the one-based closing tick and exact S16LE of the first WN4 window.

    Validate the full input, but use only scores through that tick to select.
    P12 scores are native floats exactly representable in f32 and include
    the eleven warm-up zeros of the continuous history.
    """
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<f4")
        and pcm.dtype.metadata is None
        and pcm.ndim == 1
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and 0 < pcm.size <= front.MAX_FRAMES * front.FRAME
        and pcm.size % front.FRAME == 0
        and np.all((pcm >= -1) & (pcm <= 32767 / 32768)),
        "nv686_pcm",
    )
    samples = _s16(pcm)
    restored = samples.astype("<f4") / np.float32(32768)
    require(np.array_equal(restored.view("<u4"), pcm.view("<u4")), "nv686_pcm")
    require(
        type(scores) is tuple
        and len(scores) == pcm.size // front.FRAME
        and all(
            type(s) is float and 0 <= s <= 1 and float(np.float32(s)) == s
            for s in scores
        )
        and not any(scores[:11]),
        "nv686_scores",
    )
    result = _window(vad, samples.tobytes(), restored)
    if result is None:
        return None
    left, tick, window = result
    if max(scores[:tick]) >= _HIGH or max(scores[left:tick]) < _LOW:
        return None
    return tick, _s16(window).tobytes()


def completion(tick: int, elapsed_ns: int, frames: int) -> int | None:
    """Charge whole 80 ms frames, without extending the wave past its end."""
    require(
        type(tick) is type(elapsed_ns) is type(frames) is int
        and 1 <= tick <= frames
        and elapsed_ns >= 0,
        "nv686_clock",
    )
    end = tick + (elapsed_ns + _FRAME_NS - 1) // _FRAME_NS
    return end if end <= frames else None
