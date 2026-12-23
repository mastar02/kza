"""KS818. One causal window per synthetic S16LE wave, with a cold WN4 VAD."""

import numpy as np

from experiment import Invalid, require
import wake_address_front as front

FRAME = front.FRAME
BEFORE, AFTER = 3, 12
SAMPLES = (BEFORE + 1 + AFTER) * FRAME


def window(vad, raw: bytes, *, training=False):
    """Return the zero-based first VAD frame, one-based close and mono f32.

    Training may end in a partial 80 ms frame. Discard that remainder
    before VAD. A crossing without all twelve later frames has no close.
    """
    require(
        type(training) is bool
        and type(raw) is bytes
        and 0 < len(raw) <= 2 * FRAME * front.MAX_FRAMES
        and len(raw) % 2 == 0
        and (training or len(raw) % (2 * FRAME) == 0),
        "ks818_pcm",
    )
    frames = len(raw) // (2 * FRAME)
    pcm = np.frombuffer(raw, dtype="<i2", count=frames * FRAME)
    try:
        first = front._first(vad, pcm)
    except Exception:
        raise Invalid("ks818_vad") from None
    if first is None:
        return None, None, None
    require(type(first) is int and 0 <= first < frames, "ks818_vad")
    tick = first + 1 + AFTER
    if tick > frames:
        return first, None, None

    left = max(0, first - BEFORE) * FRAME
    clip = pcm[left : tick * FRAME].astype(np.float32)
    clip /= np.float32(32768)
    # Only this window backs the result. The bytes keep it read-only even
    # if a consumer tries to re-enable writes on the returned array.
    frozen = clip.tobytes().rjust(SAMPLES * clip.itemsize, b"\0")
    return first, tick, np.frombuffer(frozen, dtype=np.float32)
