"""AG350. Frame-level gain on synthetic raw S16LE, with no persistent state."""

from collections import deque

import numpy as np
from experiment import require

FRAME = 1280
TARGET = 24576


def _divide(values, divisor):
    # Floor division gives a nonnegative remainder even for negative samples.
    # Round up exactly past half, or at half when the lower integer is odd.
    low, remainder = np.divmod(values, divisor)
    twice = remainder * 2
    return low + ((twice > divisor) | ((twice == divisor) & (low % 2 != 0)))


def _plain(raw, level):
    # Widen before abs(-32768). Even 32768 * TARGET fits in signed i32.
    values = raw.astype(np.int32)
    return values if level == "native" else _divide(values, 8)


def _measure(frame, stats, side):
    absolute = np.abs(frame)
    peak = int(absolute.max())
    stats["peak_" + side] = max(stats["peak_" + side], peak)
    stats["rails_" + side] += int(np.count_nonzero(absolute >= 32441))
    stats["saturated_" + side] += int(
        np.count_nonzero((frame == -32768) | (frame == 32767))
    )
    return peak


def render(pcm: bytes, level: str, profile: str) -> tuple[bytes, dict]:
    """Return same-length bytes and counts relative to plain at this level.

    Only global reads future frames. Local sees the current frame and at
    most six earlier unamplified peaks of this call, including zero peaks.
    """
    require(
        type(pcm) is bytes and len(pcm) > 0 and len(pcm) % (2 * FRAME) == 0,
        "ag350_pcm",
    )
    require(type(level) is str and level in ("native", "weak"), "ag350_level")
    require(
        type(profile) is str and profile in ("plain", "local", "global"),
        "ag350_profile",
    )
    raw = np.frombuffer(pcm, dtype="<i2").reshape(-1, FRAME)
    output = np.empty_like(raw)
    history = deque(maxlen=7)
    peak = TARGET  # unity gain for plain
    if profile == "global":
        peak = int(np.abs(_plain(raw, level)).max())
    stats = dict(
        samples=raw.size,
        frames=len(raw),
        boosted_frames=0,
        changed_frames=0,
        changed_samples=0,
        rails_before=0,
        rails_after=0,
        saturated_before=0,
        saturated_after=0,
        peak_before=0,
        peak_after=0,
    )
    for i, frame in enumerate(raw):
        before = _plain(frame, level)
        current = _measure(before, stats, "before")
        if profile == "local":
            history.append(current)
            peak = max(history)
        if peak < TARGET:
            stats["boosted_frames"] += 1
            after = (
                before * 4 if peak <= TARGET // 4 else _divide(before * TARGET, peak)
            )
        else:
            after = before
        top = _measure(after, stats, "after")
        require(top <= max(current, TARGET), "ag350_range")
        changed = int(np.count_nonzero(after != before))
        stats["changed_frames"] += int(changed > 0)
        stats["changed_samples"] += changed
        output[i] = after
    return output.tobytes(), stats
