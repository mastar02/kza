"""AC8. Fixed 9/8 WSOLA on a single validated synthetic publication."""

import numpy as np

import activity_pcm
from experiment import require

_HOP = 160
_WIDTH = 2 * _HOP
_RADIUS = 80


def _best(dots: np.ndarray, energies: np.ndarray, first: int, center: int) -> int:
    """Rank positive cosines exactly, then nearest to center, then leftmost."""
    chosen = min(max(center, first), first + len(dots) - 1)
    numerator, denominator = 0, 1
    # The energy of the previous half-window is common. A positive dot
    # implies nonzero energy on both sides. Convert to Python integers
    # before squaring: cross products can need as many as 114 bits.
    for i, (dot, energy) in enumerate(
        zip(dots.tolist(), energies.tolist(), strict=True), first
    ):
        if dot <= 0:
            continue
        square = dot * dot
        delta = square * denominator - numerator * energy
        # Candidates arrive in increasing index order, so on a tie at
        # equal distance the leftmost candidate has already won.
        if delta > 0 or (delta == 0 and abs(i - center) < abs(chosen - center)):
            chosen, numerator, denominator = i, square, energy
    return chosen


def _starts(samples: np.ndarray) -> list[int]:
    # All inputs are int64. A dot has magnitude <= 160 * 2**30 and the
    # sum of squares of the longest clip is < 2**47.
    windows = np.lib.stride_tricks.sliding_window_view(samples, _WIDTH)
    sums = np.empty(len(samples) + 1, dtype=np.int64)
    sums[0] = 0
    np.cumsum(samples * samples, out=sums[1:])
    energies = sums[_HOP:] - sums[:-_HOP]

    # Each 1280-sample input frame gives exactly nine output hops.
    last_hop = len(samples) * 9 // (8 * _HOP) - 2
    last = len(samples) - _WIDTH
    starts = [0]
    for hop in range(1, last_hop):
        previous = starts[-1]
        center = (8 * hop * _HOP + 4) // 9
        remaining = last_hop - hop
        lo = max(center - _RADIUS, previous + 1, last - _WIDTH * remaining)
        hi = min(center + _RADIUS, previous + _WIDTH, last - remaining)
        require(lo <= hi, "ac8_expand_range")
        dots = windows[lo : hi + 1, :_HOP] @ windows[previous, _HOP:]
        starts.append(_best(dots, energies[lo : hi + 1], lo, center))
    require(1 <= last - starts[-1] <= _WIDTH, "ac8_expand_anchor")
    starts.append(last)
    return starts


def render(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Return immutable mono f32 PCM and the count of limited samples."""
    samples = activity_pcm._units(x, publication=True).astype(np.int64)
    starts = _starts(samples)
    windows = np.lib.stride_tricks.sliding_window_view(samples, _WIDTH)[starts]
    out = np.empty((len(starts) + 1, _HOP), dtype=np.int64)
    out[0] = windows[0, :_HOP]
    out[-1] = windows[-1, _HOP:]
    j = np.arange(_HOP, dtype=np.int64)
    mix = windows[:-1, _HOP:] * (_HOP - j) + windows[1:, :_HOP] * (j + 1)
    # Odd denominator: no half ties, including for negative values.
    # Every blend is convex, so no S16 sample can require clipping.
    out[1:-1] = (mix + _HOP // 2) // (_HOP + 1)
    pcm = out.astype("<f4") / np.float32(32768)
    return np.frombuffer(pcm.tobytes(), dtype="<f4"), 0
