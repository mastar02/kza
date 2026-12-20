"""HF143-A. Bounded counts of four RMS readings per common poll.

Bins include their upper edge in S16 units. The first bin holds exact zeros.
Pair counts describe co-occurrence in a poll. They cannot establish frame
synchrony, a source, speech, or direction. The caller owns access and freshness.
"""

from bisect import bisect_left
from itertools import accumulate
import math
from struct import Struct

ROOMS = ("escritorio", "living", "hall", "cocina")
POLLS = 600
BOUNDS = (
    0,
    1,
    4,
    16,
    32,
    40,
    64,
    72,
    88,
    100,
    131,
    150,
    158,
    159,
    197,
    256,
    328,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)
_F32 = Struct("<f")


def _units(value: float) -> float:
    if (
        type(value) is not float
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
        or _F32.unpack(_F32.pack(value))[0] != value
    ):
        raise ValueError("rms")
    return value * 32768


class Energy:
    """Keep only fixed-size integer counters for one complete series."""

    __slots__ = ("_polls", "_histograms", "_pairs")

    def __init__(self) -> None:
        self._polls = 0
        self._histograms = {room: [0] * len(BOUNDS) for room in ROOMS}
        self._pairs = {
            room: {peer: [0, 0] for peer in ROOMS if peer != room} for room in ROOMS
        }

    def add(self, levels: dict[str, float]) -> None:
        if self._polls >= POLLS:
            raise ValueError("complete")
        if (
            type(levels) is not dict
            or len(levels) != len(ROOMS)
            or any(type(k) is not str or k not in ROOMS for k in levels)
        ):
            raise ValueError("rooms")
        # Validate all four inputs before updating even the first room.
        units = {room: _units(levels[room]) for room in ROOMS}
        for room, local in units.items():
            self._histograms[room][bisect_left(BOUNDS, local)] += 1
            for peer, counts in self._pairs[room].items():
                # A bin ending at 328 also contains levels strictly below it.
                if units[peer] >= 328:
                    counts[0] += int(local <= 72)
                    counts[1] += int(local >= 328)
        self._polls += 1

    def report(self) -> dict:
        if self._polls != POLLS:
            raise ValueError("incomplete")
        rooms = {}
        for room, histogram in self._histograms.items():
            cumulative = list(accumulate(histogram))
            rooms[room] = {
                "histogram_s16": {
                    str(k): n for k, n in zip(BOUNDS, histogram, strict=True)
                },
                "upper_s16": {
                    f"p{p}": BOUNDS[bisect_left(cumulative, (p * POLLS + 99) // 100)]
                    for p in (10, 20, 50, 95, 99)
                },
                "peers": {
                    peer: {"peer_ge328_local_le72": isolated, "both_ge328": both}
                    for peer, (isolated, both) in self._pairs[room].items()
                },
            }
        return {"polls": self._polls, "rooms": rooms}
