"""Construct different synthetic sources with identical producer messages."""

from math import isqrt
from typing import NamedTuple

from producer_progress_model import Delivery, Message, play
from producer_progress_score import digest, encoded, require

# One integer sample per simulated millisecond. The envelope has exact RMS 5.
PRIMARY = (1, 1, 1, 1, -1, -1, -1, -1)
LOCAL = (1, 1, -1, -1, 1, 1, -1, -1)
GENERATIONS = (11, 14, 17, 20)
WINDOW = 144
SCORE = 74  # Assumed, not measured by a detector.


class Source(NamedTuple):
    room: int
    start: int
    level: int
    carrier: tuple[int, ...]
    # Destination, propagation delay and reflected amplitude in percent.
    echoes: tuple[tuple[int, int, int], ...] = ()


ORIGIN = Source(0, 16, 100, PRIMARY, ((2, 24, 26), (3, 32, 15)))
ECHO = (ORIGIN._replace(echoes=(*ORIGIN.echoes, (1, 16, 40))),)
TWO = (ORIGIN, Source(1, 32, 40, LOCAL))


def render(sources):
    """Superpose direct and delayed paths. No source metadata leaves this step."""
    channels = [[0] * WINDOW for _ in GENERATIONS]
    for src in sources:
        for room, delay, percent in ((src.room, 0, 100), *src.echoes):
            scale, remainder = divmod(src.level * percent, 100)
            require(not remainder, "fractional_amplitude")
            for i, sign in enumerate(src.carrier * 8):
                channels[room][src.start + delay + i] += (
                    sign * scale * (7 if i < 32 else 1)
                )
    return tuple(map(tuple, channels))


def energy(trace):
    return sum(x * x for x in trace)


def rms(trace):
    total = energy(trace)
    value = isqrt(total // len(trace))
    require(value**2 * len(trace) == total, "inexact_rms")
    return value


def project(channels):
    """Only the observed traces and fixed public parameters are available."""
    stream = []
    for lane, (trace, generation) in enumerate(zip(channels, GENERATIONS, strict=True)):
        active = [i for i, x in enumerate(trace) if x]
        lo, hi = active[0], active[-1] + 1
        segment = trace[lo:hi]
        voice, remainder = divmod(rms(segment), 5)
        require(not remainder, "inexact_level")
        messages = (
            Message(lane, generation, 1, lo, "open", lo, lo),
            Message(
                lane,
                generation,
                2,
                hi,
                "closed",
                hi,
                hi,
                voice,
                SCORE,
                max(map(abs, segment)),
                rms(segment[-8:]),
            ),
            Message(lane, generation, 3, WINDOW + 1, "advance", WINDOW + 1),
        )
        stream.extend(Delivery(m.emitted, m) for m in messages)
    return tuple(sorted(stream, key=lambda p: p.at))


def observe(sources):
    channels = render(sources)
    messages = project(channels)
    (decision,) = play(messages, GENERATIONS, 80, "progress")
    return channels, messages, decision


def report():
    left, first, a = observe(ECHO)
    right, second, b = observe(TWO)
    require(left != right and first == second and a == b, "no_collision")
    return dict(
        synthetic_only=True,
        authority=False,
        assumed_confidence=SCORE,
        source_rooms=[[s.room for s in scene] for scene in (ECHO, TWO)],
        channel_sha256=[digest(channels) for channels in (left, right)],
        energy_by_lane=[list(map(energy, channels)) for channels in (left, right)],
        summaries_sha256=[digest((GENERATIONS, stream)) for stream in (first, second)],
        decisions=[a, b],
    )


if __name__ == "__main__":
    print(encoded(report()).decode(), end="")
