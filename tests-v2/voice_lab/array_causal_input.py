"""AR380. Translate one synthetic AR378 chronology into aligned frame evidence.

W is zero-based. Delivery counts complete frames at the exclusive end of
the publication. A retrospective check of eligibility still uses W+3 when
available, even if that frame was not complete at delivery.
"""

from struct import Struct

import array_objection as levels
import array_rivals as rivals
from experiment import require

_FRAME = Struct("<8fB")


def build(slot, mixes, hits, vads):
    """Return no stream for an excluded clock. Never encode PCM or trial labels."""
    clock = rivals._clock(slot, hits, vads)
    if clock is None:
        return None
    winner, at, end = clock
    # Validate all four tracks independently of whether the
    # reference scorer can find a sustained triple or even a full window.
    levels._validate(mixes, vads, slot["detected"], winner, at)
    require(
        all(p == levels.f32(p) for track in vads for p in track),
        "ar380_vad",
    )
    delivery = end // levels.FRAME
    limit = at + 4
    vote = rivals.assess(slot, mixes, hits, vads)
    require(
        type(vote) is dict
        and vote.keys() == {"eligible", "relative", "joint", "one", "two", "short"}
        and all(type(v) is bool for v in vote.values())
        and vote["short"] is (delivery < limit)
        and vote["two"] <= vote["one"] <= vote["eligible"]
        and not (vote["short"] and vote["one"]),
        "ar380_assessment",
    )
    # The old relative and joint flags can depend on crossings after W+3.
    expected = int(vote["eligible"])
    if not vote["short"]:
        expected |= (vote["one"] << 1) | (vote["two"] << 2)

    n = min(limit, len(vads[0]))
    masks = bytearray(n)
    for role, track in enumerate(hits):
        for frame in track:
            if frame >= n:
                break
            masks[frame] |= 1 << role
    signal = bytearray(n * _FRAME.size)
    for i, mask in enumerate(masks):
        window = slice(i * levels.FRAME, (i + 1) * levels.FRAME)
        rms = [levels._rms(wave[window]) for wave in mixes]
        _FRAME.pack_into(signal, i * _FRAME.size, *rms, *(v[i] for v in vads), mask)
    return dict(
        winner=winner, at=at, delivery=delivery, signal=bytes(signal), expected=expected
    )
