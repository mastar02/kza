"""AR380. Move evidence by one aligned frame, never retime the winner.

The caller supplies build() for this very chronology. Reuse its F32 columns,
adding only the rival's W+4 level for an advance. The retrospective oracle
separately recomputes the AR228 triples on shifted views of the original PCM.
"""

from functools import cache

import numpy as np

import array_causal_input as wire
import array_objection as ar
import array_rivals
from experiment import require


_FRAME = np.dtype([("rms", "<f4", 4), ("vad", "<f4", 4), ("hits", "u1")])


def _source(slot, mixes, hits, vads, base):
    clock = array_rivals._clock(slot, hits, vads)
    require(clock is not None, "ar380_shift_clock")
    winner, at, end = clock
    ar._validate(mixes, vads, slot["detected"], winner, at)
    n = min(at + 4, len(vads[0]))
    require(
        type(base) is dict
        and base.keys() == {"winner", "at", "delivery", "signal", "expected"}
        and all(type(base[k]) is int for k in ("winner", "at", "delivery", "expected"))
        and (base["winner"], base["at"], base["delivery"])
        == (winner, at, end // ar.FRAME)
        and base["expected"] in (0, 1, 3, 7)
        and type(base["signal"]) is bytes
        and _FRAME.itemsize == wire._FRAME.size
        and len(base["signal"]) == n * _FRAME.itemsize,
        "ar380_shift_base",
    )
    source = np.frombuffer(base["signal"], dtype=_FRAME)
    masks = bytearray(n)
    for role, track in enumerate(hits):
        for index in track:
            if index >= n:
                break
            masks[index] |= 1 << role
    # build() already bound the RMS values to this PCM. Cross-check the
    # original grid before combining its columns with a newly exposed frame.
    require(
        source["hits"].tobytes() == masks
        and np.array_equal(source["vad"].T, [v[:n] for v in vads])
        and 0 <= source["rms"].min() <= source["rms"].max() <= 1,
        "ar380_shift_tracks",
    )
    return source


def _signal(source, mixes, hits, vads, drop, rival):
    if rival is None:
        return source[1:].tobytes()
    result = source[drop:].copy()
    levels = result["rms"][:, rival]
    if drop:
        levels[:] = source["rms"][:-1, rival]
    else:
        levels[:-1] = source["rms"][1:, rival]
        start = len(source) * ar.FRAME
        levels[-1] = ar._rms(mixes[rival][start : start + ar.FRAME])
    offset = 1 - drop
    result["vad"][:, rival] = vads[rival][offset : offset + len(result)]
    bit = 1 << rival
    result["hits"] &= 0xFF ^ bit
    for index in hits[rival]:
        if index >= offset + len(result):
            break
        result["hits"][index - offset] |= bit
    return result.tobytes()


def _expected(winner, offsets, at, delivery, hits, triples):
    if at < ar._PRIOR:
        return 0
    own = triples(winner, offsets[winner], at)
    if not own:
        return 0
    if delivery < at + 4:
        return 1

    # AR378: both maxima, judged on the same rival triple. Count roles
    # separately on each sustained winner frame, never a union across time.
    raw_bound = ar.f32(ar._LEAD * max(raw for _, raw, _ in own))
    relative_bound = ar.f32(ar._LEAD * max(q for _, _, q in own))
    counts = {i: 0 for end, _, _ in own for i in range(end - 2, end + 1)}
    for role, offset in enumerate(offsets):
        if role == winner or (hits[role] and hits[role][0] < offset + at + 4):
            continue
        supported = {
            i
            for end, raw, q in triples(role, offset, at)
            if raw >= raw_bound and q >= relative_bound
            for i in range(end - 2, end + 1)
        }
        for i in counts.keys() & supported:
            counts[i] += 1
    return (1, 3, 7, 7)[max(counts.values())]


def shifts(slot, mixes, hits, vads, base):
    """Return trim, lateR and earlyR for each rival R. None means unsupported."""
    source = _source(slot, mixes, hits, vads, base)
    winner, at = base["winner"], base["at"]
    roles = [r for r in range(4) if r != winner]

    @cache
    def triples(role, offset, w):
        end = offset + w + 4
        wave = mixes[role][offset * ar.FRAME : end * ar.FRAME]
        return tuple(ar._triples(wave, vads[role][offset:end], w))

    def variant(drop, rival):
        # Offsets are indices of the first original frame retained per role.
        offsets = [1 - drop if r == rival else drop for r in range(4)]
        w = at - drop
        if w < 0 or any(
            offset + w + 4 > len(vads[r]) or (offset and hits[r] and hits[r][0] == 0)
            for r, offset in enumerate(offsets)
        ):
            return None
        delivery = base["delivery"] - drop
        return dict(
            winner=winner,
            at=w,
            delivery=delivery,
            signal=_signal(source, mixes, hits, vads, drop, rival),
            expected=_expected(winner, offsets, w, delivery, hits, triples),
        )

    return {
        "trim": variant(1, None),
        **{f"late{r}": variant(1, r) for r in roles},
        **{f"early{r}": variant(0, r) for r in roles},
    }
