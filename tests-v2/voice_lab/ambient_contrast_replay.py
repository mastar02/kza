"""PC4-C. Pair cold and continuous scores on real, sample-aligned frames."""

from collections import Counter

import numpy as np

import probe_links as pc3
import quiet_floor as cold
from causal_cover_cache import probability
from experiment import Invalid, require
from flow_pairs_score import POSITIONS
from rearm_proof_inputs import FRAME

GATES = cold.GATES
LEAD, TAIL, WARM = cold.LEAD, cold.TAIL, pc3.WARM


def replay(pcm, oracle, stream, heads):
    """Use the tested independent scan and demand exact public peak parity."""
    require(
        pcm.dtype == np.float32
        and pcm.ndim == 1
        and 0 < pcm.size <= cold.CHECK * FRAME
        and pcm.size % FRAME == 0,
        "replay_samples",
    )
    n = pcm.size // FRAME
    scores = cold.scan(np.pad(pcm, (LEAD * FRAME, TAIL * FRAME)), stream, heads)
    answer = oracle.evaluate(pcm)
    require(answer is not None and answer.recipe == cold.signal.RECIPE, "replay")
    actual, synthetic = {}, {}
    for name, gate in GATES.items():
        # WakeReplay sets the output to zero until the head has a full window.
        padded = [s if s is not None else 0.0 for s in scores[name]]
        measured = padded[LEAD:]
        peak = max(measured)
        index = measured.index(peak) + 1
        require(
            len(measured) == n + TAIL
            and type(getattr(answer, name + "_frame")) is int
            and type(getattr(answer, name + "_peak")) is float
            and index == getattr(answer, name + "_frame")
            and peak == getattr(answer, name + "_peak"),
            "peak_or_first_frame",
        )
        actual[name] = measured[:n]
        synthetic[name] = dict(
            lead_crossings=sum(s >= gate for s in padded[:LEAD]),
            tail_crossings=sum(s >= gate for s in measured[n:]),
            tail_only=max(measured[:n]) < gate <= peak,
            replay_peak=peak,
            replay_peak_frame=index,
            peak_in_tail=index > n,
        )
    return actual, synthetic


def continuous(records):
    return {k: [probability(score[k]) for score in records] for k in (*GATES, "bank")}


def _mask(values):
    return [
        int(a >= GATES["primary"]) | (int(b >= GATES["probe"]) << 1)
        for a, b in zip(values["primary"], values["probe"], strict=True)
    ]


def _crossings(values, gate, offset):
    ticks = [i for i, x in enumerate(values) if x >= gate]
    peak = max(values)
    return dict(
        peak=peak,
        peak_frame=values.index(peak) + 1,
        first=ticks[0] + 1 if ticks else None,
        n=len(ticks),
        wave_warm=sum(offset + i < WARM for i in ticks),
        clip_start=sum(i < WARM for i in ticks),
    )


def _compare(a, b, bit, offset):
    result = {key: 0 for key in ("neither", "cold_only", "continuous_only", "both")}
    startup = dict(result)
    measured = dict(result)
    names = list(result)
    for i, (cold_bit, prior_bit) in enumerate(zip(a, b, strict=True)):
        cell = names[int(bool(cold_bit & bit)) + 2 * int(bool(prior_bit & bit))]
        result[cell] += 1
        if i < WARM:
            startup[cell] += 1
        if i + offset >= WARM:
            measured[cell] += 1
    return dict(all_real=result, clip_start=startup, after_pc3_warmup=measured)


def _place(frame, zone):
    left = frame * FRAME
    right = left + FRAME
    if right <= zone["onset"]:
        return "before"
    if left >= zone["end"]:
        return "after"
    return "inside" if zone["onset"] <= left and right <= zone["end"] else "edge"


def _anchor(bits, offset, zones):
    first = next((i for i, b in enumerate(bits) if b & 2), None)
    if first is None:
        return dict(first=None, exclusive=False, group=None)
    # Never replace a missed/censored first crossing with a later opportunity.
    place = offset + first
    result = dict(first=place + 1, exclusive=not any(b & 1 for b in bits), group=None)
    if place < WARM:
        return result
    # _groups skips 32 ticks. Align its first *measured* tick to the later of
    # clip start and PC3 warm-up end. No lead/tail zeros supply a quiet margin.
    skip = max(0, WARM - offset)
    measured = [0] * WARM + bits[skip:]
    shift = offset + skip - WARM
    for left, right, kind, margin in pc3._groups(measured):
        if left + shift <= place < right + shift:
            result["group"] = dict(
                kind=kind,
                margin=margin,
                place=pc3._locate(
                    (left + shift) * FRAME, (right + shift) * FRAME, zones
                ),
            )
            return result
    raise Invalid("missing_probe_group")


def _band(bits, bit, offset, zone):
    counts = Counter(_place(offset + i, zone) for i, b in enumerate(bits) if b & bit)
    return {k: counts[k] for k in ("before", "inside", "edge", "after")}


def _position(bits, anchors, offset, zone, pos):
    bands = {
        source: {
            k: _band(sequence, bit, offset, zone)
            for k, bit in (("primary", 1), ("probe", 2))
        }
        for source, sequence in bits.items()
    }
    a, b = bits["cold"], bits["continuous"]
    aligned = [
        (x, y)
        for i, (x, y) in enumerate(zip(a, b, strict=True))
        if _place(offset + i, zone) == "inside"
    ]
    primary = any(x & y & 1 for x, y in aligned)
    probe = any(x & y & 2 for x, y in aligned)
    first = anchors["cold"]["first"]
    common_first = (
        first is not None
        and first == anchors["continuous"]["first"]
        and first > WARM
        and _place(first - 1, zone) == "inside"
    )
    exclusive = common_first and all(x["exclusive"] for x in anchors.values())
    strict = exclusive and all(
        x["group"] == dict(kind="probe", margin="complete", place=pos)
        for x in anchors.values()
    )
    return dict(
        bands=bands,
        cold_primary=bool(bands["cold"]["primary"]["inside"]),
        cold_probe=bool(bands["cold"]["probe"]["inside"]),
        continuous_primary=bool(bands["continuous"]["primary"]["inside"]),
        continuous_probe=bool(bands["continuous"]["probe"]["inside"]),
        joint_primary=primary,
        joint_probe=probe,
        joint_either=primary or probe,
        solo_probe_frame=any(x == y == 2 for x, y in aligned),
        first_aligned=common_first,
        exclusive=exclusive,
        strict=strict,
    )


def contrast(clip, values, measured, zones):
    """Keep full-wave timing for comparisons. Emit only bounded clip summaries."""
    offset, stop = clip["start"] // FRAME, clip["end"] // FRAME
    n = stop - offset
    require(
        n > 0 and all(len(values[k]) == n and stop <= len(measured[k]) for k in GATES),
        "frame_alignment",
    )
    views = dict(cold=values, continuous={k: measured[k][offset:stop] for k in GATES})
    bits = {key: _mask(scores) for key, scores in views.items()}
    anchors = {key: _anchor(sequence, offset, zones) for key, sequence in bits.items()}
    return dict(
        real_frames=n,
        wave_warm_frames=max(0, min(WARM - offset, n)),
        clip_start_frames=min(WARM, n),
        heads={
            k: dict(
                cold=_crossings(values[k], gate, offset),
                continuous=_crossings(views["continuous"][k], gate, offset),
                before_clip=sum(x >= gate for x in measured[k][:offset]),
                after_clip=sum(x >= gate for x in measured[k][stop:]),
                paired=_compare(bits["cold"], bits["continuous"], bit, offset),
            )
            for (k, gate), bit in zip(GATES.items(), (1, 2), strict=True)
        },
        anchors=anchors,
        positions={
            pos: _position(bits, anchors, offset, z, pos)
            for pos, z in zip(POSITIONS, zones, strict=True)
            if clip["start"] < z["end"] and clip["end"] > z["onset"]
        },
    )
