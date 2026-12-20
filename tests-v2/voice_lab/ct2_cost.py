"""WT102-T. Slot clocks on distinct synthetic reader inputs, never by position.

The caller authenticates the inventory and runs. Validate all six complete
traversals in their actual order, then compare only matching PCM digests.
Each arm and order pays for every unique signal once, including empty returns.
Duration bands have an exclusive lower and an inclusive upper edge.

Percentiles use nearest rank in the field's original units. Each RTF divides
the sum of that clock by total input duration. wall_ns is elapsed time around
transcribe_blocking, worker_ms is its internal integer clock, and cpu_ns counts
process CPU time, which can exceed elapsed time. These are neither GPU timers
nor end-to-end latencies. Model loading and other launcher work are excluded.
"""

import ct2_reads
from experiment import Invalid, require
from factor_reads import F32, SCORES
from measure import HZ, percentiles
from voice_design_capture import BAD
from whisper_edges_words import ARMS, ORDERS

_CLOCKS = dict(worker_ms=1_000, wall_ns=1_000_000_000, cpu_ns=1_000_000_000)
_BANDS = {"le_1s": 1, "gt_1s_le_2s": 2, "gt_2s_le_4s": 4, "gt_4s_le_7s": 7}


def _summary(rows):
    samples = sum(row["samples"] for row in rows)
    result = dict(n=len(rows), samples=samples)
    for clock, scale in _CLOCKS.items():
        times = [row[clock] for row in rows]
        total = sum(times)
        result[clock] = dict(
            percentiles(times),
            max=max(times, default=None),
            total=total,
            rtf=total * HZ / (scale * samples) if samples else None,
        )
    return result


def _cost(rows):
    bands = {k: [] for k in _BANDS}
    for row in rows:
        for k, seconds in _BANDS.items():
            if row["samples"] <= seconds * HZ:
                bands[k].append(row)
                break
        else:
            raise Invalid("wt102t_duration")
    return dict(_summary(rows), by_duration={k: _summary(v) for k, v in bands.items()})


def _compare(forward, reverse):
    # Exact worker text (no normalization) and wire bits, including signed zero.
    other = {row["key"]: row for row in reverse}
    text, scores = set(), {field: set() for field in SCORES}
    for row in forward:
        key = row["key"]
        peer = other[key]
        if row["text"] != peer["text"]:
            text.add(key)
        for field in SCORES:
            if F32.pack(row[field]) != F32.pack(peer[field]):
                scores[field].add(key)
    drift = set().union(*scores.values())
    changed = len(text | drift)
    return dict(
        n=len(forward),
        changed=changed,
        unchanged=len(forward) - changed,
        text=len(text),
        scores=len(drift),
        both=len(text & drift),
        text_only=len(text - drift),
        scores_only=len(drift - text),
        by_score={field: len(keys) for field, keys in scores.items()},
    )


def report(pcm, tapes) -> dict:
    """Aggregate WT102-D traversals without exposing identifiers or transcripts."""
    try:
        require(
            type(tapes) is dict
            and tapes.keys() == set(ORDERS)
            and all(type(k) is str for k in tapes),
            "wt102t_orders",
        )
        for order in ORDERS:
            arms = tapes[order]
            require(
                type(arms) is dict
                and arms.keys() == set(ARMS)
                and all(type(k) is str for k in arms),
                "wt102t_arms",
            )
            for arm in ARMS:
                ct2_reads.validate(arms[arm], pcm, order)
        return dict(
            schema="nexa-synthetic-wt102-cost-v1",
            synthetic_only=True,
            scope="unique_signals_slot_only",
            eos_observed=False,
            production_authorized_by_report=False,
            hz=HZ,
            n=len(pcm),
            samples=sum(x.size for x in pcm.values()),
            by_order_change={
                arm: _compare(tapes["forward"][arm], tapes["reverse"][arm])
                for arm in ARMS
            },
            **{
                order: {arm: _cost(tapes[order][arm]) for arm in ARMS}
                for order in ORDERS
            },
        )
    except BAD:
        raise Invalid("wt102t_input") from None
