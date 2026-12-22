"""WK334-W. Replay every synthetic WK314 closure through the silent FT63 double.

The driver authenticates the original wave slices, six reading receipts, binary
revision and output files. FT63 binds the ordered cases and scripts, but two
identical batches cannot distinguish arms, directions or revisions on their own.
The fixed single-room delivery, age and quiet tail are experimental assumptions.
A simulated hit gives no credit for actual detection, timing or authorization.
"""

import math

import numpy as np

import delivery_echo as delivery
import delivery_echo_run as echo
from experiment import Invalid, require
from hybrid_run import encode, sha
from live_cache import BANKS
import lost_grid
import lost_inventory
import transfer_score
from voice_design_capture import BAD

ORDERS = ("forward", "reverse")
ARMS = (
    "base",
    "wla1",
    "wla2",
    "base_wla1",
    "base_wla2",
    "wla1_base",
    "wla2_base",
    "reference",
)
RECEIPTS = tuple(f"{order}-{arm}.jsonl" for order in ORDERS for arm in ARMS)
_FIELDS = set(
    "key split cohort origin goal missed eligible outcome reference wave start end clip".split()
)
_AGE_MS = 240


def _stamp(cases, entries, pcm, reads):
    # Includes the first-occurrence order and digest of each immutable f32 clip.
    require(type(pcm) is dict, "wk334w_pcm")
    lost_inventory._population(entries, pcm)
    return sha(encode([list(cases.items()), entries, reads]))


def _closures(cases, entries):
    lost_grid._inventory(entries)
    # FJ1 orders holdout before guard. Preserve the WK314 order, including
    # cancelled controls and every position sharing another position's clip.
    keys = [k for split in BANKS for k, c in cases.items() if c["split"] == split]
    closed = {}
    for key, e in zip(keys, entries, strict=True):
        c = cases[key]
        goal = c["goal"] if c["cohort"] == "reference" else None
        cohort = "control" if not c["request"] else "action" if c["action"] else "query"
        require(
            e.keys() == _FIELDS
            and e["key"] == key
            and e["split"] == c["split"]
            and e["reference"] == c["text"]
            and e["wave"] == c["sha256"]
            and e["cohort"] == cohort
            and e["goal"] == goal
            and e["missed"] is (goal is not None and e["origin"] != "ordinary"),
            "wk334w_identity",
        )
        if e["clip"] is not None:
            require(
                e["end"] <= c["samples"]
                and (
                    e["origin"] == "new"
                    or (cohort == "control" and e["outcome"] == "cancelled")
                ),
                "wk334w_closure",
            )
            closed[key] = e["clip"]
    require(len(closed) == 131, "wk334w_count")
    return closed


def _read(row):
    require(type(row) is dict, "wk334w_read")
    result = delivery._read(row)
    require(row == result, "wk334w_read")
    return result


def _payload(case, samples, rms, script):
    p = dict(
        schema=echo.SCHEMA,
        initial=case["initial"],
        model="silent",
        kind=1,
        score=delivery._f32(0.8, 0, 1),
        solo=True,
        ambiguous=False,
        leading_speech_cut=False,
        rms=rms,
        samples=samples,
        shadow="",
        command_tail="quiet",
        age_ms=_AGE_MS,
        bound_age_ms=_AGE_MS + samples // 16,
        reads=script,
    )
    p["key"] = sha(encode([case["id"], p]))
    echo.receipts._payload(case, p)
    return p


def _plan(cases, entries, pcm, reads):
    bound = {c["id"]: c for c in transfer_score._cases(cases)}
    closed = _closures(bound, entries)
    before = _stamp(cases, entries, pcm, reads)
    rms = {
        pin: delivery._f32(math.sqrt(np.mean(np.square(x, dtype=np.float64))), 0, 1)
        for pin, x in pcm.items()
    }
    require(type(reads) is dict and reads.keys() == set(ORDERS), "wk334w_orders")
    batches = {}
    for order in ORDERS:
        columns = reads[order]
        require(
            type(columns) is dict
            and columns.keys() == set(lost_grid.ARMS)
            and all(
                type(d) is dict and d.keys() == pcm.keys() for d in columns.values()
            ),
            "wk334w_columns",
        )
        checked = {
            a: {pin: _read(r) for pin, r in d.items()} for a, d in columns.items()
        }
        reverse = order == "reverse"
        keys = list(reversed(closed)) if reverse else list(closed)
        for arm in reversed(ARMS) if reverse else ARMS:
            payloads = {}
            for k in keys:
                pin, c = closed[k], bound[k]
                if arm == "reference":
                    script = [dict(checked["base"][pin], text=c["text"])]
                else:
                    script = [checked[engine][pin] for engine in arm.split("_")]
                payloads[k] = _payload(c, pcm[pin].size, rms[pin], script)
            batches[f"{order}-{arm}.jsonl"] = (
                payloads,
                echo._batch(list(payloads.values())),
            )
    return bound, closed, before, batches


def evaluate(cases, entries, pcm, reads, execute, stored=None):
    """Preflight all 16 scripts. Replay validates the same scripts without execution."""
    try:
        bound, closed, before, batches = _plan(cases, entries, pcm, reads)
    except BAD:
        raise Invalid("wk334w_inputs") from None
    require(
        callable(execute)
        if stored is None
        else type(stored) is dict and stored.keys() == batches.keys(),
        "wk334w_source",
    )
    files, inputs, results = {}, {}, {}
    for name, (payloads, body) in batches.items():
        raw = execute(body) if stored is None else stored[name]
        observed = echo.evaluate(raw, bound, payloads)
        files[name] = raw
        inputs[name] = sha(body)
        results[name] = {k: observed[k] for k in closed}
    try:
        require(_stamp(cases, entries, pcm, reads) == before, "wk334w_changed")
    except BAD:
        raise Invalid("wk334w_changed") from None
    scores = {
        order: {arm: results[f"{order}-{arm}.jsonl"] for arm in ARMS}
        for order in ORDERS
    }
    return {n: files[n] for n in RECEIPTS}, {n: inputs[n] for n in RECEIPTS}, scores
