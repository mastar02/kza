"""WLA4-L. Replay the two ordered WLA4 passes against the sealed WLA3 tape.

The caller authenticates both tapes and the ordered catalog. Each anchor is
paired by order, signal and reader. Timing is measured separately. WLA1 rows
must be valid in the reference but never stand in for a WLA4 prediction.
"""

from io import BytesIO

from experiment import Invalid, require
from hybrid_run import sha
from ma1_score import ERRORS
import profile_stage as stage
from whisper_greedy import ORDERS
import whisper_lateral_decode as prior
from whisper_residual import ARMS

ANCHORS = ("base", "wla2")
FIELDS = ("tokens", "text", "ended")


def _stream(data):
    require(
        type(data) is bytes and 0 < len(data) <= stage.LIMIT and data.endswith(b"\n"),
        "wla4_size",
    )
    return BytesIO(data)


def _rows(stream, order, i, key, arms, tokenizer, skip, begin):
    try:
        return {
            arm: prior._read(
                next(stream, None), order, i, key, arm, tokenizer, skip, begin
            )
            for arm in arms
        }
    except ERRORS:
        raise Invalid("wla4_row") from None


def decode(ledger: bytes, reference: bytes, keys: list[str], tokenizer, skip, begin):
    """Return both passes in catalog order, rejecting any unpaired anchor."""
    tape, baseline = _stream(ledger), _stream(reference)
    n = prior.COUNT
    readings = {o: {a: [None] * n for a in ARMS} for o in ORDERS}
    anchors = {o: dict.fromkeys(ANCHORS, 0) for o in ORDERS}
    for order, i, previous_arms in prior._schedule(keys):
        old = _rows(baseline, order, i, keys[i], previous_arms, tokenizer, skip, begin)
        arms = ARMS if order == "forward" else ARMS[::-1]
        new = _rows(tape, order, i, keys[i], arms, tokenizer, skip, begin)
        for arm in ANCHORS:
            require(
                all(new[arm][field] == old[arm][field] for field in FIELDS),
                "wla4_anchor",
            )
            anchors[order][arm] += 1
        for arm, row in new.items():
            readings[order][arm][i] = row
    require(next(tape, None) is None and next(baseline, None) is None, "wla4_extra")
    require(
        all(v == n for counts in anchors.values() for v in counts.values()),
        "wla4_pairs",
    )

    passes = {
        o: {a: [(r["text"], r["ended"]) for r in rows] for a, rows in by_arm.items()}
        for o, by_arm in readings.items()
    }
    cost = {
        o: {a: prior._cost(rows) for a, rows in by_arm.items()}
        for o, by_arm in readings.items()
    }
    drift = {
        a: {
            field: sum(
                x[field] != y[field]
                for x, y in zip(
                    readings["forward"][a], readings["reverse"][a], strict=True
                )
            )
            for field in FIELDS
        }
        for a in ARMS
    }
    blocked = []
    if any(any(d.values()) for d in drift.values()):
        blocked.append("decoder_order")
    if any(c["limit"] for by_arm in cost.values() for c in by_arm.values()):
        blocked.append("token_limit")
    return passes, dict(
        signals=n,
        rows=n * len(ARMS) * len(ORDERS),
        ledger=sha(ledger),
        reference=sha(reference),
        anchor_pairs=sum(sum(counts.values()) for counts in anchors.values()),
        anchors=anchors,
        cost=cost,
        between_orders=drift,
        blocked_by=blocked,
    )
