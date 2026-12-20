"""WT102-B. Connect all six synthetic CT2 traversals to the inert FT58 router.

WT102-D records execution order. WLA6-R expects both orders indexed by the
original PCM keys. Here True means the worker returned a string (even empty).
There is no decoder EOS observation, command admission or action.
"""

import ct2_outcome as outcome
import ct2_reads
from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_capture import BAD
import whisper_edges_router as route


def _batches(pcm, tapes):
    require(
        type(tapes) is dict and tapes.keys() == set(outcome.ORDERS), "wt102b_orders"
    )
    aligned = {}
    for order in outcome.ORDERS:
        tape = tapes[order]
        require(type(tape) is dict and tape.keys() == set(outcome.ARMS), "wt102b_arms")
        aligned[order] = {}
        for arm in outcome.ARMS:
            rows = ct2_reads.validate(tape[arm], pcm, order)
            if order == "reverse":
                rows = reversed(rows)
            aligned[order][arm] = [(row["text"], True) for row in rows]

    # A 4,608-key CT2 catalog can exceed WLA6's 4,279-key bound. Check the
    # full union for UTF-8 collisions before dispatching even the first batch.
    keys, seen, batches = list(pcm), {}, []
    limit = route.inputs.MAX_INPUTS
    for start in range(0, len(keys), limit):
        span = slice(start, start + limit)
        batch = keys[span]
        passes = {
            order: {arm: column[span] for arm, column in arms.items()}
            for order, arms in aligned.items()
        }
        texts = route._texts(batch, passes)
        for digest, text in texts.items():
            require(seen.setdefault(digest, text) == text, "wt102b_collision")
        batches.append((batch, passes, texts.keys()))
    return batches


def _binding(pcm, tapes):
    # Include scores and timings, even though only text reaches the router.
    return tuple(pcm), tuple(
        sha(encode(tapes[o][a])) for o in outcome.ORDERS for a in outcome.ARMS
    )


def inspect(root, binary, pin, pcm, tapes):
    """Return one verified in-memory receipt per distinct UTF-8 response."""
    try:
        batches = _batches(pcm, tapes)
        before = _binding(pcm, tapes)
        receipts = {}
        for keys, passes, expected in batches:
            rows = route.inspect(root, binary, pin, keys, passes)
            require(type(rows) is dict and rows.keys() == expected, "wt102b_coverage")
            for digest, row in rows.items():
                require(type(row) is dict, "wt102b_receipt")
                if digest in receipts:
                    require(encode(receipts[digest]) == encode(row), "wt102b_repeat")
                else:
                    receipts[digest] = row.copy()
        # Revalidate PCM, effective order, exact text union and receipt types.
        outcome._columns(pcm, tapes, receipts)
        require(before == _binding(pcm, tapes), "wt102b_changed")
        return receipts
    except BAD:
        raise Invalid("wt102b_input") from None
