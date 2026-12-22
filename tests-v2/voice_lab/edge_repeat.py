"""LP206-V. Attribute synthetic CPU repeat differences to every source position.

The caller authenticates the two inventories and the reader, precision and
receipt for each traversal. A CT2 row alone carries no engine identity. A PCM
shared by multiple slots or margins contributes to every use in its own run.
"""

import edge_bank as bank
from edge_middle import FRAME
from experiment import Invalid, require
from hybrid_run import encode
import resume_cost as cost
from voice_design_capture import BAD

_FIELDS = dict(
    text="text_changed",
    words="words_changed",
    scores="scores_changed",
    any_changed="any_changed",
)


def _bind(data):
    require(type(data) is tuple and len(data) == 3, "lp206v_input")
    groups, pcm, grid = data
    require(
        type(groups) is type(pcm) is type(grid) is dict
        and all(type(rows) is tuple for rows in groups.values())
        and encode(bank.fingerprint(groups, pcm)) == encode(grid),
        "lp206v_inventory",
    )
    return groups, pcm


def _aligned(outer, inner):
    for suite, rows in outer.items():
        require(len(rows) == len(inner[suite]), "lp206v_length")
        for (i, slot, tags, a), (j, peer, labels, b) in zip(
            rows, inner[suite], strict=True
        ):
            s0 = a["current"]
            rest = b["current"], b["candidate"], a["candidate"]
            require(
                i == j
                and peer is slot
                and labels == tags
                and all(
                    view["end"] == s0["end"]
                    and view["start"] == s0["start"] - n * FRAME
                    for n, view in enumerate(rest, 1)
                ),
                "lp206v_alignment",
            )


def _pair(groups, pcm, tapes, arm):
    direct, reverse = (
        cost.ct2_reads.validate(tapes[o][arm], pcm, o) for o in cost.ORDERS
    )
    # Validate the order before the keyed join. Ignore all three clocks.
    by_key = {r["key"]: r for r in reverse}
    changes = {name: set() for name in _FIELDS}
    for left in direct:
        key = left["key"]
        right = by_key[key]
        if left["text"] != right["text"]:
            changes["text"].add(key)
            if cost.words(left["text"]) != cost.words(right["text"]):
                changes["words"].add(key)
        if any(left[k] != right[k] for k in cost.SCORES):
            changes["scores"].add(key)
    changes["any_changed"] = changes["text"] | changes["scores"]

    # Check the unique-key totals against the cost report only after mapping
    # back to slots. Never compare those totals to the number of positions.
    seen = {name: set() for name in _FIELDS}
    result = []
    for view in ("current", "candidate"):
        suites = {}
        for suite, rows in groups.items():
            panel = dict(n=len(rows), **{name: [] for name in _FIELDS})
            for i, _, _, parts in rows:
                key = parts[view]["key"]
                for name, keys in changes.items():
                    if key in keys:
                        panel[name].append(i)
                        seen[name].add(key)
            suites[suite] = panel
        result.append(suites)
    totals = cost._stability(direct, reverse)
    require(
        seen == changes and all(len(seen[k]) == totals[t] for k, t in _FIELDS.items()),
        "lp206v_coverage",
    )
    return result


def report(outer, inner, outer_tapes, inner_tapes):
    """Return arm → margin → suite, with original zero-based slot indices."""
    try:
        outside, a = _bind(outer)
        inside, b = _bind(inner)
        _aligned(outside, inside)
        cost._grid(outer_tapes)
        cost._grid(inner_tapes)
        result = {}
        for arm in cost.ARMS:
            s0, s3 = _pair(outside, a, outer_tapes, arm)
            s1, s2 = _pair(inside, b, inner_tapes, arm)
            result[arm] = dict(s0=s0, s1=s1, s2=s2, s3=s3)
        return result
    except (BufferError, *BAD):
        raise Invalid("lp206v_input") from None
