"""LP288-S. Select observed residual extensions from synthetic native replays.

The caller authenticates FT97, the packet plan and both traversals, and checks
the selected positions against the complete comparison and historical drift.
No interval is constructed from marks, text or inferred remaining capacity.
"""

from bridge_proof_inputs import FRAME
import edge_inventory as edge
from experiment import Invalid, require
from hybrid_run import encode
from voice_design_capture import BAD


def _change(i, left, right):
    record = edge.wire.Record(i, left["frames"], left["bytes_sha256"])
    disabled, current = left["arms"]
    repeat, candidate = edge.wire.validate(right, record, "ab")["arms"]
    require(encode(disabled) == encode(repeat), "lp288_disabled")
    delta = edge.effects._delta(current, candidate)
    if delta == "same":
        return None
    # The closed wire schema and "earlier" bind the end, counters, replies,
    # veto, origin and all other publications. Only the first start may move.
    require(delta == "earlier", "lp288_delta")
    a, b = current["clips"][0], candidate["clips"][0]
    require(
        a["kind"] == 1
        and a["solo"]
        and not a["ambiguous"]
        and not a["leading_speech_cut"],
        "lp288_primary",
    )
    require(
        a["end"] - a["start"] in (48 * FRAME, 49 * FRAME)
        and b["end"] - b["start"] == 50 * FRAME,
        "lp288_length",
    )
    return a, b


def select(suite, slots, left, right, pcm):
    """Return (position, FT97 groups, paired spans) in original schedule order."""
    # Self-comparison checks the schedule, holes, source PCM, marks and all
    # reference packets once, without applying LP200's three-frame change rule.
    edge.select(suite, slots, left, left, {})
    require(
        type(pcm) is dict and type(right) is list and len(right) == len(left),
        "lp288_population",
    )
    staged = pcm.copy()
    selected = []
    try:
        for i, (slot, a, b) in enumerate(zip(slots, left, right, strict=True)):
            if a is None:
                require(b is None, "lp288_hole")
                continue
            clips = _change(i, a, b)
            if clips is not None:
                groups = tuple(edge.ft97._groups(suite, i, slot))
                selected.append((i, groups, edge._parts(staged, slot[1], clips)))
    except (BufferError, *BAD):
        raise Invalid("lp288_input") from None
    pcm.update(staged)
    return tuple(selected)
