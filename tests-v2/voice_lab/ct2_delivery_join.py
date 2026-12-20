"""WT127-I. Bind sealed FT82 deliveries to the native WT102 BA1 readings.

The caller authenticates both experiments. Reconcile every case before
projecting the first deliveries. The short and pause columns participate in
WT102 inventory validation only. A returned string, including an empty one,
does not establish EOS. No tail, grant or action is assigned here.
"""

import ct2_outcome as outcome
from ct2_outcome import ARMS, ORDERS
import ct2_reads
from experiment import Invalid, require
from hybrid_run import encode
import phase_effects as effects
from voice_design_capture import BAD

VIEWS = (
    "original",
    "native",
    *ARMS,
    *(arm + "_text" for arm in ARMS),
    *(arm + "_full" for arm in ARMS),
)


def _columns(pcm, tapes):
    require(type(tapes) is dict and tuple(tapes) == ORDERS, "wt127i_orders")
    columns = {}
    for order in ORDERS:
        tape = tapes[order]
        # The reverse acquisition also reverses the arm schedule.
        arms = ARMS if order == "forward" else ARMS[::-1]
        require(type(tape) is dict and tuple(tape) == arms, "wt127i_arms")
        columns[order] = {
            arm: {row["key"]: row for row in ct2_reads.validate(tape[arm], pcm, order)}
            for arm in ARMS
        }
    return columns


def _positions(data, slots, layout):
    keys, grid, _, _, _, joined, _, _ = data
    cases, ledger, _, items, passes = grid
    require(
        type(keys) is list
        and len(keys) == 312
        and type(cases) is dict
        and len(cases) == len(slots) == len(layout) == 1204
        and encode(list(cases.items())) == encode([(c["id"], c) for c, _, _ in slots]),
        "wt127i_cases",
    )
    require(
        all(
            type(group) is dict
            and tuple(group) == ORDERS
            and all(
                type(rows) is dict and list(rows) == keys for rows in group.values()
            )
            for group in (passes, joined)
        ),
        "wt127i_schedule",
    )
    positions = {}
    for k, row in zip(cases, layout, strict=True):
        entry, part = ledger[k], row["native"]
        if entry is None:
            require(part is items[k] is None, "wt127i_missing")
            continue
        require(
            type(part) is dict
            and encode(part)
            == encode(
                dict(
                    start=entry["begin"],
                    end=entry["end"],
                    key=entry["key"],
                    closed=None,
                )
            ),
            "wt127i_native",
        )
        positions[k] = part["key"]
    require(list(positions) == keys, "wt127i_keys")
    return positions


def _views(read, recorded, greedy, columns, key):
    require(
        type(recorded) is type(greedy) is dict
        and tuple(recorded) == effects.VIEWS[1:]
        and tuple(greedy) == (*effects.VIEWS[1:], *ARMS)
        and encode({v: greedy[v] for v in recorded}) == encode(recorded)
        and encode(recorded["native"]) == encode(read),
        "wt127i_reference",
    )
    views = {"original": read.copy(), "native": read.copy()}
    for arm in ARMS:
        candidate = greedy[arm]
        require(
            type(candidate) is dict
            and encode(candidate) == encode(dict(read, text=candidate["text"])),
            "wt127i_greedy",
        )
        views[arm] = candidate.copy()
    for arm in ARMS:
        views[arm + "_text"] = dict(read, text=columns[arm][key]["text"])
    for arm in ARMS:
        views[arm + "_full"] = {k: columns[arm][key][k] for k in read}
    for result in views.values():
        effects.words._read(result)
    return views


def join(data, slots, pcm, layout, tapes):
    """Return order -> published case ID -> view -> independent four-field read."""
    try:
        positions = _positions(data, slots, layout)
        keys, grid, _, _, _, joined, _, _ = data
        _, _, _, items, passes = grid
        # Recheck the FJ2 inventory and single-read constraint. WT102 independently
        # hashes the real unpadded slices, then validates each complete PCM tape.
        require(effects._inventory(*grid[:4])[0] == keys, "wt127i_inventory")
        outcome._grid("ba1", slots, pcm, layout)
        columns = _columns(pcm, tapes)
        return {
            order: {
                k: _views(
                    items[k]["reads"][0],
                    passes[order][k],
                    joined[order][k],
                    columns[order],
                    key,
                )
                for k, key in positions.items()
            }
            for order in ORDERS
        }
    except BAD:
        raise Invalid("wt127i_structure") from None
