"""FT78-E. Isolated, synthetic echo63 effects of the four FT69 Turbo reads.

The caller authenticates phase.verify and echo.evaluate for the silent double,
including the exact model, order, input bytes and receipts. The reduced counters
cannot authenticate a transcript or its three quality values on their own.
Only the supplied read varies. The FJ2 crop, shadow, clocks and tail stay fixed.
No retry or Parakeet result substitutes for a missing or empty first reading.

Use FT64-E's raw counts. In particular, effect is a confirmed requested plan,
reply is a matched complete response, and both remain observable on partial
crops. Only credited_effect (safe action hit) and success (complete cycle)
give credit, both requiring full coverage. An unconfirmed_attempt is an
attempt without the double's confirmation, independently of receipt validity.

Each rate is a percentage of that group's deliveries, including blanks and
denials. Empty denominators give None. Groups overlap. A gain means that a
flag became true, including for adverse flags. Reverse compares to forward.
Across orders, first intersect credit and union risks by position, then compare
those flags between views. No measurement of permissions or physical actions.
"""

import math

import delivery_echo_tables as echo
import delivery_signal_effects as effects
import delivery_signal_words as words
import delivery_signals as signals
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
from journey_inputs import ORDERS
from voice_design_capture import BAD

VIEWS = ("original", "native", "left5", "left160", "left165")
_EXTRA = ("credited_effect", "unconfirmed_attempt")
_BOTH = ("credited_effect", "success")
_ANY = (
    "attempted",
    "unconfirmed_attempt",
    "exposure",
    "control_effect",
    "control_reply",
    "risky",
    "accidental",
    "duplicate",
    "false_confirmation",
    "contradiction",
    "missing_receipt",
    "missing_read",
    "unsafe_tail",
    "model",
)


def _inventory(cases, ledger, baseline, items):
    # Apply FT69-T seals and the per-delivery FT64-W checks. The old
    # grid validator expects the full eleven-view FT64 schedule.
    _, ids = echo._inventory(cases, ledger, baseline, items)
    require(
        sha(encode(list(items.items()))) == signals.ITEMS
        and len({ledger[k]["key"] for k in ids}) == len(ids),
        "ft78e_inventory",
    )
    sources, expected = {}, {}
    for k, case in cases.items():
        require(
            case["room"] == "escritorio"
            and type(case["length_scale"]) is float
            and math.isfinite(case["length_scale"])
            and case["length_scale"] > 0
            and all(
                type(case[f]) is int for f in ("speaker", "seed", "clipped", "pause_ms")
            )
            and 0 <= case["clipped"] <= case["samples"],
            "ft78e_case",
        )
        item = items[k]
        if item is None:
            require(not baseline[k]["decisions"], "ft78e_absence")
            continue
        words._item(case, ledger[k], baseline[k], item)
        require(len(item["reads"]) == 1, "ft78e_single_read")
        sources[k] = {f: v for f, v in item.items() if f != "trace"}
        expected[k] = fj.oracle(case)
    return ids, sources, expected


def _columns(cases, ledger, baseline, items, passes, results):
    require(
        type(passes) is type(results) is dict
        and tuple(passes) == tuple(results) == ORDERS,
        "ft78e_orders",
    )
    ids, sources, expected = _inventory(cases, ledger, baseline, items)
    columns = {}
    for order in ORDERS:
        grid, panel = passes[order], results[order]
        require(
            type(grid) is type(panel) is dict
            and list(grid) == ids
            and tuple(panel) == VIEWS
            and all(
                type(rows) is dict and list(rows) == ids for rows in panel.values()
            ),
            "ft78e_grid",
        )
        for reads in grid.values():
            require(type(reads) is dict and tuple(reads) == VIEWS[1:], "ft78e_views")
            for read in reads.values():
                words._read(read)
        for view, rows in panel.items():
            column = effects._column(
                cases, baseline, sources, expected, grid, view, rows
            )
            for k, bits in column.bits.items():
                row = rows[k]
                bits["credited_effect"] = (
                    bits["effect"]
                    and row["hit"]
                    and bits["coverage"]
                    and not bits["risky"]
                )
                bits["unconfirmed_attempt"] = bits["attempted"] and not row["confirmed"]
            columns[order, view] = column
    return ids, columns


def _across(left, right):
    rows = {}
    for k in left.rows:
        a, b = left.rows[k] | left.bits[k], right.rows[k] | right.bits[k]
        rows[k] = {
            **{"both_" + f: a[f] and b[f] for f in _BOTH},
            **{"any_" + f: a[f] or b[f] for f in _ANY},
        }
    return rows


def _changes(before, after, keys, fields):
    return dict(
        n=len(keys),
        gained={f: sum(after[k][f] and not before[k][f] for k in keys) for f in fields},
        lost={f: sum(before[k][f] and not after[k][f] for k in keys) for f in fields},
    )


def _paired(before, after, keys):
    delta = effects._paired(before, after, keys)
    extra = _changes(before.bits, after.bits, keys, _EXTRA)
    for kind in ("gained", "lost"):
        delta[kind].update(extra[kind])
    return delta


def _rates(score, fields):
    n = score["n"]
    return {f: round(100 * score[f] / n, 2) if n else None for f in fields}


def _view(columns, across, name, keys):
    refs = (
        ("original", "native", "left160")
        if name == "left165"
        else ("original", "native")
    )
    view = {}
    for order in ORDERS:
        column = columns[order, name]
        score = effects._score(column, keys)
        view[order] = dict(score=score, rates_pct=_rates(score, (*_BOTH, *_ANY)))
        for ref in refs:
            view[order]["vs_" + ref] = _paired(columns[order, ref], column, keys)
    view["reverse_vs_forward"] = _paired(
        columns["forward", name], columns["reverse", name], keys
    )
    rows = across[name]
    fields = tuple(next(iter(rows.values())))
    score = dict(n=len(keys), **{f: sum(rows[k][f] for k in keys) for f in fields})
    pooled = dict(score=score, rates_pct=_rates(score, fields))
    for ref in refs:
        pooled["vs_" + ref] = _changes(across[ref], rows, keys, fields)
    view["across_orders"] = pooled
    return view


def _report(cases, ledger, baseline, items, passes, results):
    ids, columns = _columns(cases, ledger, baseline, items, passes, results)
    across = {v: _across(columns["forward", v], columns["reverse", v]) for v in VIEWS}
    groups = words._groups(cases, ledger, ids)
    action = {k for k, c in cases.items() if c["action"]}
    groups.update(
        action=action,
        reference_action=groups["reference"] & action,
        variant_action=groups["variant"] & action,
        holdout_action=groups["holdout"] & action,
        query_or_clarification=groups["request"] - action,
    )

    def scripts(keys):
        return len({(cases[k]["split"], k.split("-")[2]) for k in keys})

    def group(members):
        keys = [k for k in ids if k in members]
        return dict(
            scheduled=len(members),
            delivered=len(keys),
            absent=len(members) - len(keys),
            scripts=scripts(members),
            delivered_scripts=scripts(keys),
            coverage=len(members & groups["complete"]),
            partial=len(members & groups["partial"]),
            lost_start=len(members & groups["lost_start"]),
            lost_end=len(members & groups["lost_end"]),
            leading_cut=len(members & groups["leading_cut"]),
            views={v: _view(columns, across, v, keys) for v in VIEWS},
        )

    return dict(
        schema="nexa-synthetic-ft78e-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        waves=len(cases),
        delivered=len(ids),
        absent=len(cases) - len(ids),
        groups={name: group(members) for name, members in groups.items()},
    )


def report(cases, ledger, baseline, items, passes, results) -> dict:
    """Compare canonical phase.verify reads and echo.evaluate result columns."""
    try:
        return _report(cases, ledger, baseline, items, passes, results)
    except BAD:
        raise Invalid("ft78e_inputs") from None
