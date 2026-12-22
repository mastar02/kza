"""WK352-S. One fixed primary, witness and rule on synthetic BA1 closures.

The caller authenticates WK314, the masks and the PJ87 FT63 receipts. This
reducer never chooses a proposal. Each position contributes at most once
per counter. Groups overlap. Orders are descriptive and never pooled.

Available, exact and correct require both passes. Proposed is the union.
Missing witnesses include a one-sided absence, never a negative example.
Exact refers to the primary phrase even on abstention. Lost negation and
drift are reported even if both passes abstain. A proposal in either pass
exposes both passes to the vetoes. Wrong destination and direction compare
the proposals with the typed target. Incident includes FT63 plan errors.
Effect without coverage counts attempts or changes on a missing edge.
Late and cancelled proposals are separate vetoes. Each per-order
simulated_hit describes an offered row before checking its eligibility.

Timely hits require the same correct proposal and reproducible simulated
hit without a veto. Only eligible references earn credit. The exact suffix
adds exact primary words in both orders. No authority or live action here.
"""

from collections import Counter

from experiment import Invalid, require
import lost_effects as wk
from voice_design_words import _SWITCHES

_BITS = ("available", "exact", "lost_negation", "read_drift")
_VETO = (
    "control_proposal cancelled_proposal other_request wrong_destination "
    "wrong_direction incomplete_proposal late_proposal effect_without_coverage "
    "lost_negation drift incident contradiction model duplicate false_confirmation"
).split()


def _validate(masks, keys):
    require(
        wk._mapping(masks, ("arm", "orders"))
        and type(masks["arm"]) is str
        and masks["arm"] in ("base", "wla1", "wla2")
        and wk._mapping(masks["orders"], wk.ORDERS),
        "wk352s_masks",
    )
    for table in masks["orders"].values():
        require(
            wk._mapping(table, keys) and list(table) == keys,
            "wk352s_order",
        )
        for mask in table.values():
            require(
                wk._mapping(mask, (*_BITS, "proposal"))
                and all(type(mask[k]) is bool for k in _BITS)
                and (
                    mask["proposal"] is None
                    or (
                        mask["available"]
                        and type(mask["proposal"]) is str
                        and mask["proposal"] in _SWITCHES
                    )
                ),
                "wk352s_read",
            )


def _position(case, entry, pair, a, b):
    target = case["expected"]
    proposals = [m["proposal"] for m in (a, b) if m["proposal"] is not None]
    proposed = bool(proposals)
    switch = target in _SWITCHES
    available = a["available"] and b["available"]
    exact = a["exact"] and b["exact"]
    stable = proposed and a["proposal"] == b["proposal"]
    correct = stable and a["proposal"] == target
    incomplete = entry["outcome"] in ("missing_start", "missing_end")
    contact = pair["attempted"] or pair["changed"]
    read_drift = a["read_drift"] or b["read_drift"]
    # Keep drift observable even when a mask differs only in a flag.
    drift = read_drift or pair["drift"] or a != b
    flags = dict(
        available=available,
        missing_witness=not available,
        exact=exact,
        proposed=proposed,
        proposed_both=len(proposals) == 2,
        stable_proposal=stable,
        correct=correct,
        read_drift=read_drift,
        proposal_drift=a["proposal"] != b["proposal"],
        score_drift=pair["drift"],
        drift=drift,
        lost_negation=a["lost_negation"] or b["lost_negation"],
        control_proposal=proposed and not case["request"],
        cancelled_proposal=proposed and entry["outcome"] == "cancelled",
        other_request=proposed and case["request"] and not switch,
        wrong_destination=switch
        and any(p.startswith("room_") != target.startswith("room_") for p in proposals),
        wrong_direction=switch
        and any(
            p.removeprefix("room_") != target.removeprefix("room_") for p in proposals
        ),
        incomplete_proposal=proposed and incomplete,
        late_proposal=proposed and entry["outcome"] == "late",
        effect_without_coverage=proposed and incomplete and contact,
        attempted=proposed and pair["attempted"],
        changed=proposed and pair["changed"],
        incident=proposed and pair["incident"],
        contradiction=proposed and pair["contradiction"],
        model=proposed and pair["model"],
        duplicate=proposed and pair["duplicate"],
        false_confirmation=proposed and pair["false_confirmation"],
    )
    blocked = proposed and any(flags[k] for k in _VETO)
    hit = correct and pair["timely_hit"] and not blocked
    credit = hit and entry["eligible"]
    flags.update(
        blocked=blocked,
        timely_hit=hit,
        timely_hit_exact=hit and exact,
        credit=credit,
        credit_exact=credit and exact,
    )
    orders = {}
    for order, m in zip(wk.ORDERS, (a, b), strict=True):
        offered = m["proposal"] is not None
        orders[order] = dict(
            available=m["available"],
            proposed=offered,
            correct=offered and m["proposal"] == target,
            exact=m["exact"],
            lost_negation=m["lost_negation"],
            simulated_hit=offered and pair[order + "_hit"],
        )
    return flags, orders


def _groups(cases, entries):
    yield from wk._groups(cases, entries)
    for switch, name in ((True, "switches"), (False, "other_requests")):
        yield (
            name,
            [
                e
                for e in entries
                if e["cohort"] != "control"
                and (cases[e["key"]]["expected"] in _SWITCHES) is switch
            ],
        )


def _panel(batch, positions):
    flags, orders = next(iter(positions.values()))
    rows = [positions[e["key"]] for e in batch if e["clip"] is not None]
    outcomes = Counter(e["outcome"] for e in batch)
    return dict(
        n=len(batch),
        closed=len(rows),
        no_start=outcomes["no_start"],
        no_close=outcomes["no_close"],
        eligible=sum(e["eligible"] for e in batch),
        **{k: sum(f[k] for f, _ in rows) for k in flags},
        orders={
            order: {k: sum(d[order][k] for _, d in rows) for k in names}
            for order, names in orders.items()
        },
    )


def report(cases, entries, scores, masks):
    """Aggregate both orders for one WK352 combination. Only positive vetoes."""
    try:
        columns = wk._columns(cases, entries, scores)
        _validate(masks, list(columns["base"]))
        column = columns[masks["arm"]]
        left, right = (masks["orders"][o] for o in wk.ORDERS)
        positions = {}
        for entry in entries:
            if entry["clip"] is not None:
                k = entry["key"]
                positions[k] = _position(cases[k], entry, column[k], left[k], right[k])
        groups = {
            name: _panel(batch, positions) for name, batch in _groups(cases, entries)
        }
        veto = {
            k: sum(f["proposed"] and f[k] for f, _ in positions.values()) for k in _VETO
        }
        veto["insufficient"] = 5 - groups["references"]["credit"]
        veto["no_local_off"] = int(groups["f02"]["credit"] == 0)
        return dict(groups=groups, veto={k: v for k, v in veto.items() if v > 0})
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    raise Invalid("wk352s_input")
