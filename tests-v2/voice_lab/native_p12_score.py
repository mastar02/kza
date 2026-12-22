"""WK475. Paired synthetic FJ2 outcomes from authenticated, aligned readings.

The caller authenticates the origin, inventory and acquisition of both series
and checks crop identity, timing, corrections and WER. This module checks the
scheduled conditions and compares the supplied FJ2 projections only.
A command bit means a publication occurred. It cannot identify a replaced
crop or attribute a publication to a particular detector.
"""

from collections import defaultdict

import control_expansion
import journey_delta as delta
import journey_inputs as inputs
import journey_reasons as reasons
from experiment import require

_SIZES = {"reference": 80, "variant": 142, "control": 982}
_ARMS = ("ordinary", "probe")


def _inventory(cases, cohort, series):
    require(type(cohort) is str and cohort in _SIZES, "wk475_cohort")
    require(type(series) is dict and series.keys() == set(_ARMS), "wk475_arms")
    orders = ("forward",) if cohort == "control" else ("forward", "reverse")
    for arm in _ARMS:
        require(
            type(series[arm]) is dict and series[arm].keys() == set(orders),
            "wk475_orders",
        )
    # _adapted preserves traversal order. Only pair by ID after checking it.
    for order in orders:
        expected = [
            condition
            for batch in range((_SIZES[cohort] + 79) // 80)
            for condition in inputs.schedule(
                cases, dict(inputs.DEFAULTS, arm=cohort, order=order, batch=batch)
            )
        ]
        keys = tuple(c["id"] for c in expected)
        for arm in _ARMS:
            readings = series[arm][order]
            require(
                type(readings) is dict
                and len(keys) == _SIZES[cohort]
                and tuple(readings) == keys,
                "wk475_inventory",
            )
            require(
                all(
                    type(readings[c["id"]]) is dict
                    and readings[c["id"]].get("condition") == c
                    for c in expected
                ),
                "wk475_condition",
            )
    return orders


def _flags(wave, control, repeat):
    left, right = wave["before"], wave["after"]
    a, b = left["bits"], right["bits"]
    # Incidents on the ordinary arm are still incidents in this experiment.
    for bit in ("risky", *delta._SIMPLE_RISKS):
        if a[bit] or b[bit]:
            yield bit
    for bit in delta._PROTECTED + (() if control else ("command", "detected")):
        if a[bit] and not b[bit]:
            yield "lost_" + bit
    if repeat:
        if wave["changes"] or wave["bit_changes"]:
            yield "repeat_divergence"
        if wave["hidden"]:
            yield "repeat_hidden_divergence"
    elif control:
        if b["exposure"] and not a["exposure"]:
            yield "new_control_exposure"
        if b["admitted"]:
            yield "control_admitted"
        if b["attempted"] or right["labels"]["state_change"] == "observed":
            yield "control_contact"
    elif not b["coverage"]:
        for bit in ("admitted", "effect"):
            if b[bit] and (a["coverage"] or not a[bit]):
                yield "new_uncovered_" + bit


def _routes(total):
    """Closed FJ2 labels for changed routes, with only integer leaves."""
    changes = {}
    for axis, moves in total["transitions"].items():
        changes[axis] = {}
        for move in moves:
            changes[axis].setdefault(move["before"], {})[move["after"]] = move["n"]
    return dict(total, transitions=changes)


def _pair(cases, left, right, union, *, control=False, repeat=False):
    routes = reasons.compare(cases, left, right, repetition=repeat)
    pair = delta.compare(
        cases, *({k: x["bits"] for k, x in col.items()} for col in (left, right))
    )
    total = routes["total"]
    require(
        pair["n"] == total["n"]
        and pair["changed"] == total["bits_changed"]
        and total["changed"] == total["bits_changed"] + total["hidden_changes"],
        "wk475_alignment",
    )
    veto = defaultdict(int)
    for wave in routes["waves"]:
        for reason in _flags(wave, control, repeat):
            veto[reason] += 1
            # Keep FJ2's directional losses in each repetition panel. A change
            # of traversal alone cannot establish a loss to the probe.
            if not (repeat and reason.startswith("lost_")):
                union[reason].add(wave["id"])
    require(
        set(pair["blockers"]) <= veto.keys()
        and routes["repeat_divergence"] == ("repeat_divergence" in veto)
        and routes["repeat_hidden_divergence"] == ("repeat_hidden_divergence" in veto),
        "wk475_blockers",
    )
    # Reserve this name even when WT376 emits no expansion for the pair.
    require("control_expansion" not in veto, "wk475_expansion")
    expansion = control_expansion.report(cases, routes) if control else {}
    if control:
        extra = expansion.get("veto") if type(expansion) is dict else None
        require(
            type(extra) is dict
            and veto.keys().isdisjoint(extra)
            and all(
                type(k) is str
                and k == "control_expansion"
                and type(n) is int
                and 0 < n <= pair["n"]
                for k, n in extra.items()
            ),
            "wk475_expansion",
        )
        veto.update(extra)
    return dict(
        n=pair["n"],
        changed=pair["changed"],
        bits={
            bit: {k: counts[k] for k in ("before", "after", "gained", "lost")}
            for bit, counts in pair["bits"].items()
        },
        routes=_routes(total),
        veto=dict(veto),
    ), expansion


def _group(keys, series, orders):
    bits = {bit: dict(before=0, after=0, gained=0, lost=0) for bit in delta.BITS}
    strata = {
        name: dict(n=0, recovered=0, lost=0) for name in ("absent", "command", "mixed")
    }
    n = len(orders)
    for key in keys:
        left, right = [
            [series[arm][order][key]["bits"] for order in orders] for arm in _ARMS
        ]
        commands = sum(s["command"] for s in left)
        group = strata[
            "absent" if not commands else "command" if commands == n else "mixed"
        ]
        group["n"] += 1
        for bit, counts in bits.items():
            before = sum(s[bit] for s in left)
            after = sum(s[bit] for s in right)
            gained = before == 0 and after == n
            lost = before == n and after == 0
            counts["before"] += before == n
            counts["after"] += after == n
            counts["gained"] += gained
            counts["lost"] += lost
            if bit == "success":
                group["recovered"] += gained
                group["lost"] += lost
    return dict(
        n=len(keys),
        recovered=bits["success"]["gained"],
        lost=bits["success"]["lost"],
        bits=bits,
        by_ordinary=strata,
    )


def report(cases: dict, cohort: str, series: dict) -> dict:
    """Count unanimous outcomes in groups and arm-to-arm losses in veto.

    orders compares ordinary to probe. repetitions compares forward to reverse
    for each arm. changed counts bit changes, routes.changed also covers hidden
    changes. Each veto reason counts distinct positions. Global lost_* counts
    ordinary-to-probe losses in either pass. Directional repeat losses stay
    in repetitions, while any repeat divergence and either arm's risks veto
    globally. WT376 runs once for controls, which have only one traversal.
    """
    orders = _inventory(cases, cohort, series)
    union = defaultdict(set)
    comparisons = {}
    for order in orders:
        comparisons[order], expansion = _pair(
            cases,
            series["ordinary"][order],
            series["probe"][order],
            union,
            control=cohort == "control",
        )
    repetitions = {}
    if cohort != "control":
        for arm in _ARMS:
            repetitions[arm], _ = _pair(
                cases,
                series[arm]["forward"],
                series[arm]["reverse"],
                union,
                repeat=True,
            )
    keys = tuple(series["ordinary"]["forward"])
    groups = {
        goal: _group(
            [k for k in keys if goal == "all" or cases[k]["goal"] == goal],
            series,
            orders,
        )
        for goal in ("all", "f02", "f04")
    }
    # Controls have just one comparison, which already includes WT376.
    veto = (
        dict(comparisons["forward"]["veto"])
        if cohort == "control"
        else {k: len(ids) for k, ids in sorted(union.items())}
    )
    return dict(
        n=len(keys),
        groups=groups,
        orders=comparisons,
        repetitions=repetitions,
        control_expansion=expansion,
        veto=veto,
    )
