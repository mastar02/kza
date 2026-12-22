"""WK249-H. Tie the full-wave veto counters to their paired SC2 populations.

Only additive counts are compared across disjoint groups. These aggregates
cannot identify the waves behind a replacement or reconstruct first-hit times.
"""

from collections import Counter

import adapt_grid as grid
import adapt_score as hf
from experiment import require

_CELLS = ("both", "gained", "lost", "neither")
_METRICS = ("crossed", "timely_requests", "timely_off", "control_exposures")
_CHANGES = (
    "new_timely",
    "new_timely_off",
    "premature_to_timely",
    "late_to_timely",
    "unsafe_advance",
    *("new_" + k for k in hf.CONTROLS),
)


def _counts(row, keys, n):
    values = [row[k] for k in keys]
    require(all(type(x) is int and 0 <= x <= n for x in values), "wk233_counts")
    return values


def _partition(total, parts):
    require(total == [sum(xs) for xs in zip(*parts, strict=True)], "wk233_sc_partition")


def _full(full, cases):
    groups = Counter(c.group for c in cases)
    n, requests, off = (
        len(cases),
        groups["request"],
        sum(c.intent == "off" for c in cases),
    )
    sizes = [n, requests, off, n - requests]
    arms, paired = full["arms"], full["paired"]
    require(
        _counts(full, ("n", "requests", "off", "controls"), n) == sizes
        and arms.keys() == set(hf.ARMS)
        and paired.keys() == set(hf.CANDIDATES),
        "wk233_hf_size",
    )
    totals = []
    for arm in hf.ARMS:
        a = arms[arm]
        totals.extend(_counts(a, _METRICS, n))
        for k, count in zip(_METRICS, sizes, strict=True):
            require(a[k] <= count, "wk233_hf_size")
    for arm in hf.CANDIDATES:
        p = paired[arm]
        for k, count in zip(_METRICS, sizes, strict=True):
            matrix = p[k]
            cells = _counts(matrix, _CELLS, count)
            both, gained, lost, _ = cells
            require(
                matrix.keys() == set(_CELLS)
                and sum(cells) == count
                and both + lost == arms["p12"][k]
                and both + gained == arms[arm][k],
                "wk233_hf_pair",
            )
            totals.extend(cells)
        totals.extend(_counts(p, _CHANGES, n))
        hits, risks = p["timely_requests"], p["control_exposures"]
        before, after = arms["p12"], arms[arm]
        gains = hits["gained"]
        require(
            all(
                p["timely_off"][k] <= hits[k] and risks[k] <= p["crossed"][k]
                for k in _CELLS
            )
            and gains
            == p["new_timely"] + p["premature_to_timely"] + p["late_to_timely"]
            and p["new_timely"] <= p["crossed"]["gained"] - risks["gained"]
            and p["new_timely_off"] <= min(p["new_timely"], p["timely_off"]["gained"])
            and p["new_timely"] - p["new_timely_off"]
            <= gains - p["timely_off"]["gained"]
            and risks["gained"] == sum(p["new_" + k] for k in hf.CONTROLS)
            and all(p["new_" + k] <= groups[k] for k in hf.CONTROLS)
            and p["late_to_timely"] <= before["request_timing"]["late"]
            and p["premature_to_timely"] <= before["request_timing"]["premature"]
            and p["unsafe_advance"] <= after["crossed"],
            "wk233_hf_changes",
        )
        # A hit before the name can overlap a premature hit. Their
        # intersection is not published, so use bounds, not a sum as truth.
        early = after["timing"]["premature"]
        prior = after["name"]["before"]
        require(
            max(early - before["timing"]["premature"], prior - before["name"]["before"])
            <= p["unsafe_advance"]
            <= early + prior,
            "wk233_hf_advance",
        )
    for a in arms.values():
        times = a["request_timing"]
        require(
            sum(_counts(times, hf.TIMING, requests)) == requests
            and sum(_counts(a["timing"], hf.TIMING, n)) == n
            and sum(_counts(a["name"], hf.hf2._MARKS, n)) == n
            and all(times[k] <= a["timing"][k] for k in hf.TIMING)
            and a["timing"]["missing"] == a["name"]["missing"] == n - a["crossed"]
            and times["in_window"] == a["timely_requests"]
            and a["crossed"] == requests - times["missing"] + a["control_exposures"],
            "wk233_hf_times",
        )
    # Each wave places the earlier hit in union, the later one in intersection.
    # Only the former can advance or introduce a hit relative to P12.
    a, u, i = (paired[k] for k in hf.CANDIDATES)
    require(
        all(a[k][v] == u[k][v] + i[k][v] for k in _METRICS for v in ("gained", "lost"))
        and not i["crossed"]["gained"]
        and not u["crossed"]["lost"]
        and a["unsafe_advance"] == u["unsafe_advance"]
        and not i["unsafe_advance"],
        "wk233_hf_order",
    )
    return totals


def _hf2(row, n):
    cases = list(hf.bank.grid())
    require(_counts(row, ("cases",), n) == [n] and len(cases) == n, "wk233_hf_size")
    full = row["summary"]["full"]
    totals = _full(full, cases)
    for field in ("group", "intent"):
        parts = {}
        for c in cases:
            parts.setdefault(getattr(c, field), []).append(c)
        views = row["by_" + field]
        require(views.keys() == parts.keys(), "wk233_hf_strata")
        _partition(
            totals, [_full(views[k]["full"], items) for k, items in parts.items()]
        )
    return {a: hf._blockers(full["paired"][a]) for a in hf.CANDIDATES}


_GRID = ("all", "requests", "off", "controls", "unnamed", "named_nonorders")
_EVENTS = (
    "any",
    "missed",
    "timely",
    "premature",
    "late",
    "any_added",
    "any_removed",
    "timely_gained",
    "timely_lost",
    "premature_added",
    "late_added",
)


def _panel(g, n):
    (size,) = _counts(g, ("n",), n)
    counts = [size]
    p12 = g["p12"]
    for arm in grid.ARMS:
        a = g[arm]
        counts.extend(_counts(a, _EVENTS, size))
        require(
            a["any"] + a["missed"] == size
            and a["any"] == a["timely"] + a["premature"] + a["late"],
            "wk233_grid_states",
        )
        for state, delta in (
            ("any", "any_added"),
            ("timely", "timely_gained"),
            ("premature", "premature_added"),
            ("late", "late_added"),
        ):
            require(
                a[state] - p12[state] <= a[delta] <= min(a[state], size - p12[state]),
                "wk233_grid_delta",
            )
        require(
            a["any"] - p12["any"] == a["any_added"] - a["any_removed"]
            and a["timely"] - p12["timely"] == a["timely_gained"] - a["timely_lost"],
            "wk233_grid_pair",
        )
    a, u, i = (g[k] for k in grid.ARMS[1:])
    pair = g["paired"]
    counts.extend(
        _counts(
            pair, ("both", "neither", "p12_only", "adapted_only", "both_timely"), size
        )
    )
    require(
        not any(p12[k] for k in _EVENTS[5:])
        and pair["both"] == i["any"]
        and pair["neither"] == u["missed"]
        and pair["p12_only"] == a["any_removed"] == i["any_removed"]
        and pair["adapted_only"] == a["any_added"] == u["any_added"]
        and pair["both_timely"] == p12["timely"] - a["timely_lost"]
        and all(p12[k] + a[k] == u[k] + i[k] for k in _EVENTS)
        and not i["premature_added"]
        and not i["any_added"]
        and not u["any_removed"],
        "wk233_grid_order",
    )
    return counts


def _panels(groups, n):
    rows = {k: _panel(groups[k], n) for k in _GRID}
    _partition(rows["all"], [rows["requests"], rows["controls"]])
    _partition(rows["controls"], [rows["unnamed"], rows["named_nonorders"]])
    require(
        all(a <= b for a, b in zip(rows["off"], rows["requests"], strict=True)),
        "wk233_grid_off",
    )
    return rows


def blockers(split, row, n):
    """Verify the counters before reusing the producer's unmodified veto rules."""
    if split == "hf2":
        return _hf2(row, n)
    groups, profiles = row["groups"], row["profiles"]
    totals = _panels(groups, n)
    names = grid.PROFILES[:2] if split == "tune" else grid.PROFILES
    require(totals["all"][0] == n and profiles.keys() == set(names), "wk233_grid_size")
    parts = [_panels(profiles[k], n) for k in names]
    for k in _GRID:
        _partition(totals[k], [part[k] for part in parts])
    return {a: grid._blockers(split, groups, a) for a in grid.ARMS[1:]}
