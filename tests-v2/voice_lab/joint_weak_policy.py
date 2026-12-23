"""NV713. Diagnostic stops for the union in one synthetic NV712 pass.

The caller authenticates the three inventories and compares the two traversals,
including decision times. An empty list grants no authority or promotion.
"""

import re

from experiment import Invalid, require
import segmental_ba1 as ba
import segmental_grid as grid

# FJ1 positions, requests, off (including room_off), F02 and unnamed controls.
_SPLITS = {
    "tune": (348, 102, 24, 12, 234),
    "holdout": (280, 120, 24, 16, 80),
    "guard": (576, 0, 0, 0, 288),
}
_HF2 = dict(request=192, phonetic=192, named_nonorder=64, mention=64)
_WN4 = dict.fromkeys(grid.wn4.ROLES, 64)
_TRANSITIONS = ("both", "gained", "lost", "neither")


def _counts(row, names, limit):
    values = tuple(row[k] for k in names)
    require(all(type(v) is int and 0 <= v <= limit for v in values), "nv713_count")
    return values


def _partition(total, *parts):
    require(total == tuple(map(sum, zip(*parts, strict=True))), "nv713_partition")


def _exposure(new, earlier):
    if new:
        yield "new_control"
    if earlier:
        yield "advanced_control"


def _off_shortfall(prior, now, total):
    # Paired checks exclude any compensated loss at full saturation.
    return now <= prior and now < total


def _ba_panel(panel):
    (n,) = _counts(panel, ("n",), 1204)
    counts = (n,)
    for arm in ("p12", "union"):
        row = panel[arm]
        size = _counts(row, ("any", "missed", "timely", "premature", "late"), n)
        require(size[0] + size[1] == n and sum(size[2:]) == size[0], "nv713_clock")
        counts += size
    prior, now = panel["p12"], panel["union"]
    changes = _counts(
        now,
        (
            "any_added",
            "any_removed",
            "timely_gained",
            "timely_lost",
            "timely_from_missing",
            "timely_from_late",
            "timely_from_premature",
            "timely_to_missing",
            "timely_to_late",
            "timely_to_premature",
            "premature_added",
            "late_added",
            "earlier",
            "unsafe_advance",
        ),
        n,
    )
    # The first-hit union can only move earlier. A former late crossing
    # that leaves the late class becomes either timely or premature.
    gain, lost = now["timely_gained"], now["timely_lost"]
    left_late = prior["late"] + now["late_added"] - now["late"]
    from_missing, from_late = now["timely_from_missing"], now["timely_from_late"]
    require(
        now["any_removed"] == 0
        and now["any"] == prior["any"] + now["any_added"]
        and now["timely"] == prior["timely"] + gain - lost
        and now["premature"] == prior["premature"] + now["premature_added"]
        and now["timely_from_premature"] == 0
        and now["timely_to_missing"] == now["timely_to_late"] == 0
        and gain == from_missing + from_late
        and lost == now["timely_to_premature"]
        and lost <= min(prior["timely"], now["premature_added"])
        and from_missing + now["late_added"] <= now["any_added"]
        and from_late <= left_late <= prior["late"]
        and left_late + lost <= now["earlier"] <= prior["any"]
        and left_late - from_late + lost <= now["unsafe_advance"] <= now["earlier"],
        "nv713_union",
    )
    return counts + changes


def _ba_partitions(report):
    splits = report["splits"]
    require(splits.keys() == _SPLITS.keys(), "nv713_splits")
    names = (
        "all",
        "requests",
        "off",
        "f02",
        "room_off",
        "controls",
        "unnamed",
        "named_nonorders",
    )
    panels = {}
    for split in (*_SPLITS, "total"):
        source = report["groups"] if split == "total" else splits[split]
        p = {name: _ba_panel(source[name]) for name in names}
        if split != "total":
            require(
                tuple(p[k][0] for k in ("all", "requests", "off", "f02", "unnamed"))
                == _SPLITS[split],
                "nv713_quota",
            )
        _partition(p["all"], p["requests"], p["controls"])
        _partition(p["off"], p["f02"], p["room_off"])
        _partition(p["controls"], p["unnamed"], p["named_nonorders"])
        panels[split] = p
    for name in names:
        _partition(panels["total"][name], *(panels[s][name] for s in _SPLITS))


def _ba1(report):
    _ba_partitions(report)
    splits = report["splits"]
    original = list(
        dict.fromkeys(
            reason
            for split in _SPLITS
            for reason in ba._blockers(split, splits[split], "union")
        )
    )
    require(original == report["blockers"]["union"], "nv713_blockers")
    yield from (r for r in original if r != "no_off_gain")
    for split in _SPLITS:
        off = splits[split]["off"]
        if _off_shortfall(off["p12"]["timely"], off["union"]["timely"], off["n"]):
            yield "no_off_gain_" + split
    f02 = splits["holdout"]["f02"]
    if f02["union"]["timely"] <= f02["p12"]["timely"]:
        yield "no_f02_gain_holdout"
    controls = report["groups"]["controls"]["union"]
    yield from _exposure(controls["any_added"], controls["earlier"])
    # WK266 only names timing transitions on requests. On controls these
    # describe exposure, never a request success.
    if controls["timely_lost"]:
        yield "lost_timely_control"
    if controls["premature_added"]:
        yield "new_premature"
    if controls["late_added"]:
        yield "new_late"


def _panel(panel, n, requests, off):
    counts = _counts(panel, ("n", "requests", "off", "controls"), n)
    require(counts == (n, requests, off, n - requests), "nv713_quota")
    old, new = (panel["arms"][a] for a in ("p12", "union"))
    change = panel["paired"]["union"]
    counts += _matrices(old, new, change, n, requests, off)
    for arm in (old, new):
        missing, within = _counts(arm, ("missing", "in_window"), n)
        crossed_requests = arm["crossed"] - arm["control_exposures"]
        require(
            arm["crossed"] == n - missing == within + arm["premature"] + arm["late"]
            and arm["timely_off"]
            <= arm["timely_requests"]
            <= crossed_requests
            <= requests
            and 0 <= within - arm["timely_requests"] <= arm["control_exposures"],
            "nv713_clock",
        )
    return counts + _changes(change, old["crossed"], n)


def _matrices(old, new, change, n, requests, off):
    # Each matrix has its own denominator. No gain may hide a loss.
    counts = ()
    for key, size in (
        ("crossed", n),
        ("premature", n),
        ("late", n),
        ("timely_requests", requests),
        ("timely_off", off),
        ("control_exposures", n - requests),
    ):
        pair = _counts(change[key], _TRANSITIONS, size)
        both, gained, lost, _ = pair
        require(
            sum(pair) == size
            and type(old[key]) is type(new[key]) is int
            and old[key] == both + lost
            and new[key] == both + gained,
            "nv713_pair",
        )
        counts += pair
    require(
        all(
            change["timely_off"][k] <= change["timely_requests"][k]
            for k in _TRANSITIONS
        ),
        "nv713_pair",
    )
    return counts


def _changes(change, prior_crossed, n):
    extra = _counts(
        change, ("advanced", "unsafe_advance", "new_timely", "new_timely_off"), n
    )
    advanced, unsafe, timely, new_off = extra
    added = change["crossed"]["gained"]
    lost = change["timely_requests"]["lost"]
    # The first-hit union can recover only missing or previously late waves.
    from_late = change["timely_requests"]["gained"] - timely
    off_from_late = change["timely_off"]["gained"] - new_off
    # After new timely requests and late crossings, only this many new
    # crossings can be premature. Some may instead be in-window controls.
    max_new_early = added - timely - change["late"]["gained"]
    require(
        not any(
            change[k]["lost"] for k in ("crossed", "control_exposures", "premature")
        )
        # Each first crossing has one old and one new timing class.
        and lost <= min(unsafe, change["premature"]["gained"])
        and max_new_early >= 0
        # Becoming premature from any previous crossing is an unsafe advance.
        and change["premature"]["gained"] <= max_new_early + unsafe
        and lost + change["late"]["lost"] <= advanced <= prior_crossed
        and unsafe <= advanced + added
        and timely
        <= min(
            change["timely_requests"]["gained"],
            added - change["control_exposures"]["gained"],
        )
        and new_off <= timely
        and 0 <= off_from_late <= from_late <= change["late"]["lost"],
        "nv713_union",
    )
    return extra


def _grid(name, report):
    summary, groups = report["summary"], report["groups"]
    if name == "hf2":
        quotas, positive, off = _HF2, "request", 64
    else:
        quotas, positive, off = _WN4, "direct", 8
    positions = _panel(summary, sum(quotas.values()), quotas[positive], off)
    roles = {
        k: _panel(groups[k], n, n if k == positive else 0, off if k == positive else 0)
        for k, n in quotas.items()
    }
    _partition(positions, *roles.values())
    if name == "hf2":
        # HF2 counts premature additions as unsafe too, even without P12.
        for role in quotas:
            pair = groups[role]["paired"]["union"]
            require(
                pair["premature"]["gained"] <= pair["unsafe_advance"], "nv713_union"
            )
    else:
        _partition(
            _panel(groups["directed_veto"], 128, 0, 0),
            roles["negated"],
            roles["cancel"],
        )
        _partition(
            _panel(groups["unaddressed"], 192, 0, 0),
            roles["quoted"],
            roles["rival"],
            roles["unnamed"],
        )
    original = grid._blockers(name, "union", summary, groups)
    require(original == report["blockers"]["union"], "nv713_blockers")
    yield from original
    arms = summary["arms"]
    if _off_shortfall(arms["p12"]["timely_off"], arms["union"]["timely_off"], off):
        yield "no_off_gain"
    # Count disjoint roles only, including addressed negations and withdrawals.
    yield from _exposure(
        summary["paired"]["union"]["control_exposures"]["gained"],
        sum(groups[r]["paired"]["union"]["advanced"] for r in quotas if r != positive),
    )


def blockers(reports) -> list[str]:
    """Preserve original reports and return stable, bank-qualified union stops."""
    require(
        type(reports) is dict and reports.keys() == {"ba1", "hf2", "wn4"}, "nv713_banks"
    )
    stops = []
    try:
        for name, n in (("ba1", 1204), ("hf2", 512), ("wn4", 384)):
            report = reports[name]
            require(
                type(report) is dict
                and report["cases"] == n
                and type(report["cases"]) is int
                and report["synthetic_only"] is True
                and report["independent_validation"] is False
                and report["physical_actions_measured"] is False
                and report["production_authorized_by_report"] is False
                and re.fullmatch("[a-f0-9]{64}", report["results_sha256"])
                and (
                    report["schema"] == "nexa-synthetic-wk266-ba1-v1"
                    if name == "ba1"
                    else report["schema"] == "nexa-synthetic-wk264-grid-v1"
                    and report["bank"] == name
                ),
                "nv713_report",
            )
            reasons = _ba1(report) if name == "ba1" else _grid(name, report)
            stops.extend(f"{name}_{r}" for r in reasons)
    except (AttributeError, KeyError, TypeError):
        raise Invalid("nv713_structure") from None
    return list(dict.fromkeys(stops))
