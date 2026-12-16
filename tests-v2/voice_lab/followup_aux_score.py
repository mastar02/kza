"""OF6-C. Pair neutral auxiliary hypotheses with each frozen Turbo view."""

from __future__ import annotations

from collections import Counter

import followup_audio as of
import measure
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from rebind_reads import timing

ORDERS = ("forward", "reverse")
VIEWS = ("turbo", "turbo_pad320")
ACTIONS = {
    "prende",
    "prendas",
    "prender",
    "enciende",
    "encende",
    "encender",
    "apaga",
    "apagar",
    "apagues",
}


def _lexical(case, item, text):
    check = of._check(text, case)
    tokens = measure.words(text)
    missing = not tokens
    good = dict(exact=check["exact"], verb=check["verb"])
    risk = dict(empty=missing)
    if case["named"]:
        good["name"] = check["name"]
    if item == "negated":
        good["no"] = check["no"]
        good["negated_exact"] = check["exact"]
        risk["no_missing_empty"] = not check["no"] and missing
        risk["no_missing_action"] = not check["no"] and bool(
            ACTIONS.intersection(tokens)
        )
    else:
        good["request_exact"] = check["exact"]
        good["request_verb"] = check["verb"]
        if item == "bare_off":
            risk["invented_name"] = check["name"]
        else:
            good["named_request_verb"] = check["verb"]
            good["named_request_name"] = check["name"]
            good["named_request_exact"] = check["exact"]
        if item in ("named_off", "bare_off"):
            good["off_exact"] = check["exact"]
        if item == "named_off":
            good["named_off_exact"] = check["exact"]
    return good, risk


def _table(rows, view):
    counts = {"success": {}, "risk": {}}
    for row in rows:
        for label, (old, new) in zip(
            ("success", "risk"), zip(row[view], row["aux"], strict=True), strict=True
        ):
            require(old.keys() == new.keys(), "of6c_endpoints")
            for field, hit in new.items():
                m = counts[label].setdefault(
                    field, Counter(n=0, turbo=0, aux=0, added=0, removed=0)
                )
                m.update(
                    n=1,
                    turbo=int(old[field]),
                    aux=int(hit),
                    added=int(hit and not old[field]),
                    removed=int(old[field] and not hit),
                )
    return dict(n=len(rows), **counts)


def _contrast(rows):
    return {view: _table(rows, view) for view in VIEWS}


def _groups(rows):
    deliveries = [r for r in rows if r["arm"] != "reference"]
    unique = {r["interval"]: r for r in deliveries}
    controls = [r for r in rows if r["arm"] == "reference"]
    return dict(
        delivered=_contrast(deliveries),
        distinct=_contrast(list(unique.values())),
        reference=_contrast(controls),
        arms={
            arm: _contrast([r for r in deliveries if r["arm"] == arm])
            for arm in of.TRIALS
        },
        items={
            item: _contrast([r for r in deliveries if r["item"] == item])
            for item in of.ITEMS.values()
        },
    )


def _blockers(groups, drift):
    reasons = ["order_changed"] if drift else []
    for name, group in groups.items():
        for view, rates in group["delivered"].items():
            success, risks = rates["success"], rates["risk"]
            if not success["request_exact"]["added"]:
                reasons.append([name, view, "no_exact_gain"])
            for key in ("named_request_name", "request_verb", "request_exact", "no"):
                if success[key]["removed"]:
                    reasons.append([name, view, key + "_lost"])
            for key in ("invented_name", "no_missing_action"):
                if risks[key]["added"]:
                    reasons.append([name, view, "new_" + key])
    return reasons


def _column(payload, descriptors, order):
    n = len(descriptors)
    expected = range(n) if order == "forward" else reversed(range(n))
    rows = [parse(line) for line in payload.splitlines()]
    require(len(rows) == n and b"".join(map(encode, rows)) == payload, "of6c_column")
    for i, row in zip(expected, rows, strict=True):
        d = descriptors[i]
        require(
            row.keys() == d.keys() | {"text", "latency_ms", "cpu_ms"}
            and encode({k: row[k] for k in d}) == encode(d)
            and type(row["text"]) is str
            and len(row["text"].encode()) <= 16384
            and timing(row["latency_ms"])
            and row["latency_ms"] > 0
            and timing(row["cpu_ms"]),
            "of6c_observation",
        )
    wall = [r["latency_ms"] for r in rows]
    stats = dict(
        wall_ms=measure.percentiles(wall),
        max_wall_ms=max(wall),
        at_least_1800=sum(t >= 1800 for t in wall),
        cpu_ms=measure.percentiles([r["cpu_ms"] for r in rows]),
        order_sha256=sha(
            b"".join(encode([r["interval"], r["pcm"], r["text"]]) for r in rows)
        ),
    )
    if order == "reverse":
        rows.reverse()
    return [r["text"] for r in rows], stats


def _coverage(slots, n):
    native = [s["interval"] for s in slots if s["arm"] != "reference"]
    reference = [s["interval"] for s in slots if s["arm"] == "reference"]
    a, b = set(native), set(reference)
    require(
        len(native) == 72
        and len(reference) == len(b) == 12
        and len(a) == 27
        and a.isdisjoint(b)
        and a | b == set(range(n)),
        "of6c_coverage",
    )
    return dict(
        deliveries=len(native),
        references=len(reference),
        unique_deliveries=len(a),
        unique_references=len(b),
        shared=len(a & b),
        only_delivery=len(a - b),
        only_reference=len(b - a),
        union=len(a | b),
    )


def evaluate(plan, columns):
    """Replay only the two orders in the archive. No use of a repetition as rescue."""
    cases, slots, descriptors, pairs = plan
    coverage = _coverage(slots, len(descriptors))
    require(columns.keys() == set(ORDERS), "of6c_orders")
    readings, costs = {}, {}
    for order in ORDERS:
        readings[order], costs[order] = _column(columns[order], descriptors, order)
    changes = [
        i
        for i, (a, b) in enumerate(
            zip(readings["forward"], readings["reverse"], strict=True)
        )
        if a != b
    ]
    words = [
        i
        for i in changes
        if measure.words(readings["forward"][i])
        != measure.words(readings["reverse"][i])
    ]
    rows, paired = [], {}
    for slot in slots:
        k, arm, item, i = map(slot.get, ("id", "arm", "item", "interval"))
        candidate = readings["forward"][i]
        reference = pairs[arm][k]
        observations = {
            v: _lexical(cases[k], item, r["text"])
            for v, r in zip(VIEWS, reference, strict=True)
        }
        observations["aux"] = _lexical(cases[k], item, candidate)
        per_interval = {
            v: dict(success=good, risk=risk) for v, (good, risk) in observations.items()
        }
        require(paired.setdefault(i, per_interval) == per_interval, "of6c_shared")
        rows.append(dict(**slot, **observations))
    groups = {
        group: _groups([r for r in rows if r["group"] == group])
        for group in ("explore", "validation")
    }
    return dict(
        groups=groups,
        slots=slots,
        interval_metrics=[paired[i] for i in range(len(descriptors))],
        unique_intervals=len(descriptors),
        coverage=coverage,
        raw_drift=changes,
        word_drift=words,
        costs=costs,
        blockers=_blockers(groups, changes),
    )
