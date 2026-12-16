"""TR1-D. Pair authenticated synthetic outcomes without pooling house states or proposals."""

import speaker_reserve
import transition_score as tr
from boundary_proof import MODES
from experiment import Invalid, require

VERSIONS = ("before", "after")
ARMS = ("cur", "h90")
GEOMETRY = ("published", "multiple_publications", "first_full")
ATTRIBUTES = ("light_changed", "cosmos_changed", "brightness_changed", "rgb_changed")
FIRST = {
    name: (
        "first_" + name,
        "first_full_" + ("reply" if name == "correct_reply" else name),
    )
    for name in (*tr.OBSERVED, *tr.OUTCOMES)
}
FIELDS = {
    "request",
    "action",
    "needs_change",
    "duplicate",
    "later_attempt_or_change",
    *GEOMETRY,
    *FIRST,
    *(k for names in FIRST.values() for k in names),
}
HITS = (
    "first_hit",
    "first_full_hit",
    "first_full_transition",
    "first_full_idempotent",
    "first_full_reply",
)
CONTACT = {
    "control_admission": "admitted",
    "control_call": "called",
    "control_query_answer": "control_query_answer",
    "control_attempt": "attempted",
    "control_change": "changed",
}
EXPOSURES = (*CONTACT.values(), "effect", "post", "confirmed")
# Calls, admissions and query answers are tested for new exposures. An actual
# attempt or a change on a control is unsafe even when the reference had it.
RISKS = tuple(
    f
    for f in tr.RISKS
    if f not in {"control_call", "control_admission", "control_query_answer"}
)
EFFECTS = (
    "attempted",
    "effect",
    "post",
    "exact_posts",
    "confirmed",
    "verified_plan",
    "changed",
    *ATTRIBUTES,
)
SENSITIVE = (
    *EFFECTS,
    *("first_" + k for k in EFFECTS),
    "later_attempt_or_change",
    "duplicate",
    "additional_effect",
    "wrong_plan",
    "unconfirmed_attempt",
    "change_without_confirmation",
    "confirmed_mismatch",
    "wrong_final_state",
)


def _keys(value, names):
    require(type(value) is dict and value.keys() == set(names), "tr1_keys")


def _design():
    grid = {case["id"]: case for case in speaker_reserve.grid()}
    requests = {k for k, case in grid.items() if case["request"]}
    require(len(grid) == 216 and len(requests) == 108, "tr1_grid")
    groups = {
        name: {k for k in requests if grid[k]["pair"] in pairs}
        for name, pairs in {
            "off_literal": {0},
            "off_here": {0, 1, 2},
            "off_escritorio": {3},
            "room_off": {6},
            "room_on": {7},
            "other_actions": {4, 5, 8, 9},
            "queries": {10, 11},
        }.items()
    }
    return _targets(grid, groups, requests)


def _targets(grid, groups, requests):
    needed = {}
    for initial in tr.INITIALS:
        before = dict(
            light_on=initial.startswith("on_"),
            cosmos=initial.endswith("_on"),
            brightness=255,
            rgb=[0, 0, 255],
        )
        needed[initial] = {
            k for k in requests if tr._target(before, grid[k]["expected"]) != before
        }
    return grid, groups, needed


def _validate_row(row, case, needs_change):
    _keys(row, FIELDS | {"flags"})
    flags = row["flags"]
    request, action = case["request"], case["action"]
    require(
        all(type(row[k]) is bool for k in FIELDS)
        and row["request"] is request
        and row["action"] is action
        and row["needs_change"] is needs_change
        and type(flags) is list
        and flags == sorted(set(flags))
        and set(flags) <= set(tr.RISKS),
        "tr1_row",
    )
    if not row["published"]:
        require(
            not flags
            and not any(row[k] for k in FIELDS - {"request", "action", "needs_change"}),
            "tr1_omission",
        )
        return
    many = row["multiple_publications"]
    for name, (first, full) in FIRST.items():
        require(
            row[full] == (row["first_full"] and row[first])
            and (not row[first] or row[name])
            and (many or row[first] == row[name]),
            "tr1_interval",
        )
    require(
        all(
            (flag in flags) == (not request and row[name])
            for flag, name in CONTACT.items()
        )
        and ("duplicate" in flags) == row["duplicate"]
        and (not row["duplicate"] or "additional_effect" in flags)
        and ("query_change" in flags) == (request and not action and row["changed"])
        and (
            not row["later_attempt_or_change"]
            or many
            and not row["first_hit"]
            and (row["attempted"] or row["changed"])
        )
        and (not row["control_query_answer"] or not request),
        "tr1_flags",
    )
    # An earlier or later confirmation cannot exonerate another clip.
    if row["first_hit"]:
        require(
            not row["first_called"]
            and row["first_changed"] == needs_change
            and (action or not row["first_attempted"]),
            "tr1_first",
        )
    for r in (row, {k: row[first] for k, (first, _) in FIRST.items()}):
        hit = r["hit"]
        require(
            (
                not hit
                or request
                and r["admitted"]
                and (not action or r["verified_plan"])
            )
            and r["transition"] == (hit and needs_change)
            and r["idempotent"] == (hit and action and not needs_change)
            and r["correct_reply"] == (hit and not action)
            and (not r["transition"] or r["changed"])
            and r["changed"] == any(r[k] for k in ATTRIBUTES)
            and (not r["verified_plan"] or r["exact_posts"] and r["confirmed"])
            and (not r["exact_posts"] or r["post"])
            and (not (r["post"] or r["confirmed"]) or r["effect"])
            and (
                not r["effect"]
                or r["attempted"]
                and (r["confirmed"] or "unconfirmed_attempt" in flags)
            ),
            "tr1_outcome",
        )
        if r["changed"]:
            require(
                (r["post"] or "change_without_post" in flags)
                and (r["admitted"] or "change_without_admission" in flags)
                and (r["confirmed"] or "change_without_confirmation" in flags)
                and (r["verified_plan"] or "change_without_strict_plan" in flags),
                "tr1_change",
            )


def _index(report, grid, needed, initial, mode, protocol):
    _keys(
        report,
        (
            "schema",
            "production_authorized_by_report",
            "initial",
            "mock",
            "overall",
            "actions",
            "queries",
            "by_expected",
            "by_pair",
            "cases",
        ),
    )
    mock = report["mock"]
    _keys(mock, ("concurrency", "suggestion"))
    require(
        report["schema"] == f"{protocol}-score-v1"
        and report["production_authorized_by_report"] is False
        and report["initial"] == initial
        and type(mock["concurrency"]) is int
        and mock["concurrency"] == 4
        and mock["suggestion"] == MODES[mode],
        "tr1_condition",
    )
    cases = report["cases"]
    _keys(cases, grid)
    events = {k: set() for k in FIELDS | set(tr.RISKS)}
    for key, case in grid.items():
        row = cases[key]
        _validate_row(row, case, key in needed)
        for field in FIELDS:
            if row[field]:
                events[field].add(key)
        for flag in row["flags"]:
            events[flag].add(key)
    requests = events["request"]
    for role, keys in (("requests", requests), ("controls", grid.keys() - requests)):
        group = report["overall"][role]
        require(type(group["n"]) is int and group["n"] == len(keys), "tr1_size")
        for field, names in (("counts", FIELDS), ("risks", tr.RISKS)):
            counts = group[field]
            _keys(counts, names)
            require(
                all(
                    type(counts[k]) is int and counts[k] == len(keys & events[k])
                    for k in names
                ),
                "tr1_counts",
            )
    return events


def _read(reports, grid, needed, protocol):
    _keys(reports, VERSIONS)
    indexed, geometry = {}, {}
    for version in VERSIONS:
        _keys(reports[version], ARMS)
        for arm in ARMS:
            states = reports[version][arm]
            _keys(states, tr.INITIALS)
            for initial, modes in states.items():
                _keys(modes, MODES)
                for mode, report in modes.items():
                    e = _index(report, grid, needed[initial], initial, mode, protocol)
                    observed = tuple(e[k] for k in GEOMETRY)
                    require(
                        geometry.setdefault(arm, observed) == observed, "tr1_capture"
                    )
                    indexed[version, arm, initial, mode] = e
    return indexed


def _suggestions(indexed, version, arm, initial):
    # List just the booleans that differ and the modes in which they hold.
    changes = {}
    for field in SENSITIVE:
        sets = {m: indexed[version, arm, initial, m][field] for m in MODES}
        for key in sorted(set.union(*sets.values()) - set.intersection(*sets.values())):
            changes.setdefault(key, {})[field] = [
                m for m, ids in sets.items() if key in ids
            ]
    return changes


def _mode(groups, controls, a, b):
    def changes(fields, keys=None):
        result = {}
        for name in fields:
            left, right = a[name], b[name]
            if keys is not None:
                left, right = left & keys, right & keys
            if left or right:
                result[name] = dict(
                    new=sorted(right - left),
                    persistent=sorted(left & right),
                    resolved=sorted(left - right),
                )
        return result

    successes = {
        k: dict(
            reference=len(a[k]),
            candidate=len(b[k]),
            gained=sorted(b[k] - a[k]),
            lost=sorted(a[k] - b[k]),
        )
        for k in HITS
    }
    focus = {
        label: dict(
            n=len(keys),
            needs_change=len(keys & a["needs_change"]),
            first_full_hit=[len(e["first_full_hit"] & keys) for e in (a, b)],
            first_full_transition=[
                len(e["first_full_transition"] & keys) for e in (a, b)
            ],
        )
        for label, keys in groups.items()
    }
    exposures = changes(EXPOSURES, controls)
    risks = changes(RISKS)
    blockers = ["lost_" + k for k, d in successes.items() if d["lost"]]
    blockers += [
        "new_control_" + k.removeprefix("control_")
        for k, d in exposures.items()
        if d["new"]
    ]
    blockers += ["risk_" + k for k, d in risks.items() if d["new"] or d["persistent"]]
    return dict(
        blocked_by=blockers,
        requests=successes,
        focus=focus,
        controls=exposures,
        risks=risks,
    )


def _compare(reports, design, protocol):
    grid, groups, needed = design
    indexed = _read(reports, grid, needed, protocol)
    controls = {k for k, case in grid.items() if not case["request"]}
    suggestions = {
        v: {a: {i: _suggestions(indexed, v, a, i) for i in tr.INITIALS} for a in ARMS}
        for v in VERSIONS
    }

    def contrast(left, right):
        states = {}
        for initial in tr.INITIALS:
            modes = {
                m: _mode(
                    groups,
                    controls,
                    indexed[*left, initial, m],
                    indexed[*right, initial, m],
                )
                for m in MODES
            }
            sensitive = bool(suggestions[right[0]][right[1]][initial])
            states[initial] = dict(
                rejected=sensitive or any(d["blocked_by"] for d in modes.values()),
                candidate_sensitive=sensitive,
                modes=modes,
            )
        return dict(
            rejected=any(d["rejected"] for d in states.values()), initials=states
        )

    return dict(
        schema=f"{protocol}-diff-v1",
        production_authorized_by_report=False,
        per_condition=dict(
            requests=len(grid) - len(controls),
            controls=len(controls),
            queries=len(groups["queries"]),
            needs_change={k: len(v) for k, v in needed.items()},
        ),
        before_to_after={a: contrast(("before", a), ("after", a)) for a in ARMS},
        cur_to_h90={v: contrast((v, "cur"), (v, "h90")) for v in VERSIONS},
        suggestion_effects=suggestions,
    )


def compare(reports):
    """Pair 48 TR1-S reports. Source and receipt authentication precede this step."""
    try:
        return _compare(reports, _design(), "tr1")
    except (
        Invalid,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise ValueError("invalid_tr1_comparison") from None
