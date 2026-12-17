"""SF-W2. Pair MA1 simulated houses by waveform, without pooling repeated trials.

The runner authenticates receipts and the four capture/reading streams. Each
stream has one evidence seal across its twelve houses; that seal includes
timers and must not be used to detect a behavioral change across passes.
"""

from collections import Counter
from itertools import product

import ma1_reserve as bank
import ma1_score as ma
import measure
import transition_diff as diff
import transition_score as tr
from boundary_proof import MODES
from dual_phase_events import ARMS, ORDERS
from experiment import Invalid, require

_ROLES = ("requests", "controls")
_FIXED = (
    *diff.GEOMETRY,
    "detected",
    "first_secondary",
    "first_initial_nexa",
    "first_name_added",
    "first_exact",
)
_ACTIONS = (
    *diff.HITS,
    "first_transition",
    "first_idempotent",
    "first_correct_reply",
    "first_destination",
    "first_expected_state",
    "first_verified_plan",
)
_CONTACT = (*diff.EXPOSURES, "reply_text", "audible")
_RISKS = (*diff.RISKS, "wrong_destination")
_CLIPS = {
    "clips": ("n", "full", *tr.OBSERVED, *tr.OUTCOMES),
    "clip_risks": set(tr.RISKS) - {"additional_effect"},
    "first_full_risks": set(tr.RISKS) - {"additional_effect"},
}


def _bucket(report, keys, marks):
    """Exact wave marginals. TR1 also reports clip counts, not per-clip IDs."""
    diff._keys(report, ("n", "counts", "risks", *_CLIPS))
    require(type(report["n"]) is int and report["n"] == len(keys), "sfw2_size")
    for name, fields in (("counts", diff.FIELDS), ("risks", tr.RISKS)):
        col = report[name]
        diff._keys(col, fields)
        require(
            all(type(v) is int and v == len(keys & marks[k]) for k, v in col.items()),
            "sfw2_wave_counts",
        )
    for name, fields in _CLIPS.items():
        diff._keys(report[name], fields)
        require(
            all(type(v) is int and 0 <= v < 2**63 for v in report[name].values()),
            "sfw2_clip_counts",
        )

    clips, counts = report["clips"], report["counts"]
    extra = clips["n"] - counts["published"]
    many = keys & marks["multiple_publications"]
    require(
        extra >= len(many)
        and (many or not extra)
        and counts["first_full"] <= clips["full"] <= counts["first_full"] + extra
        and clips["hit"]
        == sum(clips[k] for k in ("transition", "idempotent", "correct_reply")),
        "sfw2_multiplicity",
    )
    # Absent multiplicity these bounds are exact. With several publications
    # reserve at least one additional slot per other multi-publication wave.
    for name, fields in (
        ("clips", (*tr.OBSERVED, *tr.OUTCOMES)),
        ("clip_risks", _CLIPS["clip_risks"]),
    ):
        for k in fields:
            active = keys & marks[k]
            possible = extra - len(many - active) if many & active else 0
            # A duplicate may arise only from combining successive attempts.
            minimum = len(active - many) if k == "duplicate" else len(active)
            require(
                minimum <= report[name][k] <= len(active) + possible, "sfw2_clip_bounds"
            )
            if name == "clip_risks":
                full = active & marks["first_full"]
                require(
                    len(full - many)
                    <= report["first_full_risks"][k]
                    <= min(len(full), report[name][k]),
                    "sfw2_risk_bounds",
                )


def _margins(report, grid, marks):
    """Enforce all group shapes and sum the disjoint pairs, never overlapping strata."""
    labels = {str(c["pair"]): c["expected"] for c in grid.values() if c["request"]}
    pairs = report["by_pair"]
    diff._keys(pairs, labels)
    diff._keys(report["by_expected"], labels.values())
    keys = {p: {k for k, c in grid.items() if str(c["pair"]) == p} for p in labels}
    for p, group in pairs.items():
        diff._keys(group, _ROLES)
        for role, selected in zip(
            _ROLES, (marks["request"], grid.keys() - marks["request"]), strict=True
        ):
            _bucket(group[role], keys[p] & selected, marks)

    def check(parent, role, selected):
        subset = set.union(*(keys[p] for p in selected))
        active = (
            subset & marks["request"]
            if role == "requests"
            else subset - marks["request"]
        )
        _bucket(parent, active, marks)
        for column in _CLIPS:
            total = Counter()
            for p in selected:
                total.update(pairs[p][role][column])
            require(dict(total) == parent[column], "sfw2_pair_sum")

    for group, selected in [
        (report["overall"], set(labels)),
        *(
            (group, {p for p, v in labels.items() if v == label})
            for label, group in report["by_expected"].items()
        ),
    ]:
        diff._keys(group, _ROLES)
        for role in _ROLES:
            check(group[role], role, selected)
    actions = {str(c["pair"]) for c in grid.values() if c["action"]}
    check(report["actions"], "requests", actions)
    check(report["queries"], "requests", labels.keys() - actions)


def _matrix(reports, grid, groups, needed):
    diff._keys(reports, ORDERS)
    for run in reports.values():
        diff._keys(run, ARMS)
        for states in run.values():
            diff._keys(states, tr.INITIALS)
            for modes in states.values():
                diff._keys(modes, MODES)
    indexed, seals, fixed = {}, {}, {}
    for order, arm, initial, mode in product(ORDERS, ARMS, tr.INITIALS, MODES):
        packed = reports[order][arm][initial][mode]
        require(type(packed) is dict, "sfw2_report")
        expanded = ma._expand(packed, grid, groups, seals, (order, arm))
        marks = diff._index(expanded, grid, needed[initial], initial, mode, "ma1")
        _margins(expanded, grid, marks)
        rows = packed["cases"]
        for field in ma.EXTRA:
            marks[field] = {k for k, row in rows.items() if field in row["extra"]}
        frozen = (
            tuple(marks[f] for f in _FIXED),
            tuple(rows[k]["word_errors"] for k in grid),
            tuple(
                packed["by_pair"][p][role]["clips"][k]
                for p in sorted(packed["by_pair"])
                for role in _ROLES
                for k in ("n", "full")
            ),
        )
        require(
            fixed.setdefault(packed["evidence_sha256"], frozen) == frozen, "sfw2_fixed"
        )
        indexed[order, arm, initial, mode] = marks
    return indexed


def _pair(keys, a, b):
    left, right = keys & a, keys & b
    return dict(
        single=len(left),
        dual=len(right),
        gained=len(right - left),
        lost=len(left - right),
        both=len(left & right),
    )


def _group(keys, a, b):
    requests = keys & a["request"]
    controls = keys - requests

    def compare(selected, fields):
        return {k: _pair(selected, a[k], b[k]) for k in fields}

    risks = {k for k in _RISKS if (a[k] | b[k]) & keys}

    def affected(side):
        return set().union(*(side[k] for k in risks))

    # Keep distinct exposed controls even if several effects occur on the same WAV.
    exposed = set().union(*(b[k] - a[k] for k in diff.EXPOSURES))
    return dict(
        requests=dict(
            n=len(requests),
            needs_change=len(a["needs_change"] & requests),
            paired=compare(requests, (*_FIXED, *_ACTIONS, *_CONTACT)),
        ),
        controls=dict(
            n=len(controls),
            newly_exposed=len(exposed & controls),
            paired=compare(controls, (*_FIXED, *_CONTACT)),
        ),
        risks=compare(keys, sorted(risks)),
        any_risk=_pair(keys, affected(a), affected(b)),
    )


def _readings(run, grid, scopes, controls):
    # _matrix has proved that every starting state and every suggestion
    # has exactly the same first read and geometry. Count each WAV once.
    words = {k: len(measure.words(case["text"])) for k, case in grid.items()}

    def observe(keys, arm):
        rows = run[arm][tr.INITIALS[0]]["silent"]["cases"]
        totals = ma._metrics(keys, rows, words)
        return {view: totals[view]["asr"] for view in ("first", "first_full")}

    return {
        name: {
            role: {arm: observe(selected, arm) for arm in ARMS}
            for role, selected in zip(
                _ROLES, (keys - controls, keys & controls), strict=True
            )
        }
        for name, keys in scopes.items()
    }


def _pass(order, scopes, index, controls):
    initials = {}
    blockers = set()
    for initial in tr.INITIALS:
        sensitive = {}
        for arm in ARMS:
            changes = diff._suggestions(index, order, arm, initial)
            sensitive[arm] = dict(
                requests=len(changes.keys() - controls),
                controls=len(changes.keys() & controls),
                fields=dict(Counter(k for fields in changes.values() for k in fields)),
            )
            if changes and arm == "dual":
                blockers.add("proposal_sensitive")
        modes = {}
        for mode in MODES:
            a, b = (index[order, arm, initial, mode] for arm in ARMS)
            # Reuse TR1's safety gates, including persistent risks and new
            # exposures. A conversational reply alone is not a household effect.
            issues = set(diff._mode({}, controls, a, b)["blocked_by"])
            for k in ("detected", "published", "first_full"):
                if (a[k] - b[k]) - controls:
                    issues.add("lost_request_" + k)
                if (b[k] - a[k]) & controls:
                    issues.add("new_control_" + k)
            if b["multiple_publications"] - a["multiple_publications"]:
                issues.add("new_multiple_publication")
            groups = {name: _group(keys, a, b) for name, keys in scopes.items()}
            modes[mode] = dict(groups=groups, blockers=sorted(issues))
            blockers.update(issues)
        initials[initial] = dict(modes=modes, sensitive=sensitive)
    return dict(initials=initials, blockers=sorted(blockers))


def _repeat(reports, arm, scopes, controls):
    changed = set()
    modes = {}
    drift = False
    for initial, mode in product(tr.INITIALS, MODES):
        a, b = (reports[order][arm][initial][mode] for order in ORDERS)
        different = {k for k, r in a["cases"].items() if r != b["cases"][k]}
        changed.update(different)
        # A later clip can change while the packed first and any flags stay put.
        totals = a["by_pair"] != b["by_pair"]
        drift |= bool(different) or totals
        modes.setdefault(initial, {})[mode] = dict(
            requests=len(different - controls),
            controls=len(different & controls),
            pair_totals_changed=totals,
        )
    return dict(
        changed=drift,
        distinct={
            name: dict(
                requests=len((changed & keys) - controls),
                controls=len(changed & keys & controls),
            )
            for name, keys in scopes.items()
        },
        initials=modes,
    )


def summarize(reports):
    """No IDs, transcript text, sealed input values or decision authority."""
    try:
        grid = {c["id"]: c for c in bank.grid()}
        groups = ma._groups(grid)
        requests = {k for k, c in grid.items() if c["request"]}
        controls = grid.keys() - requests
        scopes = dict(
            all=groups["all"],
            off_literal=groups["off_literal"],
            other=groups["all"] - groups["off_literal"],
        )
        _, _, needed = diff._targets(grid, groups, requests)
        index = _matrix(reports, grid, groups, needed)
        passes = {order: _pass(order, scopes, index, controls) for order in ORDERS}
        for order in ORDERS:
            passes[order]["readings"] = _readings(
                reports[order], grid, scopes, controls
            )
        between = {arm: _repeat(reports, arm, scopes, controls) for arm in ARMS}
        blockers = {k for report in passes.values() for k in report["blockers"]}
        blockers.update(
            "order_changed_" + arm for arm in ARMS if between[arm]["changed"]
        )
        return dict(
            schema="nexa-synthetic-dual-phase-house-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            primary_pass="forward",
            per_condition=dict(
                requests=len(requests),
                controls=len(controls),
                actions=sum(c["action"] for c in grid.values()),
                queries=len(groups["queries"] & requests),
                needs_change={i: len(keys) for i, keys in needed.items()},
            ),
            passes=passes,
            between_orders=between,
            blockers=sorted(blockers),
        )
    except ma.ERRORS:
        raise Invalid("sfw2_house") from None
