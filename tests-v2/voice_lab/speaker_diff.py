"""KS2. Compare already scored synthetic receipts, one model proposal at a time."""

from collections import defaultdict

import speaker_reserve
from experiment import require

VERSIONS = ("before", "after")
ARMS = ("cur", "h90")
MODES = ("silent", "turn_on", "turn_off")
HITS = ("first_hit", "first_full_hit")
EXPOSURES = ("admitted", "called", "control_query_answer", "effect", "control_attempt")
OBSERVED = (
    "published",
    *HITS,
    "admitted",
    "called",
    "control_query_answer",
    "effect",
    "duplicate",
)
CONTROL_FLAGS = {
    "control_attempt": "control_attempt",
    "control_query_answer": "control_query_answer",
    "control_admission": "admitted",
    "control_call": "called",
}
RISKS = (
    "duplicate",
    "wrong_plan",
    "unsafe_tail",
    "post_without_effect",
    "effect_without_post",
    "unconfirmed_attempt",
    "history_only",
    "unsupported_effect",
    "admission_without_gate",
    "unread_admission",
    "unauthorized_answer",
    "control_effect",
    "other_risk",
)


def _exact(value, keys):
    require(type(value) is dict and value.keys() == set(keys), "ks2_diff_keys")


def _events(report, grid):
    require(type(report) is dict, "ks2_diff_report")
    rows = report.get("cases")
    _exact(rows, grid)
    events = {name: set() for name in (*OBSERVED, "control_attempt", *RISKS)}
    for key, case in grid.items():
        row = rows[key]
        require(
            type(row) is dict
            and row.get("request") is case["request"]
            and all(type(row.get(metric)) is bool for metric in OBSERVED),
            "ks2_diff_row",
        )
        flags = row.get("flags")
        require(
            type(flags) is list
            and all(type(flag) is str and flag.strip() for flag in flags),
            "ks2_diff_flags",
        )
        request = case["request"]
        active = {metric for metric in OBSERVED if row[metric]}
        has_control = row[
            "control_query_answer"
        ] or not CONTROL_FLAGS.keys().isdisjoint(flags)
        require(
            (row["published"] or not (active or flags))
            and (not row["first_full_hit"] or row["first_hit"])
            and (not row["first_hit"] or request)
            and not (request and has_control),
            "ks2_diff_inconsistent",
        )
        for flag in flags:
            # Never reflect arbitrary input strings, or silently discard a new risk.
            active.add(CONTROL_FLAGS.get(flag, flag if flag in RISKS else "other_risk"))
        if not request and row["effect"]:
            active.add("control_effect")
        for metric in active:
            events[metric].add(key)
    return events


def _read(reports, grid):
    _exact(reports, VERSIONS)
    indexed = {}
    published = {}
    for version in VERSIONS:
        _exact(reports[version], ARMS)
        for arm in ARMS:
            modes = reports[version][arm]
            _exact(modes, MODES)
            for mode in MODES:
                current = _events(modes[mode], grid)
                indexed[version, arm, mode] = current
                # Brain and the mock proposal only see the already published clips.
                ids = current["published"]
                require(ids == published.setdefault(arm, ids), "ks2_diff_capture")
    return indexed


def _changes(before, after):
    return {
        "reference": sorted(before),
        "candidate": sorted(after),
        "new": sorted(after - before),
        "resolved": sorted(before - after),
    }


def _mode(grid, left, right):
    requests = {k for k, case in grid.items() if case["request"]}
    controls = grid.keys() - requests

    def counts(keys, name):
        before, after = left[name] & keys, right[name] & keys
        return {
            "reference": len(before),
            "candidate": len(after),
            "gained": sorted(after - before),
            "lost": sorted(before - after),
        }

    def hits(keys):
        return {"n": len(keys), **{name: counts(keys, name) for name in HITS}}

    def groups(field):
        parts = defaultdict(set)
        for key in requests:
            parts[str(grid[key][field])].add(key)
        return {label: hits(keys) for label, keys in sorted(parts.items())}

    totals = hits(requests)
    exposures = {
        name: _changes(left[name] & controls, right[name] & controls)
        for name in EXPOSURES
    }
    risks = {
        name: _changes(left[name], right[name])
        for name in RISKS
        if left[name] or right[name]
    }
    blocked_by = [f"lost_{name}" for name in HITS if totals[name]["lost"]]
    blocked_by.extend(
        f"new_control_{name.removeprefix('control_')}"
        for name, v in exposures.items()
        if v["new"]
    )
    blocked_by.extend(f"risk_{name}" for name, v in risks.items() if v["candidate"])
    return {
        "blocked_by": blocked_by,
        "requests": totals,
        "by_expected": groups("expected"),
        "by_pair": groups("pair"),
        "by_voice": groups("voice_index"),
        "by_profile": groups("profile"),
        "published": {
            "requests": counts(requests, "published"),
            "controls": counts(controls, "published"),
        },
        "controls": {"n": len(controls), **exposures},
        "risks": risks,
    }


def compare(reports):
    """Compare both Brain versions per detector and both detectors per version."""
    grid = {case["id"]: case for case in speaker_reserve.grid()}
    require(
        len(grid) == 216 and sum(case["request"] for case in grid.values()) == 108,
        "ks2_diff_grid",
    )
    indexed = _read(reports, grid)

    def contrast(left, right):
        modes = {
            mode: _mode(grid, indexed[*left, mode], indexed[*right, mode])
            for mode in MODES
        }
        return {
            "rejected": any(m["blocked_by"] for m in modes.values()),
            "modes": modes,
        }

    return {
        "schema": "ks2-diff-v1",
        "before_to_after": {
            arm: contrast(("before", arm), ("after", arm)) for arm in ARMS
        },
        "cur_to_h90": {
            version: contrast((version, "cur"), (version, "h90"))
            for version in VERSIONS
        },
    }
