"""WK314-G. Two preselected pairs on the same synthetic BA1 closures.

The caller authenticates the inventory, clocks, PCM and reading receipts.
Positions without a closure enter only coverage. A missing column is invalid,
whereas an empty string is an observed reading. Pair veto counts take the
larger count per reason across orders, never the sum. Drift counts the union
of changed keys of either reader, both as distinct clips and as positions.
Even punctuation-only drift vetoes the pair, since query cues can change.
A clear panel would justify at most another synthetic study.
"""

from collections import Counter

from experiment import require
import lost_words
from measure import words
from voice_design_words import _valid_text

ORDERS = ("forward", "reverse")
ARMS = ("base", "wla1", "wla2")
_LABELS = ("key", "cohort", "eligible", "goal", "reference")
_OPEN = ("no_start", "no_close")
_OTHER = ("occupied", "cancelled", "unpublished")
_OUTCOMES = {
    "ordinary": (*_OPEN, "occupied"),
    "new": ("timely", "missing_start", "missing_end", "late"),
    "unpublished": (*_OPEN, "cancelled", "unpublished"),
}
# In order of _OUTCOMES, independent of whether P12 reached a closure.
_COUNTS = {
    "references": (44, 25, 11),
    "variants": (88, 32, 22),
    "controls": (180, 60, 742),
}


def _coverage(entries):
    def counts(rows):
        outcomes = Counter(r["outcome"] for r in rows)
        return dict(
            n=len(rows),
            closed=sum(r["clip"] is not None for r in rows),
            no_start=outcomes["no_start"],
            no_close=outcomes["no_close"],
        )

    by_origin = {
        origin: counts([r for r in entries if r["origin"] == origin])
        for origin in _OUTCOMES
    }
    outcomes = Counter(r["outcome"] for r in entries)
    return dict(
        **counts(entries),
        by_origin=by_origin,
        by_outcome={k: outcomes[k] for k in (*_OPEN, *_OUTCOMES["new"], *_OTHER)},
    )


def _inventory(entries):
    require(type(entries) is list and len(entries) == 1204, "wk314g_size")
    fields = {*_LABELS, "origin", "outcome", "clip"}
    seen, clips, groups = set(), Counter(), {k: [] for k in _COUNTS}
    for row in entries:
        require(type(row) is dict and fields <= row.keys(), "wk314g_fields")
        key, cohort, goal = row["key"], row["cohort"], row["goal"]
        origin, outcome, clip = row["origin"], row["outcome"], row["clip"]
        require(
            type(origin) is str
            and origin in _OUTCOMES
            and type(outcome) is str
            and outcome in _OUTCOMES[origin]
            and (
                clip is None if outcome in _OPEN else _valid_text(clip) and clip.strip()
            ),
            "wk314g_closure",
        )
        require(
            _valid_text(key)
            and key.strip()
            and key not in seen
            and _valid_text(row["reference"])
            and words(row["reference"])
            and type(cohort) is str
            and cohort in ("action", "query", "control")
            and (
                goal is None
                or type(goal) is str
                and lost_words._GOALS.get(goal) == cohort
            )
            and row["eligible"] is (goal is not None and origin == "new")
            and (not row["eligible"] or outcome == "timely"),
            "wk314g_identity",
        )
        seen.add(key)
        if clip is not None:
            clips[clip] += 1
        group = (
            "controls" if cohort == "control" else "references" if goal else "variants"
        )
        groups[group].append(row)
    coverage = {
        name: _coverage(rows) for name, rows in {"all": entries, **groups}.items()
    }
    require(
        all(
            tuple(x["n"] for x in coverage[name]["by_origin"].values()) == counts
            for name, counts in _COUNTS.items()
        )
        and sum(r["eligible"] and r["goal"] == "f02" for r in entries) == 2,
        "wk314g_population",
    )
    return coverage, clips


def _columns(columns, clips):
    def exact(d, keys):
        return type(d) is dict and d.keys() == keys and all(type(k) is str for k in d)

    require(exact(columns, set(ORDERS)), "wk314g_orders")
    for data in columns.values():
        require(exact(data, set(ARMS)), "wk314g_arms")
        for readings in data.values():
            require(
                exact(readings, clips.keys())
                and all(map(_valid_text, readings.values())),
                "wk314g_readings",
            )


def _drift(columns, arm, clips):
    a, b = columns["forward"][arm], columns["reverse"][arm]
    raw = {k for k in clips if a[k] != b[k]}
    normalized = {k for k in raw if words(a[k]) != words(b[k])}
    return raw, normalized


def _counts(clips, raw, normalized):
    return dict(
        changed_clips=len(raw),
        changed_positions=sum(clips[k] for k in raw),
        normalized_changed_clips=len(normalized),
        normalized_changed_positions=sum(clips[k] for k in normalized),
    )


def _pass(entries, base, candidate):
    new, controls, requests = [], {name: [] for name in _OTHER}, []
    for row in entries:
        clip = row["clip"]
        if clip is None:
            continue
        pair = {k: row[k] for k in _LABELS}
        pair.update(base=base[clip], candidate=candidate[clip])
        if row["origin"] == "new":
            new.append(pair)
        elif row["cohort"] == "control":
            controls[row["outcome"]].append(pair)
        else:
            requests.append(pair)

    main = lost_words.report(new)
    others = {
        name: lost_words.report(batch)["controls"] for name, batch in controls.items()
    }
    other_requests = lost_words.report(requests)["all"]
    # Only new references can meet the five-hit and local-off requirements.
    veto = Counter(main["veto"])
    for panel in others.values():
        veto["shared_control_exposure"] += panel["paired"]["shared_exposure"]
    for panel in (*others.values(), other_requests):
        veto["lost_negation"] += panel["paired"]["either_lost_negation"]
        veto["direction_inversion"] += panel["paired"]["either_inversion"]
    return dict(
        new=main, other_controls=others, other_requests=other_requests, veto=dict(+veto)
    )


def report(entries, columns):
    """Compare each adapter with base, aligning both orders by clip identity."""
    coverage, clips = _inventory(entries)
    _columns(columns, clips)
    changes = {arm: _drift(columns, arm, clips) for arm in ARMS}
    base_raw, base_normalized = changes["base"]
    pairs = {}
    for arm in ARMS[1:]:
        orders = {
            order: _pass(entries, columns[order]["base"], columns[order][arm])
            for order in ORDERS
        }
        raw, normalized = changes[arm]
        drift = _counts(clips, base_raw | raw, base_normalized | normalized)
        veto = Counter(orders["forward"]["veto"]) | Counter(orders["reverse"]["veto"])
        if drift["changed_positions"]:
            veto["drift"] = drift["changed_positions"]
        pairs[arm] = dict(orders=orders, drift=drift, veto=dict(veto))
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        coverage=coverage,
        distinct_clips=len(clips),
        drift={arm: _counts(clips, *delta) for arm, delta in changes.items()},
        pairs=pairs,
    )
