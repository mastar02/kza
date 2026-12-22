"""WK300-S. Paired synthetic BA1 opportunities at the first secondary close.

The caller authenticates the population, captures, model, scores and the
pre-fit ceiling. This report cannot establish replay parity beyond Sample,
nor certify the held training split, an ASR result or an action.
"""

from collections import Counter
from math import isfinite

from bridge_proof_inputs import COUNTERS
import closing_ceiling as cc
from experiment import require
from live_cache import BANKS
from live_inputs import PASSES

_COHORTS = ("action", "query", "control")
_ORIGINS = ("ordinary", "new", "unpublished")
_ISSUES = {
    "multiple",
    "ordinary_changed",
    "unverified_extra",
    "baseline_slot_changed",
    "probe_slot_changed",
    "historical_clip_changed",
    *("counter_" + name for name in COUNTERS),
}
_UNSAFE = ("missing_start", "missing_end", "late")
_LIMIT = 1600 * cc.SAMPLES_PER_MS


def _clock(r):
    w = r.window
    require(
        type(w) is cc.Window
        and all(
            t is None or type(t) is int and t > 0
            for t in (w.start, w.close, w.submitted)
        )
        and all(t is None or type(t) is int for t in (r.lag, r.output_lag)),
        "wk300s_clock",
    )
    if w.close is None:
        return (
            r.outcome == ("no_start" if w.start is None else "no_close")
            and (r.origin != "new" or bool(r.issues))
            and r.lag is None
            and r.output_lag is None
            and w.submitted is None
        )
    if not (
        w.start is not None
        and w.start < w.close
        and r.lag is not None
        and r.lag < w.close * cc.STEP
    ):
        return False
    # A producer issue may itself describe a change of origin. Preserve
    # those rows for the veto rather than converting them to invalid input.
    if not r.issues and (
        (r.outcome == "occupied") != (r.origin == "ordinary")
        or (r.outcome in (*_UNSAFE, "timely")) != (r.origin == "new")
    ):
        return False
    if w.submitted is None:
        return r.output_lag is None and r.outcome in ("cancelled", "occupied")
    if w.submitted != w.close + cc.TAIL or r.output_lag != r.lag + cc.TAIL * cc.STEP:
        return False
    if r.outcome in ("occupied", "unpublished", "missing_start"):
        return True
    # For an intact start, the phrase must end strictly after that start.
    if r.lag >= (w.close - w.start + 1) * cc.STEP:
        return False
    if r.lag < 0:
        return r.outcome == "missing_end"
    if r.lag > _LIMIT:
        return r.outcome == "late"
    return r.outcome == "timely"


def _identity(r):
    require(
        type(r) is cc.Sample
        and all(
            type(s) is str and s
            for s in (r.key, r.digest, r.split, r.cohort, r.origin, r.outcome)
        )
        and r.split in BANKS
        and r.cohort in _COHORTS
        and r.origin in _ORIGINS
        and type(r.missed) is bool
        and (
            (r.goal is None and not r.missed)
            or (
                type(r.goal) is str
                and r.goal in cc.GOALS
                and r.cohort == ("action" if r.goal <= "f07" else "query")
            )
        )
        and type(r.issues) is tuple
        and all(type(i) is str and i in _ISSUES for i in r.issues)
        and len(set(r.issues)) == len(r.issues),
        "wk300s_sample",
    )
    require(_clock(r), "wk300s_timing")
    return r.key, r.digest, r.split, r.cohort, r.origin, r.goal, r.missed


def _check(rows, scores):
    for table in (rows, scores):
        require(
            type(table) is dict
            and all(type(k) is str for k in table)
            and table.keys() == set(PASSES),
            "wk300s_orders",
        )
    identity = None
    for order in PASSES:
        items, values = rows[order], scores[order]
        require(
            type(items) is list and len(items) == sum(BANKS.values()),
            "wk300s_population",
        )
        current = [_identity(r) for r in items]
        keys = [r.key for r in items]
        require(len(set(keys)) == len(items), "wk300s_duplicate")
        if identity is None:
            require(
                [r.split for r in items]
                == [split for split, n in BANKS.items() for _ in range(n)]
                and all(
                    a.split != b.split or a.key < b.key
                    for a, b in zip(items, items[1:], strict=False)
                ),
                "wk300s_order",
            )
            require(
                {r.cohort for r in items} == set(_COHORTS)
                and {r.origin for r in items} == set(_ORIGINS)
                and {r.goal for r in items if r.goal} == set(cc.GOALS),
                "wk300s_classes",
            )
            identity = current
        require(identity == current, "wk300s_pair")
        require(
            type(values) is dict
            and all(type(k) is str for k in values)
            and values.keys() == set(keys),
            "wk300s_keys",
        )
        for r in items:
            s = values[r.key]
            if r.window.close is not None and r.window.close >= 12:
                require(type(s) is float and isfinite(s), "wk300s_score")
            else:
                require(s is None, "wk300s_abstention")


def _panels(items, scores, threshold):
    def counts(rows):
        raw = cc.counts(rows)
        available = [r for r in rows if scores[r.key] is not None]
        passed = [r for r in available if scores[r.key] > threshold]
        positive = cc.counts(passed)
        # Keep raw denominators but report timing of credited positives only.
        return dict(
            total=raw["total"],
            started=raw["started"],
            closed=raw["closed"],
            short=raw["closed"] - len(available),
            offered=raw["offered"],
            outcomes=raw["outcomes"],
            eligible=raw["eligible"],
            scored=len(available),
            above_zero=sum(scores[r.key] > 0 for r in available),
            positive=len(passed),
            positive_outcomes=positive["outcomes"],
            new_complete=positive["eligible"],
            by_800_ms=positive["by_800_ms"],
            local_off=positive["local_off"],
            closure=positive["closure"],
            offer=positive["offer"],
        )

    references = [r for r in items if r.goal]
    controls = [r for r in items if r.cohort == "control"]
    return dict(
        all=counts(items),
        cohorts={c: counts([r for r in items if r.cohort == c]) for c in _COHORTS},
        controls_by_origin={
            o: counts([r for r in controls if r.origin == o]) for o in _ORIGINS
        },
        references=counts(references),
        reference_by_goal={
            g: counts([r for r in references if r.goal == g]) for g in cc.GOALS
        },
        reference_by_split={
            s: counts([r for r in references if r.split == s]) for s in BANKS
        },
        missing=counts([r for r in references if r.missed]),
        f02=counts([r for r in references if r.goal == "f02"]),
    )


def report(rows, scores, threshold):
    """Require both passes for credit. Veto hazards on either, once per wave.

    Score dicts may be built in opposite execution orders. None denotes
    abstention, distinct from a nonpositive decision. A score drift still
    vetoes advancement when both decisions agree. Clock deltas use samples.
    """
    require(
        type(threshold) is float and isfinite(threshold) and threshold >= 0,
        "wk300s_threshold",
    )
    _check(rows, scores)
    veto = Counter()
    earned = []
    cancelled = 0
    for a, b in zip(rows["forward"], rows["reverse"], strict=True):
        pair = (a, b)
        values = [scores[order][a.key] for order in PASSES]
        decisions = [None if s is None else s > threshold for s in values]
        if a != b:
            veto["replay_drift"] += 1
        if values[0] != values[1]:
            veto["score_drift"] += 1
        if decisions[0] != decisions[1]:
            veto["decision_drift"] += 1
        veto.update(set(a.issues).union(b.issues))
        passed = [r for r, ok in zip(pair, decisions, strict=True) if ok]
        if a.cohort == "control" and passed:
            veto["control_positive"] += 1
            cancelled += any(r.outcome == "cancelled" for r in passed)
        veto.update({r.outcome for r in passed if r.outcome in _UNSAFE})
        if a == b and a.eligible and all(decisions):
            earned.append(a)

    extra = cc.counts(earned)
    if extra["total"] < 5:
        veto["insufficient"] = 5 - extra["total"]
    if not extra["local_off"]:
        veto["no_local_off"] = 1
    return dict(
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        independent_validation=False,
        threshold=threshold,
        orders={o: _panels(rows[o], scores[o], threshold) for o in PASSES},
        paired=dict(
            total=len(rows["forward"]),
            replay_drift=veto["replay_drift"],
            score_drift=veto["score_drift"],
            decision_drift=veto["decision_drift"],
            control_positive=veto["control_positive"],
            cancelled_control_positive=cancelled,
            new_complete=extra["total"],
            by_800_ms=extra["by_800_ms"],
            local_off=extra["local_off"],
        ),
        veto=dict(sorted(veto.items())),
        advance=not veto,
    )
