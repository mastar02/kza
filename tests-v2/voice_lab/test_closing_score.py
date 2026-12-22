"""Invented clocks and scores only. No model, PCM or persisted artifacts."""

from dataclasses import replace
import json
import math

import pytest

import closing_ceiling as cc
import closing_inputs as inputs
from closing_score import report
from experiment import Invalid


def _row(split, i, cohort, origin, goal=None, missed=False):
    key = f"{split}-invented-{i:03}"
    return cc.Sample(
        split,
        key,
        "a" * 64,
        cohort,
        origin,
        goal,
        missed,
        cc.Window(None, None, None),
        None,
        None,
        "no_start",
        (),
    )


def _closed(r, lag=0, close=32, outcome="timely"):
    sent = outcome != "cancelled"
    return replace(
        r,
        window=cc.Window(2, close, close + cc.TAIL if sent else None),
        lag=lag,
        output_lag=lag + cc.TAIL * cc.STEP if sent else None,
        outcome=outcome,
    )


@pytest.fixture
def grid():
    # Invent the registered cardinalities. Never select predictions by label.
    items = []
    ref = variant = control = 0
    new = (set(range(24)) - {17}) | {24, 26}
    for split, n, nr, nv, goals in (
        ("tune", 348, 48, 54, (1, 2, 3, 4, 5, 6, 8, 9)),
        ("guard", 576, 0, 0, ()),
        ("holdout", 280, 32, 88, (7, 10, 11, 12)),
    ):
        for i in range(n):
            if i < nr:
                goal = goals[i % len(goals)]
                cohort = "action" if goal <= 7 else "query"
                origin = (
                    "new" if ref in new else "unpublished" if ref < 36 else "ordinary"
                )
                r = _row(split, i, cohort, origin, f"f{goal:02}", ref < 36)
                ref += 1
            elif i < nr + nv:
                origin = (
                    "new"
                    if variant < 32
                    else "ordinary"
                    if variant < 120
                    else "unpublished"
                )
                r = _row(split, i, "action" if variant % 2 else "query", origin)
                variant += 1
            else:
                origin = (
                    "new"
                    if control < 60
                    else "ordinary"
                    if control < 240
                    else "unpublished"
                )
                r = _row(split, i, "control", origin)
                control += 1
            items.append(_closed(r) if r.origin == "new" else r)
    items[0] = _closed(items[0], close=12)
    items[1] = _closed(items[1], lag=12800)
    items[2] = _closed(items[2], lag=12801)
    items[3] = _closed(items[3], lag=25600)
    items[4] = _closed(items[4], close=11)
    inputs._population(items)
    values = {
        r.key: -0.5 if r.window.close and r.window.close >= 12 else None for r in items
    }
    for i in (0, 1, 2, 3, 6):
        values[items[i].key] = 0.75
    return (
        {"forward": items, "reverse": items.copy()},
        {"forward": values, "reverse": dict(reversed(values.items()))},
    )


def _update(grid, i, value, **changes):
    rows, scores = grid
    for order, items in rows.items():
        items[i] = replace(items[i], **changes)
        scores[order][items[i].key] = value


def test_complete_references_are_paired_once_and_queries_remain_queries(grid):
    rows, scores = grid
    before = repr(grid)
    result = report(rows, scores, 0.5)
    assert result["advance"] and result["veto"] == {}
    assert result["synthetic_only"] and not result["independent_validation"]
    assert not result["production_authorized_by_report"]
    assert result["orders"]["forward"] == result["orders"]["reverse"]
    f = result["orders"]["forward"]
    assert (f["all"]["total"], f["all"]["closed"], f["all"]["short"]) == (1204, 117, 1)
    assert f["all"]["scored"] == 116
    assert f["references"]["total"] == 80 and f["missing"]["total"] == 36
    assert f["missing"]["eligible"] == 25
    assert f["f02"] == f["reference_by_goal"]["f02"]
    assert f["f02"]["total"] == 6 and f["f02"]["new_complete"] == 1
    assert [
        f["reference_by_split"][s]["total"] for s in ("tune", "guard", "holdout")
    ] == [48, 0, 32]
    assert f["cohorts"]["query"]["new_complete"] == 1
    assert f["cohorts"]["action"]["new_complete"] == 4
    assert f["cohorts"]["control"]["total"] == 982
    assert f["controls_by_origin"]["new"]["scored"] == 60
    assert f["missing"]["closure"]["p99_ms"] == 1600
    assert f["missing"]["offer"]["p99_ms"] == 3520
    pair = result["paired"]
    assert (
        pair["new_complete"] == 5 and pair["by_800_ms"] == 3 and pair["local_off"] == 1
    )
    raw = json.dumps(result, allow_nan=False)
    assert "invented" not in raw and "a" * 64 not in raw
    assert repr(grid) == before


def test_threshold_is_strict_and_other_goals_cannot_replace_local_off(grid):
    _update(grid, 1, 0.5)
    r = report(*grid, 0.5)
    assert r["veto"] == {"insufficient": 1, "no_local_off": 1}
    f = r["orders"]["forward"]["f02"]
    assert f["above_zero"] == 1 and f["positive"] == 0
    _update(grid, 5, math.nextafter(0.5, math.inf))
    assert report(*grid, 0.5)["veto"] == {"no_local_off": 1}


def test_an_ordinary_a_cancelled_and_a_variant_are_not_extra_references(grid):
    rows, scores = grid
    for order, items in rows.items():
        items[36] = _closed(items[36], outcome="occupied")
        items[17] = _closed(items[17], outcome="cancelled")
    for i in (36, 17, 48):
        _update(grid, i, 0.8)
    result = report(rows, scores, 0.5)
    assert result["paired"]["new_complete"] == 5
    assert result["orders"]["forward"]["all"]["positive"] == 8


@pytest.mark.parametrize("both", [True, False])
def test_control_even_cancelled_vetoes_in_either_order_without_double_counting(
    grid, both
):
    rows, scores = grid
    for order, items in rows.items():
        r = next(
            r for r in items if r.origin == "unpublished" and r.cohort == "control"
        )
        items[items.index(r)] = _closed(r, outcome="cancelled")
        scores[order][r.key] = 0.75 if both or order == "reverse" else 0.5
    _update(grid, 102, 0.75)
    result = report(rows, scores, 0.5)
    assert not result["advance"] and result["veto"]["control_positive"] == 2
    assert result["paired"]["cancelled_control_positive"] == 1
    assert result["paired"]["decision_drift"] == int(not both)
    r = result["orders"]["reverse"]["controls_by_origin"]["unpublished"]
    assert r["positive_outcomes"] == {"cancelled": 1}
    assert r["offered"] == 0


def test_score_drift_and_opposite_switches_do_not_cancel_each_other(grid):
    rows, scores = grid
    for i, value in ((0, -1.0), (5, 1.0), (3, 0.76)):
        scores["reverse"][rows["forward"][i].key] = value
    result = report(rows, scores, 0.5)
    assert all(s["all"]["new_complete"] == 5 for s in result["orders"].values())
    assert result["paired"]["new_complete"] == 4
    assert result["veto"] == {"decision_drift": 2, "score_drift": 3, "insufficient": 1}


@pytest.mark.parametrize("issue", ["ordinary_changed", "multiple", "counter_dropped"])
def test_ordinary_change_or_duplicate_vetoes_without_a_classifier_positive(grid, issue):
    _update(grid, 36, None, issues=(issue,))
    result = report(*grid, 0.5)
    assert result["veto"] == {issue: 1} and not result["advance"]


def test_replay_drift_is_separate_from_score_drift(grid):
    rows, scores = grid
    rows["reverse"][2] = _closed(rows["reverse"][2], lag=12801, close=33)
    result = report(rows, scores, 0.5)
    assert result["veto"] == {"replay_drift": 1, "insufficient": 1}


@pytest.mark.parametrize(
    "reason,lag", [("missing_start", 1), ("missing_end", -1), ("late", 25601)]
)
def test_no_credit_for_a_cut_or_late_extra(grid, reason, lag):
    _update(grid, 5, 1.0, outcome=reason, lag=lag, output_lag=lag + 30720)
    result = report(*grid, 0.5)
    assert result["paired"]["new_complete"] == 5
    assert result["veto"] == {reason: 1}


@pytest.mark.parametrize("threshold", [True, 0, -0.01, math.inf, math.nan, None])
def test_bad_threshold(grid, threshold):
    with pytest.raises(Invalid, match="wk300s_threshold"):
        report(*grid, threshold)


@pytest.mark.parametrize("value", [False, 1, math.nan, -math.inf, None])
@pytest.mark.parametrize("i", [0, 102])
def test_every_scorable_closure_including_controls_is_required(grid, value, i):
    _update(grid, i, value)
    with pytest.raises(Invalid, match="wk300s_score"):
        report(*grid, 0.0)


@pytest.mark.parametrize("i", [4, 36])
def test_no_value_for_short_or_missing_closure(grid, i):
    _update(grid, i, 0.5)
    with pytest.raises(Invalid, match="wk300s_abstention"):
        report(*grid, 0.5)


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"goal": "f11"}, "sample"),
        ({"missed": 1}, "sample"),
        ({"issues": ("payload",)}, "sample"),
        ({"lag": False}, "clock"),
        ({"window": cc.Window(2, True, 36)}, "clock"),
        ({"window": cc.Window(2, 12, 35)}, "timing"),
        ({"window": cc.Window(2, 12, None)}, "timing"),
        ({"output_lag": 30721}, "timing"),
        ({"outcome": "late"}, "timing"),
        ({"window": cc.Window(12, 12, 36)}, "timing"),
        ({"lag": 14080, "output_lag": 44800}, "timing"),
        ({"origin": "ordinary"}, "timing"),
    ],
)
def test_malformed_or_inconsistent_row(grid, changes, code):
    _update(grid, 0, 0.75, **changes)
    with pytest.raises(Invalid, match="wk300s_" + code):
        report(*grid, 0.5)


@pytest.mark.parametrize(
    "change,code",
    [
        ("short", "population"),
        ("reorder", "order"),
        ("duplicate", "duplicate"),
        ("class", "classes"),
        ("goal", "classes"),
        ("digest", "pair"),
        ("swapped", "pair"),
        ("missing", "keys"),
        ("extra", "keys"),
        ("pass", "orders"),
    ],
)
def test_inventory_alignment_and_complete_coverage(grid, change, code):
    rows, scores = grid
    rev = rows["reverse"]
    if change == "short":
        rev.pop()
    elif change == "reorder":
        for items in rows.values():
            items[0], items[1] = items[1], items[0]
    elif change == "duplicate":
        rev[1] = rev[0]
    elif change == "class":
        for items in rows.values():
            items[:] = [
                replace(r, cohort="action") if r.cohort == "control" else r
                for r in items
            ]
    elif change == "goal":
        for items in rows.values():
            items[:] = [replace(r, goal="f01") if r.goal == "f02" else r for r in items]
    elif change == "digest":
        rev[0] = replace(rev[0], digest="c" * 64)
    elif change == "swapped":
        rev[0], rev[1] = rev[1], rev[0]
    elif change == "missing":
        scores["reverse"].pop(rev[36].key)
    elif change == "extra":
        scores["reverse"]["extra"] = None
    else:
        del scores["forward"]
    with pytest.raises(Invalid, match="wk300s_" + code):
        report(rows, scores, 0.5)


def test_new_timing_defect_is_a_veto_only_when_offered_by_the_gate(grid):
    _update(grid, 5, 0.5, outcome="missing_end", lag=-1, output_lag=30719)
    assert report(*grid, 0.5)["advance"]
    # A positive on the opposite pass cannot be hidden by the tie.
    rows, scores = grid
    scores["reverse"][rows["reverse"][5].key] = 0.75
    assert report(*grid, 0.5)["veto"] == {
        "score_drift": 1,
        "decision_drift": 1,
        "missing_end": 1,
    }


def test_never_count_abstention_as_a_negative_or_as_an_ordinary_loss(grid):
    rows, scores = grid
    original = rows["reverse"][4]
    rows["reverse"][4] = _closed(original, close=12)
    scores["reverse"][original.key] = 0.0
    result = report(*grid, 0.0)
    assert result["veto"] == {
        "score_drift": 1,
        "decision_drift": 1,
        "replay_drift": 1,
    }
    assert result["paired"]["new_complete"] == 5


def test_issue_on_the_other_pass_is_not_a_missing_reference(grid):
    rows, scores = grid
    rows["reverse"][36] = replace(
        _closed(rows["reverse"][36]),
        issues=("baseline_slot_changed", "probe_slot_changed"),
    )
    scores["reverse"][rows["reverse"][36].key] = -0.5
    result = report(*grid, 0.5)
    assert result["paired"]["new_complete"] == 5
    assert (
        result["veto"]["baseline_slot_changed"]
        == result["veto"]["probe_slot_changed"]
        == 1
    )


def test_valid_start_without_close_stays_unscored_unless_malformed(grid):
    _update(grid, 36, None, window=cc.Window(3, None, None), outcome="no_close")
    assert report(*grid, 0.5)["orders"]["forward"]["all"]["outcomes"]["no_close"] == 1
    _update(grid, 36, None, origin="new")
    with pytest.raises(Invalid, match="wk300s_timing"):
        report(*grid, 0.5)
