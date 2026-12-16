"""A wave can reappear across gaps. A publication cannot borrow a second clip."""

import copy

import pytest

import late_pressure_union as union
from experiment import Invalid
from late_pressure_test import F, N, record, signal


@pytest.mark.parametrize(
    "first,second,marked,expected",
    [
        (False, False, False, (0, 0, 0, 0, 1)),
        (False, True, False, (0, 1, 1, 0, 0)),
        (True, False, False, (1, 0, 1, 0, 0)),
        (True, True, False, (1, 1, 1, 1, 0)),
        (False, True, True, (0, 0, 0, 0, 1)),
    ],
)
def test_whole_means_a_single_unmarked_clip(first, second, marked, expected):
    data = signal()
    row = data[0]
    control, run = record(data)["runs"][:2]
    a, b = copy.deepcopy(control["clips"][0]), copy.deepcopy(control["clips"][0])
    if not first:
        a["end"] = (N + 12) * F
    if not second:
        b["start"] = (N + 12) * F
    b["cut"] = marked
    run["clips"] = [a, b]
    flags = union.flags(row, control, run)
    fields = (
        "first_whole",
        "second_whole",
        "either_whole",
        "both_whole",
        "neither_whole",
    )
    assert tuple(int("two_" + k in flags) for k in fields) == expected
    assert "two" in flags and "single_complete" not in flags
    assert ("two_second_covers" in flags) == second


def test_one_wave_not_counted_five_times_or_joined_across_gaps():
    data = signal()
    row = data[0]
    events = record(data)
    for i, run in enumerate(events["runs"][1:-1]):
        a = run["clips"][0]
        b = copy.deepcopy(a)
        if i % 2:
            a["end"] = (N + 12) * F
        else:
            b["start"] = (N + 12) * F
        run["clips"].append(b)
    counts = union.aggregate([(row, events)])["tune"]["requests"]
    assert counts["waves"]["n"] == 1
    assert counts["any_gap"]["two"] == counts["all_gaps"]["two"] == 1
    assert (
        counts["any_gap"]["two_first_whole"]
        == counts["any_gap"]["two_second_whole"]
        == 1
    )
    assert counts["any_gap"]["two_both_whole"] == 0
    assert counts["all_gaps"]["two_second_whole"] == 0
    assert counts["all_gaps"]["two_either_whole"] == 1


def test_reject_duplicate_missing_or_swapped_arm_and_more_than_two():
    data = signal()
    row = data[0]
    raw = record(data)
    with pytest.raises(Invalid, match="wave_order"):
        union.aggregate([(row, raw), (row, raw)])
    with pytest.raises(Invalid, match="unpaired_run"):
        union.aggregate([(row, raw | dict(runs=raw["runs"][1:]))])
    changed = copy.deepcopy(raw)
    changed["runs"][1]["gap"] = 35
    with pytest.raises(Invalid, match="unpaired_run"):
        union.aggregate([(row, changed)])
    raw["runs"][1]["clips"] *= 3
    with pytest.raises(Invalid, match="unexpected_multiplicity"):
        union.aggregate([(row, raw)])


def test_reconcile_both_arms_before_reusing_counts():
    data = signal()
    row = data[0]
    raw = record(data)
    report = union.score.Summary()
    obs = {r["gap"]: r for r in raw["runs"]}
    report.add(row, data[2], obs, obs)
    sealed = report.finish()
    summary = union.aggregate([(row, raw)])
    union.reconcile(sealed, summary)
    with pytest.raises(Invalid, match="sources_diverge"):
        union.reconcile(sealed | dict(changes=[{}]), summary)
    summary["tune"]["requests"]["by_gap"]["31"]["two"] += 1
    with pytest.raises(Invalid, match="pressure_mismatch"):
        union.reconcile(sealed, summary)
