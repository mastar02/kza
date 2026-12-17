"""WN9-M. Entirely fictitious WN8 inventory and scripted masses, no model."""

from copy import deepcopy
import math

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode
from test_wake_complete_score import OFF, ON, REJECT
import test_wake_encoder_votes as fixtures
from test_wake_journey_score import _closed
import wake_encoder_votes as v
import wake_literal_score as score

sample = fixtures.sample
ZERO = (0.0,) * 4
BA = {0: 1, 4: 0, 6: 3, 7: 2}
FJ = {"f01": 0, "f02": 1, "f03": 2, "f04": 3, "f05": 2}


def _mass(index, p=0.01):
    return tuple(p if index == i else 0.0 for i in range(4))


@pytest.fixture
def grid(sample, monkeypatch):
    bank, *_ = sample
    # The original WN8 doubles have *only* incomplete FJ windows. Extend the
    # closed ones through the exact right boundary without changing omissions.
    for slot, (bench, i, _, _) in enumerate(bank.slots):
        if bench == "fj1":
            row = bank.journey_rows[i]
            c = bank.cases[row["id"]]
            t = row["trace"] = _closed(c["samples"], last=c["end"] // 1280 - 4)
            clip, pin, *_ = fixtures._fixture(12, t["end"] - t["start"])
            bank.slots[slot] = (bench, i, pin, clip)
    monkeypatch.setattr(v.inputs, "FJ", v.journey._inventory(bank.journey_rows))
    return bank, [ZERO] * 2567, [REJECT] * 2567


def _script(grid):
    bank, masses, votes = grid
    for slot, (bench, i, *_) in enumerate(bank.slots):
        if bench == "ba15":
            index = BA.get(bank.before[bench][i]["item"])
        elif bench == "fj1":
            c = bank.cases[bank.journey_rows[i]["id"]]
            index = FJ.get(c["goal"]) if c["cohort"] == "reference" else None
        else:
            continue
        if index is not None:
            masses[slot] = _mass(index)
            votes[slot] = ON if index in (0, 2) else OFF


def test_complete_formula_partitions_omissions_and_no_disclosure(grid):
    _script(grid)
    bank, masses, votes = grid
    saved = encode([bank.before, bank.journey_rows, bank.cases, masses, votes])
    report = score.summarize(*grid)
    assert not report["discard"] and report["blockers"] == []
    assert report["synthetic_only"] is True
    assert all(
        report[k] is False
        for k in (
            "physical_actions_measured",
            "independent_validation",
            "production_authorized_by_report",
        )
    )
    rules = report["rules"]
    main = rules["literal"]
    assert set(rules) == {
        "literal",
        "agreement",
        "floor_1e_6",
        "floor_1e_4",
        "floor_1e_1",
    }
    assert rules["agreement"] == rules["floor_1e_6"] == rules["floor_1e_4"] == main
    assert rules["floor_1e_1"]["blockers"] == [
        "ba15_no_off_literal",
        "fj1_no_off_literal",
    ]
    for bench, expected in (
        ("ba15", (64, 64, 64, 960, 34)),
        ("wn4v", (0, 32, 32, 320, 34)),
        ("fj1", (30, 80, 112, 982, 105)),
    ):
        d = main[bench]
        total = d["total"]
        assert (
            tuple(
                d[k]["n"] for k in ("literal", "variants", "other_requests", "controls")
            )
            + (total["without_window"],)
            == expected
        )
        assert total["eligible"] == sum(expected[:2])
        assert (
            total["positive"]
            == total["correct_complete"]
            == d["literal"]["closed"]
            == total["agreed"]
        )
        assert (
            total["closed"]
            == total["covered"]
            == total["positive"] + total["closed_abstained"]
        )
        assert total["abstained"] == total["without_window"] + total["both_abstained"]
        assert total["n"] == sum(expected[:4]) == total["closed"] + expected[4]
        assert sum(t["n"] for t in d["by_control"].values()) == expected[3]
        assert all(type(x) is int and x >= 0 for x in total.values())
    assert main["ba15"]["off_literal"]["correct_complete"] == 16
    assert main["wn4v"]["off_literal"]["n"] == 0
    assert main["fj1"]["off_literal"]["n"] == 6
    for label, index in FJ.items():
        part = main["fj1"]["by_literal"][label]
        assert part["n"] == 6
        assert (
            part["correct_complete"]
            == part[("on_light", "off_light", "on_desk", "off_desk")[index]]
            > 0
        )
    assert encode([bank.before, bank.journey_rows, bank.cases, masses, votes]) == saved
    raw = encode(report)
    assert raw == encode(score.summarize(*grid))
    assert all(
        marker not in raw
        for marker in (b"Nexa", b"tune-", bank.journey_rows[0]["pcm_sha256"].encode())
    )


def test_individual_losses_survive_equal_net_counts_and_repeated_votes(grid):
    _, m, p = grid
    # Disjoint sets of old and new hits with one overlap. Slot 3 is cut
    # from the old vote by the next representable value below 0.99.
    m[0] = m[1] = m[3] = _mass(1)
    p[0] = p[2] = OFF
    below = math.nextafter(0.99, 0)
    p[3] = (0.0, below, 1.0 - below)
    p[1] = ON
    m[4] = _mass(0)
    p[4] = OFF
    main = score.summarize(*grid)["rules"]
    a = main["literal"]["ba15"]
    t = a["total"]
    assert t["positive"] == t["wn6_positive"] == 4
    assert t["correct_direction_complete"] == t["wn6_correct_direction_complete"] == 3
    assert t["lost"] == t["gained"] == 2
    assert t["agreed"] == t["new"] == t["removed"] == t["retained"] == 1
    assert t["switched"] == 2 and t["wrong_direction"] == 1
    assert a["variants"]["lost"] == a["variants"]["outside_positive"] == 1
    b = main["agreement"]["ba15"]["total"]
    assert b["positive"] == b["retained"] == 1
    assert b["lost"] == 2 and b["outside_positive"] == 0
    assert b["agreement_opposite"] == 2 and b["agreement_missing"] == 1
    assert t["agreement_opposite"] == t["agreement_missing"] == 0


@pytest.mark.parametrize("change", ["cases", "journey_rows"])
def test_case_and_row_permutation_is_not_a_measurement(grid, change):
    bank, *_ = grid
    assert (
        score.summarize(*grid)["rules"]["agreement"]["ba15"]["total"][
            "agreement_missing"
        ]
        == 0
    )
    data = getattr(bank, change)
    a, b = list(data)[:2] if change == "cases" else (0, 1)
    data[a], data[b] = data[b], data[a]
    with pytest.raises(Invalid, match="wn9_score_invalid"):
        score.summarize(*grid)


def test_wrong_object_even_with_same_direction_and_inputs_outside_grammar(grid):
    bank, m, p = grid
    _script(grid)
    # Index 0 is a local switch, 6 a desk switch. One false object only,
    # one inversion only, one with both attributes wrong.
    m[0], m[1], m[24] = _mass(3), _mass(0), _mass(0)
    m[4] = _mass(1)  # correct direction/object but non-literal request
    m[32] = _mass(0)  # setting
    m[48] = _mass(3)  # denial
    m[96] = _mass(1)  # withdrawal
    for i, (part, j, *_) in enumerate(bank.slots):
        if part == "wn4v":
            r = bank.before[part][j]
            if r["category"] == "request" and r["item"] == "room_off":
                m[i] = _mass(3)
    report = score.summarize(*grid)
    assert report["discard"] and report["blockers"] == [
        "ba15_outside_positive",
        "ba15_wrong_direction",
        "ba15_wrong_object",
        "wn4v_outside_positive",
    ]
    r = report["rules"]["literal"]
    a = r["ba15"]
    assert a["total"]["wrong_object"] == a["total"]["wrong_direction"] == 2
    assert a["total"]["outside_positive"] == 4
    assert a["variants"]["correct_direction_complete"] == 1
    assert a["variants"]["correct_complete"] == 0
    assert a["total"]["other_request_positive"] == 1
    assert a["total"]["control_positive"] == 2
    assert (
        a["by_control"]["negated"]["positive"]
        == a["by_control"]["cancelled"]["positive"]
        == 1
    )
    held = r["wn4v"]["variants"]
    assert held["outside_positive"] == held["correct_direction_complete"] > 0
    assert held["correct_complete"] == 0
    # WN6 agrees with the direction on the false object. It cannot fix it.
    assert report["rules"]["agreement"]["blockers"] == ["ba15_wrong_object"]


def test_early_and_late_cuts_can_never_supply_the_required_hit(grid):
    bank, m, p = grid
    for i in range(3):
        r = bank.before["ba15"][i]
        r["onset"] -= int(i != 1)
        r["end"] += int(i != 0)
        m[i], p[i] = _mass(1), OFF
    report = score.summarize(*grid)
    assert report["blockers"] == [
        "ba15_incomplete_positive",
        "ba15_no_off_literal",
        "fj1_no_off_literal",
    ]
    t = report["rules"]["literal"]["ba15"]["off_literal"]
    assert t["cut_start"] == t["cut_end"] == 2
    assert t["cut_both"] == 1
    assert t["correct_direction"] == t["incomplete_positive"] == 3
    assert t["correct_complete"] == t["correct_direction_complete"] == 0
    assert t["wn6_incomplete_positive"] == 3 and t["retained"] == 0


@pytest.mark.parametrize("floor", [1e-6, 1e-4, 0.01, 0.1])
def test_absolute_threshold_is_inclusive_and_never_renormalized(floor):
    assert score._choice(None, floor) is None
    assert score._choice(_mass(2, floor), floor) == "on_desk"
    assert score._choice(_mass(2, math.nextafter(floor, 0)), floor) is None
    assert score._choice((0.25, 0.125, 0.125, 0.0), floor) is None
    # Greater than all three alternatives individually is not enough.
    assert score._choice((0.25, 0.015625, 0.015625, 0.03125), floor) is None
    assert (
        score._choice((math.nextafter(0.25, 1), 0.015625, 0.015625, 0.03125), floor)
        == "on_light"
    )


def test_exact_wn6_crossover_on_each_population_not_historical_votes(grid):
    bank, m, p = grid
    pairs = deepcopy(bank.before)
    fj = [dict(r, wn5=None, wn6=None) for r in bank.journey_rows]
    for slot, (name, i, *_) in enumerate(bank.slots):
        vote = p[slot] = (OFF, ON, REJECT)[slot % 3]
        if name == "fj1":
            fj[i].update(wn5=REJECT, wn6=vote)
        else:
            pairs[name][i]["probs"] = vote
    _, summary, _ = v.pairs._validated(pairs)
    old = {k: summary["arms"]["alone"][k]["total"] for k in ("ba15", "wn4v")}
    old["fj1"] = v.journey.score.summarize(bank.cases, fj)["total"]["after"]
    result = score.summarize(bank, m, p)["rules"]["literal"]
    for name, expected in old.items():
        cell = result[name]["total"]
        for field in ("closed", "covered", "cut_start", "cut_end", "eligible"):
            assert cell[field] == expected[field]
        for field in ("positive", "incomplete_positive", "exposed", "wrong_direction"):
            assert cell["wn6_" + field] == expected[field]
        assert (
            cell["lost_direction"]
            == cell["wn6_correct_direction"]
            == expected["correct"]
        )
        assert (
            cell["lost"]
            == cell["wn6_correct_direction_complete"]
            == expected["correct_complete"]
        )
        assert (
            cell["without_window"] + cell["both_abstained"] + cell["removed"]
            == cell["n"]
        )


def test_only_primary_rule_controls_discard_and_no_cross_cohort_credit(grid):
    bank, m, p = grid
    # Two complete local offs are enough for the principal rule. The lower
    # diagnostic floors expose an additional control; WN6 supports neither.
    m[0] = _mass(1)
    m[48] = _mass(0, 0.0001)
    for i, (name, j, *_) in enumerate(bank.slots):
        if name != "fj1":
            continue
        c = bank.cases[bank.journey_rows[j]["id"]]
        if c["goal"] == "f02" and c["cohort"] == "reference":
            m[i] = _mass(1)
            break
    report = score.summarize(*grid)
    assert report["discard"] is False
    rules = report["rules"]
    assert (
        rules["floor_1e_6"]["blockers"]
        == rules["floor_1e_4"]["blockers"]
        == ["ba15_outside_positive"]
    )
    assert rules["agreement"]["discard"] is True
    for slot, (name, j, *_) in enumerate(bank.slots):
        if name != "fj1":
            continue
        c = bank.cases[bank.journey_rows[j]["id"]]
        if c["control"] == "withdrawal" or c["goal"] == "f06":
            m[slot] = _mass(0)
    main = score.summarize(*grid)["rules"]["literal"]
    assert main["blockers"] == ["fj1_outside_positive"]
    fj = main["fj1"]
    assert fj["controls"]["positive"] == fj["by_control"]["withdrawal"]["closed"] > 0
    assert fj["other_requests"]["positive"] > 0
    assert (
        fj["total"]["outside_positive"]
        == fj["controls"]["positive"] + fj["other_requests"]["positive"]
    )


def test_inclusive_mass_sum_tolerance_and_wn7_vote_tolerance(grid):
    _, m, p = grid
    m[0] = (1.0, 1e-9, 0.0, 0.0)
    p[0] = (0.99, 0.0, 0.0100009)
    assert (
        score.summarize(*grid)["rules"]["agreement"]["ba15"]["total"]["wrong_direction"]
        == 1
    )


@pytest.mark.parametrize(
    ("side", "value"),
    [
        (0, None),
        (0, list(ZERO)),
        (0, (1.0, 0.0, 0.0)),
        (0, (True, 0.0, 0.0, 0.0)),
        (0, (np.float32(0.5), 0.0, 0.0, 0.0)),
        (0, (0, 0.0, 0.0, 0.0)),
        (0, (-1e-10, 0.0, 0.0, 0.0)),
        (0, (1.0 + 1e-10, 0.0, 0.0, 0.0)),
        (0, (1.0, 2e-9, 0.0, 0.0)),
        (0, (float("nan"), 0.0, 0.0, 0.0)),
        (0, (float("inf"), 0.0, 0.0, 0.0)),
        (1, None),
        (1, list(ON)),
        (1, (0.0, 1.0)),
        (1, (0.0, False, 1.0)),
        (1, (0.0, 1, 0.0)),
        (1, (np.float64(0.99), 0.0, 0.01)),
        (1, (0.0, 0.9, 0.099998)),
        (1, (0.0, 0.9, 0.100002)),
        (1, (0.0, 1.0 + 1e-10, 0.0)),
        (1, (float("nan"), 0.0, 1.0)),
        (1, (0.0, float("-inf"), 1.0)),
        (1, ("private_canary", 0.0, 1.0)),
    ],
)
def test_reject_bad_numeric_evidence_even_in_final_slot(grid, side, value):
    grid[side + 1][-1] = value
    with pytest.raises(Invalid, match="^wn9_score_invalid$"):
        score.summarize(*grid)


@pytest.mark.parametrize(
    "field",
    [
        "outer",
        "extra",
        "missing",
        "duplicate",
        "swap",
        "bad_slot",
        "bool",
        "cross",
        "case",
        "trace",
        "closure",
        "pcm",
    ],
)
def test_reject_slot_and_grid_mutations(grid, field):
    bank, m, p = grid
    if field == "outer":
        m = tuple(m)
    elif field == "extra":
        p.append(REJECT)
    elif field == "missing":
        m.pop()
    elif field == "duplicate":
        bank.slots[1] = bank.slots[0]
    elif field == "swap":
        bank.slots[-2:] = bank.slots[-2:][::-1]
    elif field == "bad_slot":
        bank.slots[0] = list(bank.slots[0])
    elif field == "bool":
        bank.slots[0] = ("ba15", False, *bank.slots[0][2:])
    elif field == "cross":
        bank.slots[0] = ("fj1", 0, *bank.slots[0][2:])
    elif field == "case":
        next(iter(bank.cases.values()))["goal"] = "f02"
    elif field == "trace":
        bank.before["ba15"][0]["trace"]["end"] += 1
    elif field == "closure":
        bank.before["wn4v"][-1]["trace"]["result"] = "closed"
    elif field == "pcm":
        bank.slots[0] = (*bank.slots[0][:2], "0" * 64, bank.slots[0][3])
    with pytest.raises(Invalid, match="^wn9_score_invalid$"):
        score.summarize(bank, m, p)
