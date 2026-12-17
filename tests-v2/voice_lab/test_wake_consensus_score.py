"""WN11-S. Scripted transfer grids, without inference, files or real signals."""

from itertools import product
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_score import OFF, ON, REJECT
import test_wake_literal_score as fixtures
import wake_consensus_score as s
import wake_journey_score as wn7
import wake_posterior_pairs as wn6p

sample = fixtures.sample
grid = fixtures.grid
M01 = "wn6_wn8_mass_01"
M1 = "wn6_wn8_mass_1"


@pytest.fixture
def inputs(grid):
    bank, masses, _ = grid
    old, candidate = [], []
    for bench, index, *_ in bank.slots:
        if bench == "fj1":
            c = bank.cases[bank.journey_rows[index]["id"]]
            old.append(REJECT)
            item = c["expected"] if c["request"] else None
        else:
            r = bank.before[bench][index]
            old.append(tuple(r["probs"]))
            item = r["item"] if r["category"] == "request" else None
        if item in ("off", "room_off", 0, 1, 2, 3, 6):
            candidate.append(OFF)
        elif item in ("on", "room_on", 4, 5, 7):
            candidate.append(ON)
        else:
            candidate.append(REJECT)
    return bank, old, candidate, candidate.copy(), masses


def _totals(cell):
    n = cell["n"]
    assert cell["eligible"] + cell["controls"] == n
    assert cell["positive"] + cell["abstained"] == n
    assert cell["closed_abstained"] + cell["without_window"] == cell["abstained"]
    assert (
        cell["covered"] + cell["cut_start"] + cell["cut_end"] - cell["cut_both"]
        == cell["closed"]
    )
    assert (
        cell["correct"] + cell["wrong_direction"] + cell["absent"] == cell["eligible"]
    )
    for ref in ("vs_wn5", "vs_wn6"):
        delta = cell[ref]
        assert sum(sum(t.values()) for t in delta["predictions"].values()) == n
        assert delta["gained"] + delta["retained"] == cell["correct_complete"]
        assert (
            delta["lost"] + delta["missed_both"]
            == cell["eligible"] - cell["correct_complete"]
        )
        for key, q in delta["risks"].items():
            assert q["introduced"] + q["retained"] == cell[key]


def test_canonical_population_equivalence_to_wn6p_wn7_and_privacy(inputs):
    bank, old, candidate, _, masses = inputs
    saved = encode([bank.before, bank.journey_rows, bank.cases, old, candidate, masses])
    result = s.summarize(*inputs)
    assert encode(result) == encode(s.summarize(*inputs))
    assert saved == encode(
        [bank.before, bank.journey_rows, bank.cases, old, candidate, masses]
    )
    assert result["synthetic_only"] is True
    assert all(
        result[k] is False
        for k in (
            "production_authorized_by_report",
            "independent_validation",
            "physical_actions_measured",
            "discard",
        )
    )
    assert len(result["decisions_sha256"]) == 64
    c = next(iter(bank.cases.values()))
    for value in (c["id"], c["text"], c["voice"], bank.slots[0][2]):
        assert value.encode() not in encode(result)
    assert result["primary"] == "wn6_wn8" and result["blockers"] == []
    assert tuple(result["rules"]) == s.RULES
    main = result["rules"]["wn6_wn8"]
    assert main == result["rules"]["wn6"] == result["rules"]["wn8"]
    assert result["rules"][M01]["discard"]  # No masses, independent of the primary.
    for b, expected in (
        ("ba15", (1152, 34, 128, 64, 960, 16)),
        ("wn4v", (384, 34, 32, 32, 320, 0)),
        ("fj1", (1204, 105, 110, 112, 982, 6)),
    ):
        view = main[b]
        total = view["total"]
        assert (
            total["n"],
            total["without_window"],
            total["eligible"],
            view["other_requests"]["n"],
            view["controls"]["n"],
            view["off_literal"]["n"],
        ) == expected
        assert view["literal_targets"]["n"] + view["variants"]["n"] == total["eligible"]
        assert total["correct_complete"] == view["eligible_requests"]["closed"]
        assert sum(q["n"] for q in view["by_control"].values()) == view["controls"]["n"]
        assert sum(q["n"] for q in view["by_voice"].values()) == total["n"]
        assert not total["exposed"] and "wrong_object" not in total
        joint = result["overlap"][b]["total"]["masks"]
        assert sum(joint["abstained"].values()) == total["closed"]
        assert (
            sum(joint["missed_complete"].values())
            == view["eligible_requests"]["closed"]
        )
        for rule in result["rules"].values():
            for name in (
                "total",
                "off_literal",
                "eligible_requests",
                "other_requests",
                "controls",
            ):
                _totals(rule[b][name])
    assert main["fj1"]["by_control"]["other_request"]["n"] > 0
    assert main["ba15"]["missing_off_literal"]["n"] == 7
    assert main["ba15"]["missing_clear_requests"]["n"] == 102

    # Compare against the actual historical scorers, including unclosed rows.
    after = {b: [dict(r) for r in rows] for b, rows in bank.before.items()}
    fj = [dict(r, wn5=None, wn6=None) for r in bank.journey_rows]
    for (b, i, *_), p5, p6 in zip(bank.slots, old, candidate, strict=True):
        if b == "fj1":
            fj[i].update(wn5=p5, wn6=p6)
        else:
            after[b][i]["probs"] = p6
    historical = wn6p.compare(bank.before, after)["arms"]["alone"]
    for b, reference in (
        ("ba15", historical["ba15"]),
        ("wn4v", historical["wn4v"]),
        ("fj1", wn7.summarize(bank.cases, fj)),
    ):
        for name in ("total", "eligible_requests", "other_requests"):
            expected_cell = reference[name]
            actual = main[b][name]
            assert all(actual[k] == v for k, v in expected_cell["after"].items())
            assert all(expected_cell[k] == v for k, v in actual["vs_wn5"].items())


def test_seal_binds_absences_indices_directions_and_objects(inputs):
    bank, old, p6, p8, masses = inputs
    p6[:] = p8[:] = [REJECT] * 2567
    p6[0] = p8[0] = OFF
    masses[0] = fixtures._mass(1)
    ledger = []
    for name, rows in (*bank.before.items(), ("fj1", bank.journey_rows)):
        for i, row in enumerate(rows):
            closed = row["trace"]["result"] == "closed"
            votes = [None] * 8
            if (name, i) == ("ba15", 0):
                votes = ["off"] * 6 + ["off_light", None]
            elif name == "wn4v" and row["probs"] == list(ON):
                votes[0] = "on"
            ledger.append([name, i, closed, votes])
    result = s.summarize(bank, old, p6, p8, masses)
    assert result["decisions_sha256"] == sha(encode(ledger))
    # The same directions and exposure counts can conceal a different object.
    masses[0] = fixtures._mass(3)
    ledger[0][-1][6] = "off_desk"
    changed = s.summarize(*inputs)
    assert changed["decisions_sha256"] == sha(encode(ledger))
    assert changed["decisions_sha256"] != result["decisions_sha256"]


def test_individual_swaps_do_not_cancel_veto_or_change_populations(inputs):
    bank, old, p6, p8, _ = inputs
    p8[0] = REJECT  # WN5 alone originally got this OFF right.
    p8[2] = REJECT
    for i, frame in ((4, 66), (5, 65)):
        bank.before["ba15"][i].update(
            first_bank=frame, first="bank", heads="bank", when="after"
        )
    a = s.summarize(*inputs)
    ba = a["rules"][s.PRIMARY]["ba15"]
    assert a["blockers"] == [
        "ba15_off_literal_loss_vs_wn5",
        "ba15_off_literal_loss_vs_wn6",
    ]
    pair = ba["off_literal"]["vs_wn5"]
    assert pair["gained"] == 14 and pair["lost"] == 1
    assert ba["off_literal"]["vs_wn6"]["lost"] == 2
    assert ba["missing_before_ordinary_requests"]["n"] == 1
    assert ba["before_ordinary_requests"]["vs_wn5"]["gained"] == 1
    assert ba["missing_clear_requests"]["n"] == 100
    assert a["discard"]
    p8[2], p8[3] = p8[3], p8[2]
    b = s.summarize(*inputs)
    assert b["rules"][s.PRIMARY]["ba15"]["total"] == ba["total"]
    assert a["decisions_sha256"] != b["decisions_sha256"]
    assert old[0] == p6[0] == OFF


def test_actual_overlap_distinguishes_opposition_and_net_zero_risk_changes(inputs):
    bank, old, p6, p8, _ = inputs

    def set_votes(i, a, b, c):
        bank.before["ba15"][i]["probs"] = a
        old[i], p6[i], p8[i] = a, b, c

    set_votes(48, ON, ON, OFF)
    set_votes(49, REJECT, OFF, OFF)
    set_votes(50, ON, ON, ON)
    set_votes(51, OFF, REJECT, OFF)
    set_votes(52, REJECT, ON, ON)
    set_votes(32, REJECT, ON, ON)  # A different kind of direct request.
    set_votes(4, OFF, ON, ON)  # Eligible nonliteral OFF, not a control.
    report = s.summarize(*inputs)
    overlap = report["overlap"]["ba15"]
    controls = overlap["controls"]
    assert overlap["by_control"]["negated"]["both_positive"]["wn6_wn8"] == dict(
        agree=3, opposed=1
    )
    assert controls["masks"]["exposed"]["111"] == 2
    assert controls["masks"]["exposed"]["011"] == 2
    assert controls["masks"]["exposed"]["101"] == 1
    assert controls["both_positive"]["wn6_wn8"] == {"agree": 3, "opposed": 1}
    assert overlap["variants"]["masks"]["wrong_direction"]["011"] == 1
    main = report["rules"][s.PRIMARY]["ba15"]
    assert main["controls"]["vs_wn5"]["risks"]["exposed"] == dict(
        introduced=2, resolved=2, retained=1
    )
    assert main["controls"]["exposed"] == 3 and main["other_requests"]["exposed"] == 1
    assert main["variants"]["wrong_direction"] == 1 and main["variants"]["exposed"] == 0
    assert report["rules"]["majority"]["ba15"]["variants"]["wrong_direction"] == 0
    assert (
        "ba15_exposed" in report["blockers"]
        and "ba15_wrong_direction" in report["blockers"]
    )


def test_cuts_full_formula_and_object_can_fail_independently(inputs):
    bank, _, p6, p8, masses = inputs
    row = bank.before["ba15"][4]
    row["onset"] -= 1
    row["end"] += 1
    masses[0] = fixtures._mass(3, 0.1)  # OFF desk vs OFF light.
    masses[1] = fixtures._mass(1)
    masses[2] = fixtures._mass(0, 0.1)  # Wrong polarity, vetoed by the pair.
    masses[4] = fixtures._mass(1, 0.1)  # Variant, clipped on both sides.
    assert p6[0] == p8[4] == OFF
    report = s.summarize(*inputs)
    assert report["blockers"] == ["ba15_incomplete_positive"]
    assert (
        report["overlap"]["ba15"]["total"]["masks"]["incomplete_positive"]["011"] == 1
    )
    loose = report["rules"][M01]
    tight = report["rules"][M1]
    cell = loose["ba15"]["total"]
    assert cell["correct"] == 3 and cell["correct_complete"] == 2
    assert cell["wrong_object"] == 1 and cell["correct_object"] == 2
    assert cell["correct_literal_complete"] == cell["correct_both_complete"] == 1
    assert (
        cell["outside_positive"] == cell["incomplete_positive"] == cell["cut_both"] == 1
    )
    assert {
        "ba15_wrong_object",
        "ba15_outside_positive",
        "ba15_incomplete_positive",
    } <= set(loose["blockers"])
    assert (
        "ba15_no_off_literal" in tight["blockers"]
        and "ba15_no_off_literal" not in loose["blockers"]
    )
    assert "wn4v_no_off_literal" not in tight["blockers"]


def test_all_abstain_and_missing_gain_in_one_cohort(inputs):
    bank, _, p6, p8, _ = inputs
    for cursor, (b, i, *_) in enumerate(bank.slots):
        if b == "fj1" and bank.cases[bank.journey_rows[i]["id"]]["cohort"] == "variant":
            p8[cursor] = REJECT
    report = s.summarize(*inputs)
    assert report["blockers"] == ["fj1_variant_no_improvement"]
    p8[:] = p6[:] = [REJECT] * 2567
    result = s.summarize(*inputs)
    assert {
        "ba15_no_clear_missing_request",
        "ba15_no_complete",
        "wn4v_no_complete",
        "fj1_no_complete",
        "ba15_no_improvement",
        "wn4v_no_improvement",
        "fj1_reference_no_improvement",
        "fj1_variant_no_improvement",
    } <= set(result["blockers"])
    assert result["rules"][s.PRIMARY]["fj1"]["total"]["absent"] == 110


def test_thresholds_ties_and_all_27_direction_patterns():
    for a, b, c in product((OFF, ON, REJECT), repeat=3):
        votes = s._vote(a, b, c, fixtures.ZERO)
        expected = "on" if b == c == ON else "off" if b == c == OFF else None
        assert votes[s.PRIMARY] == expected
        assert votes["unanimous"] == (expected if a == b else None)
        for vote, name in ((OFF, "off"), (ON, "on")):
            assert (votes["majority"] == name) == (
                (a, b, c).count(vote) >= 2
                and (a, b, c).count(REJECT) + (a, b, c).count(vote) == 3
            )
    below = math.nextafter(0.99, 0.0)
    assert s._vote(OFF, OFF, (0.0, below, 1 - below), fixtures.ZERO)[s.PRIMARY] is None
    assert s._vote(ON, ON, ON, (0.01, 0.0025, 0.0, 0.0))[M01] is None
    assert (
        s._vote(ON, ON, ON, (0.01, math.nextafter(0.0025, 0), 0.0, 0.0))[M01]
        == "on_light"
    )
    assert (
        s._vote(OFF, OFF, OFF, fixtures._mass(1, math.nextafter(0.1, 0.0)))[M1] is None
    )
    assert s._vote(ON, OFF, OFF, fixtures._mass(1, 0.1))[M1] == "off_light"


@pytest.mark.parametrize(
    "kind",
    [
        "not_list",
        "no_vote",
        "extra",
        "no_mass",
        "triple_list",
        "int",
        "bool",
        "negative",
        "nan",
        "inf",
        "sum",
        "wrong_mass",
        "bad_mass",
        "changed5",
        "changed_slot",
        "no_slot",
        "swapped_slots",
        "tampered",
        "changed_case",
    ],
)
def test_rejects_invalid_ledgers_or_tampered_identity(inputs, kind):
    bank, old, p6, p8, masses = inputs
    if kind == "not_list":
        p8 = tuple(p8)
    elif kind == "no_vote":
        old.pop()
    elif kind == "extra":
        p6.append(REJECT)
    elif kind == "no_mass":
        masses.pop()
    elif kind == "triple_list":
        p8[0] = list(ON)
    elif kind == "int":
        old[0] = (0, 1, 0)
    elif kind == "bool":
        p6[-1] = (True, 0.0, 0.0)
    elif kind == "negative":
        p8[-1] = (-1e-10, 0.0, 1.0)
    elif kind == "nan":
        old[-1] = (math.nan, 0.0, 0.0)
    elif kind == "inf":
        p8[-1] = (math.inf, 0.0, 0.0)
    elif kind == "sum":
        p6[4] = (0.3, 0.4, 0.1)
    elif kind == "wrong_mass":
        masses[1] = (0.5, 0.500000002, 0.0, 0.0)
    elif kind == "bad_mass":
        masses[-1] = (0.0, 0.0, 0.0, False)
    elif kind == "changed5":
        old[0] = (0.0, 1.0, 0.0)  # Same vote, different WN5 evidence.
    elif kind == "changed_slot":
        b, i, pin, clip = bank.slots[0]
        bank.slots[0] = (b, False, pin, clip)
    elif kind == "no_slot":
        bank.slots.pop()
    elif kind == "swapped_slots":
        bank.slots[:2] = reversed(bank.slots[:2])
    elif kind == "tampered":
        bank.journey_rows[-1]["pcm_sha256"] = "bad_canary"
    elif kind == "changed_case":
        next(iter(bank.cases.values()))["cohort"] = "bad_canary"
    with pytest.raises(Invalid, match="^wn11_score_invalid$"):
        s.summarize(bank, old, p6, p8, masses)
