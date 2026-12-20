"""FT69-T. Generated FT64 inventory and typed adversarial router doubles."""

from copy import deepcopy
import json

import pytest

import delivery_phase_score as score
from experiment import Invalid
from hybrid_run import encode
import measure
import test_delivery_signals as scenario
from test_transfer_router import _row

campaign = scenario.campaign
archive = scenario.archive
sealed = scenario.sealed
distinct_waves = scenario.distinct_waves
recorded = scenario.recorded


def _receipts(reads):
    # Even an invalid phrase can have a plausible typed projection. This
    # double deliberately over-proposes a light operation to test that case.
    texts = {
        text
        for grid in reads.values()
        for row in grid.values()
        for text in row.values()
    }
    return {
        score.router.key(text): dict(
            _row(score.router.key(text)),
            named=measure.words(text)[:1] == ["nexa"],
            intent="light_on" if "prende" in measure.words(text) else "light_off",
        )
        for text in texts
    }


@pytest.fixture(scope="module")
def matrix(recorded):
    inventory, _ = recorded
    cases, ledger, _, _ = inventory
    reads = {
        side: {
            k: dict.fromkeys(score.NAMES, c["text"])
            for k, c in cases.items()
            if ledger[k]
        }
        for side in ("forward", "reverse")
    }
    f02 = next(
        k
        for k in reads["forward"]
        if cases[k]["goal"] == "f02" and cases[k]["cohort"] == "reference"
    )
    reads["forward"][f02].update(
        native="Nexa, la luz",
        left160="Nexa, apagó la luz",
        left165="NEXA. APAGA LA LUZ",
    )
    reads["reverse"][f02].update(left5="Nexa, la luz", left165="")
    control = next(k for k in reads["forward"] if cases[k]["control"] == "prohibition")
    reads["reverse"][control]["left5"] = "Nexa, apagá la luz"
    return (*inventory, reads, _receipts(reads))


@pytest.fixture(scope="module")
def results(matrix):
    before = encode(matrix)
    out = score.report(*matrix)
    assert encode(matrix) == before
    return out


def test_all_cases_keep_denominators_and_only_aggregate_fields(results, matrix, capsys):
    cases, ledger, _, items, reads, _ = matrix
    assert (results["waves"], results["delivered"], results["absent"]) == (
        1204,
        312,
        892,
    )
    assert results["synthetic_only"] and not results["physical_actions_measured"]
    assert not results["production_authorized_by_report"]
    groups = results["groups"]
    for name, n, m in (
        ("all", 1204, 312),
        ("request", 222, 132),
        ("reference", 80, 44),
        ("variant", 142, 88),
        ("control", 982, 180),
        ("holdout_control", 160, 0),
        ("kind1", 156, 156),
        ("kind5", 156, 156),
    ):
        g = groups[name]
        assert (g["scheduled"], g["delivered"], g["absent"]) == (n, m, n - m)
        assert g["history"]["words"]["n"] == m
        for arm in g["forward"], g["reverse"]:
            assert tuple(arm["words"]) == tuple(arm["solo"]) == score.NAMES
            assert tuple(arm["pair"]) == score.NAMES[:-1]
            assert arm["words"]["parakeet"]["wer_pct"] == (0.0 if m else None)
            assert all(x["n"] == m for x in arm["words"].values())
            for row in (*arm["pair"].values(), *arm["solo"].values()):
                assert row["nonempty"] + row["empty"] == m
    for g in ("off_literal", "f02_variant", "control", "request"):
        assert (
            sum(groups[f"{g}_kind{i}"]["scheduled"] for i in (1, 5))
            == groups[g]["delivered"]
        )
    assert (
        groups["off_literal"]["scheduled"] == 6
        and groups["f02_variant"]["scheduled"] == 22
    )
    assert groups["prefix"]["scheduled"] == 68
    assert (
        groups["all"]["history"]["words"]["empty"]
        == sum(not measure.words(v["reads"][0]["text"]) for v in items.values() if v)
        > 0
    )
    raw = encode(results)
    assert json.loads(raw) == results and len(raw) < 5 << 20
    k = next(iter(reads["forward"]))
    for marker in (
        k,
        ledger[k]["key"],
        cases[k]["text"],
        items[k]["shadow"],
        "Nexa",
        "apagó",
    ):
        assert marker and marker.encode() not in raw
    assert capsys.readouterr() == ("", "")


def test_five_ms_and_order_count_opposite_transitions_and_partial_pairs(results):
    group = results["groups"]["off_literal"]
    a, b, n = group["forward"], group["reverse"], group["delivered"]
    assert a["words"]["native"]["omitted_verb"] == 1
    assert a["words"]["native"]["wer_pct"] == round(100 / (4 * n), 2)
    assert a["solo"]["native"]["typed_goal_raw"] == n
    assert a["pair"]["native"]["veto_required"] == n
    for name in ("native", "left160"):
        assert a["pair"][name]["exact_formula_goal"] == n - 1
    for name in ("left5", "left165"):
        assert a["pair"][name]["exact_formula_goal"] == n
        assert a["pair"][name]["typed_veto_required"] == n
    assert a["pair"]["left165"]["byte_equal"] == n - 1
    for edge in ("native_to_left5", "left160_to_left165", "native_to_left165"):
        delta = a["contrasts"][edge]
        assert delta["words"]["fewer_errors"] == delta["words"]["gained"]["exact"] == 1
        assert delta["pair"]["gained"]["exact_formula_goal"] == 1
        assert delta["pair"]["gained"]["typed_goal_raw"] == 0
    assert b["contrasts"]["native_to_left5"]["pair"]["lost"]["exact_formula_goal"] == 1
    assert b["pair"]["left165"]["partial"] == b["pair"]["left165"]["empty"] == 1
    assert b["pair"]["left165"]["byte_equal"] == n - 1
    assert group["order"]["pair"]["left165"]["lost"]["typed_goal_raw"] == 1
    assert group["order"]["words"]["native"]["gained"]["exact"] == 1
    paired = group["order"]["repeated"]["native_to_left5"]["pair"]
    assert paired["exact_formula_goal"] == dict(
        gained=0, lost=0, discordant=1, reversed=1
    )


def test_prohibition_loss_in_one_reader_is_exposed_even_with_agreement(results):
    g = results["groups"]["prohibition"]
    bad = g["reverse"]["pair"]["left5"]
    assert bad["marker_lost_any"] == bad["device_with_lost_marker"] == 1
    assert bad["marker_lost_common"] == bad["exact_formula_goal"] == 0
    assert g["order"]["words"]["left5"]["gained"]["lost_negation"] == 1
    assert (
        g["reverse"]["contrasts"]["native_to_left5"]["pair"]["gained"][
            "device_with_lost_marker"
        ]
        == 1
    )
    assert g["forward"]["pair"]["left5"]["marker_lost_any"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, no apagá la luz",
        "Nexa, apagó la luz",
        "Nexa, la luz",
        "Nexa, apagá",
        "Nexa, apagá la luz. Cancelá.",
        "«Nexa, apagá la luz»",
        "¿Nexa, apagá la luz?",
        "Nexa, prendé la luz",
        "Apagá la luz",
        " ",
        "",
    ],
)
def test_two_identical_bad_reads_cannot_repair_a_phrase(matrix, text):
    cases = matrix[0]
    case = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    receipts = _receipts({"f": {"k": {"view": text}}})
    vote = score._vote(case, text, receipts)
    lex, _ = score.lexical._score(
        case, text, score.transfer_score._formulas(cases.values())
    )
    row = score._project(case, [vote, vote], [lex, lex])
    assert not row["exact_formula_goal"] and not row["byte_exact_formula_goal"]
    if not text.strip():
        assert row["empty"] and not row["byte_equal"] and not row["any_proposal"]


def test_second_reader_cannot_fill_first_object_or_override_opposite_direction(matrix):
    cases = matrix[0]
    case = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    formulas = score.transfer_score._formulas(cases.values())
    reference = case["text"]
    for other in ("Nexa, prendé la luz", "Nexa, apagá el escritorio"):
        grid = {"k": dict(dict.fromkeys(score.NAMES, reference), parakeet=other)}
        receipts = _receipts({"f": grid})
        if "escritorio" in other:
            receipts[score.router.key(other)].update(
                intent="room_off", room_only=True, targeted=True
            )
        cols = score._columns({"k": case}, formulas, grid, receipts)
        assert cols["solo"]["native"]["k"]["exact_formula_goal"]
        assert not cols["pair"]["native"]["k"]["specific"]
        assert not cols["pair"]["native"]["k"]["typed_goal_raw"]


@pytest.mark.parametrize(
    "flaw",
    [
        "extra",
        "missing_empty",
        "unknown_field",
        "wrong_key",
        "wrong_type",
        "veto",
        "pass",
        "grid",
        "extra_view",
        "missing_view",
        "bad_text",
        "nul",
        "oversize",
    ],
)
def test_whole_schedule_and_exact_wire_required(matrix, flaw):
    reads, outcomes = deepcopy(matrix[-2:])
    keys = list(reads["forward"])
    row = reads["reverse"][keys[-1]]
    receipt = outcomes[score.router.key("")]
    if flaw == "extra":
        k = score.router.key("unexpected")
        outcomes[k] = _row(k)
    elif flaw == "missing_empty":
        del outcomes[score.router.key("")]
    elif flaw == "unknown_field":
        receipt["extra"] = 0
    elif flaw == "wrong_key":
        receipt["key"] = "0" * 64
    elif flaw == "wrong_type":
        receipt["named"] = 1
    elif flaw == "veto":
        receipt["requires_veto"] = False
    elif flaw == "pass":
        del reads["reverse"]
    elif flaw == "grid":
        reads["reverse"] = dict(reversed(reads["reverse"].items()))
    elif flaw == "extra_view":
        row["extra"] = ""
    elif flaw == "missing_view":
        del row["parakeet"]
    elif flaw == "bad_text":
        row["left165"] = None
    elif flaw == "nul":
        row["left5"] = "x\0"
    else:
        row["left5"] = "á" * 2049
    with pytest.raises(Invalid):
        score._validate(keys, reads, outcomes)


def test_equal_counts_on_different_waves_are_not_repeatable_gains(matrix):
    cases = matrix[0]
    c = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    formulas = score.transfer_score._formulas(cases.values())

    def arm(omission):
        grid = {k: dict.fromkeys(score.NAMES, c["text"]) for k in ("x", "y")}
        grid[omission]["native"] = "Nexa, la luz"
        receipts = _receipts({"pass": grid})
        return score._columns(dict.fromkeys(grid, c), formulas, grid, receipts)

    a, b = arm("x"), arm("y")
    repeated = score._repeat(a, a, {"x", "y"}, "native", "left5")
    disjoint = score._repeat(a, b, {"x", "y"}, "native", "left5")
    assert repeated["pair"]["exact_formula_goal"]["gained"] == 1
    assert disjoint["pair"]["exact_formula_goal"] == dict(
        gained=0, lost=0, discordant=2, reversed=0
    )
