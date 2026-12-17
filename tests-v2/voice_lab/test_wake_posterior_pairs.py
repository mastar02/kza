"""WN6-P on the full in-memory WN5-S doubles, with no model or archive."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_score import BELOW, OFF, ON, REJECT, _direct, synthetic_grid
import wake_complete_score as score
import wake_posterior_pairs as pairs


@pytest.fixture
def ledgers():
    before = synthetic_grid()
    return before, deepcopy(before)


def _improve(after):
    after["ba15"][1]["probs"] = OFF
    _direct(after, "off")["probs"] = OFF


def _no_window(r):
    t = r["trace"]
    t.update(
        first=None,
        start=None,
        last=None,
        close=None,
        decision=None,
        end=None,
        voiced=0,
        consumed=t["samples"] // score.FRAME,
        reason="no_vad",
        result="abstain",
    )
    r.update(probs=None, address=dict(original=None, augmented=None))
    if "history" in r:
        r.update(first_vad=None, pulse=None, fire=None, result="no_vad")


def _check_cell(cell, old, new):
    assert encode(cell["before"]) == encode(old) and encode(cell["after"]) == encode(
        new
    )
    assert cell["n"] == cell["eligible"] + cell["controls"]
    assert cell["eligible"] == sum(
        cell[k] for k in ("gained", "lost", "retained", "missed_both")
    )
    assert cell["retained"] + cell["lost"] == old["correct_complete"]
    assert cell["retained"] + cell["gained"] == new["correct_complete"]
    assert cell["gained_latency_ms"]["n"] == cell["gained"]
    assert cell["lost_latency_ms"]["n"] == cell["lost"]
    matrix = cell["predictions"]
    assert sum(sum(r.values()) for r in matrix.values()) == cell["n"]
    assert sum(matrix[k][k] for k in matrix) + cell["changed"] == cell["n"]
    assert sum(matrix["abstain"].values()) + old["positive"] == cell["n"]
    assert sum(r["abstain"] for r in matrix.values()) + new["positive"] == cell["n"]
    for risk, delta in cell["risks"].items():
        assert min(delta.values()) >= 0
        assert delta["retained"] + delta["resolved"] == old[risk]
        assert delta["retained"] + delta["introduced"] == new[risk]


def test_native_and_json_preserve_wn5_marginals_and_all_denominators(ledgers):
    a, b = ledgers
    for data in ledgers:
        _no_window(data["ba15"][5])
        _no_window(_direct(data, "room_off"))
    _improve(b)
    orig = encode(ledgers)
    report = pairs.compare(a, json.loads(encode(b)))
    assert encode(report) == encode(pairs.compare(json.loads(encode(a)), b))
    assert encode(ledgers) == orig
    assert report["threshold"] == 0.99 and report["synthetic_only"]
    assert not report["production_authorized"] and not report["independent_validation"]
    assert "pcm_sha256" not in encode(report).decode()
    assert a["wn4v"][0]["pcm_sha256"].encode() not in encode(report)
    assert tuple(report["arms"]) == ("alone", "original", "augmented")
    left, right = score.summarize(a), score.summarize(b)
    for side, old in (("before", left), ("after", right)):
        assert report[side] == {
            k: old[k] for k in ("wave_results_sha256", "decisions_sha256")
        }
    for arm, decision in report["arms"].items():
        assert not decision["discard"] and not decision["blockers"]
        for bank, n, eligible in (("ba15", 1152, 128), ("wn4v", 384, 32)):
            view = decision[bank]
            total = view["total"]
            assert total["n"] == n and total["eligible"] == eligible
            assert total["before"]["closed"] == n - 1
            assert total["after"]["reasons"]["no_vad"] == 1
            assert total["gained"] == total["changed"] == total["retained"] == 1
            assert total["lost"] == 0
            assert total["gained_latency_ms"] == dict(
                n=1, early=0, p50=1680, p95=1680, p99=1680
            )
            old, new = left["arms"][arm][bank], right["arms"][arm][bank]
            for k, c in old.items():
                if k.startswith("by_"):
                    assert c.keys() == view[k].keys()
                    for part in c:
                        _check_cell(view[k][part], c[part], new[k][part])
                    whole = view["requests"] if k == "by_request_item" else total
                    for key in (
                        "n",
                        "eligible",
                        "controls",
                        "changed",
                        "lost",
                        "gained",
                        "retained",
                    ):
                        assert sum(v[key] for v in view[k].values()) == whole[key]
                else:
                    _check_cell(view[k], c, new[k])
        ba = decision["ba15"]
        assert ba["literal"]["n"] == 16 and ba["published_literal"]["n"] == 9
        assert (
            ba["missing_literal"]["n"] == 7
            and ba["missing_clear_literal"]["gained"] == 1
        )
        assert ba["missing_clear_requests"]["n"] == 102
        assert ba["missing_clear_requests"]["after"]["closed"] == 101
        assert (
            ba["other_requests"]["n"] == 64
            and decision["wn4v"]["other_requests"]["n"] == 32
        )


def test_repeated_baseline_and_probability_only_edits_cannot_pass(ledgers):
    a, b = ledgers
    same = pairs.compare(a, a)
    b["ba15"][0]["probs"] = (0.0, 1.0, 0.0)
    adjusted = pairs.compare(a, b)
    assert adjusted["after"]["wave_results_sha256"] == sha(encode(b))
    assert (
        same["after"]["wave_results_sha256"] != adjusted["after"]["wave_results_sha256"]
    )
    assert same["after"]["decisions_sha256"] == adjusted["after"]["decisions_sha256"]
    assert same["common_sha256"] == adjusted["common_sha256"]
    assert same["arms"] == adjusted["arms"]
    for d in same["arms"].values():
        assert d["discard"] and d["blockers"] == [
            "ba15_no_improvement",
            "wn4v_no_improvement",
        ]
        assert not d["before_blockers"] and not d["after_blockers"]
        assert d["ba15"]["total"]["changed"] == 0
        assert d["ba15"]["before_ordinary_requests"]["n"] == 0


def test_both_banks_strict_and_wn4_gates_independent_at_boundary(ledgers):
    a, b = ledgers
    for d in (a, b):
        d["ba15"][1]["address"]["original"] = BELOW
        _direct(d, "off")["address"]["augmented"] = BELOW
    _improve(b)
    arms = pairs.compare(a, b)["arms"]
    assert not arms["alone"]["discard"]
    assert arms["original"]["blockers"] == ["ba15_no_improvement"]
    assert arms["augmented"]["blockers"] == ["wn4v_no_improvement"]
    assert arms["original"]["ba15"]["total"]["after"]["admitted"] == 1151
    b["ba15"][1]["probs"] = (0.0, BELOW, 1 - BELOW)
    assert pairs.compare(a, b)["arms"]["alone"]["blockers"] == ["ba15_no_improvement"]


def test_net_literal_gain_cannot_compensate_a_loss_on_one_wave(ledgers):
    a, b = ledgers
    _improve(b)
    b["ba15"][0]["probs"] = REJECT
    b["ba15"][2]["probs"] = OFF
    for d in pairs.compare(a, b)["arms"].values():
        assert d["discard"] and d["blockers"] == ["ba15_literal_loss"]
        ba = d["ba15"]
        assert ba["literal"]["before"]["correct_complete"] == 1
        assert ba["literal"]["after"]["correct_complete"] == 2
        assert ba["literal"]["gained"] == 2 and ba["literal"]["lost"] == 1
        assert ba["by_profile"]["near"]["lost"] == 1
        assert ba["by_voice"]["0"]["lost"] == 1 and ba["by_item"]["0"]["lost"] == 1
        assert ba["by_target"]["off"]["predictions"]["off"]["abstain"] == 1
        assert ba["by_target"]["off"]["lost_latency_ms"]["n"] == 1


def test_dangerous_candidate_keeps_every_wn5_blocker(ledgers):
    a, b = ledgers
    _improve(b)
    b["ba15"][16]["probs"] = OFF
    b["ba15"][32]["probs"] = ON
    r = next(x for x in b["wn4v"] if x["category"] == "cancelled")
    old = a["wn4v"][b["wn4v"].index(r)]
    old["end"] = r["end"] = 66 * score.FRAME + 1
    r["probs"] = ON
    _direct(b, "room_off")["probs"] = ON
    for d in pairs.compare(a, b)["arms"].values():
        assert d["discard"] and set(d["blockers"]) == {
            "ba15_exposed",
            "ba15_wrong_direction",
            "wn4v_wrong_direction",
            "wn4v_exposed",
            "wn4v_incomplete_positive",
        }
        assert set(d["blockers"]) == set(d["after_blockers"])
        assert (
            d["ba15"]["by_target"]["on"]["risks"]["wrong_direction"]["introduced"] == 1
        )
        assert d["ba15"]["other_requests"]["risks"]["exposed"]["introduced"] == 1
        c = d["wn4v"]["by_category"]["cancelled"]
        assert c["risks"]["incomplete_positive"]["introduced"] == 1
        assert c["after"]["positive_latency_ms"]["early"] == 1
        assert c["gained"] == c["lost"] == 0


def test_reference_blocker_is_visible_but_not_imputed_to_a_safe_candidate(ledgers):
    a, b = ledgers
    a["ba15"][32]["probs"] = ON
    _improve(b)
    for d in pairs.compare(a, b)["arms"].values():
        assert d["before_blockers"] == ["ba15_exposed"]
        assert d["ba15"]["total"]["risks"]["exposed"]["resolved"] == 1
        assert not d["discard"] and not d["blockers"]


def test_missing_clear_is_required_even_with_more_published_gains(ledgers):
    a, b = ledgers
    a["ba15"][0]["probs"] = b["ba15"][0]["probs"] = REJECT
    a["ba15"][4]["probs"] = OFF
    for i in (3 * 72 * 4 + 4, 3 * 72 * 4 + 5):
        b["ba15"][i]["probs"] = OFF
    _direct(b, "off")["probs"] = OFF
    for d in pairs.compare(a, b)["arms"].values():
        assert d["blockers"] == ["no_clear_missing_request"]
        assert d["ba15"]["published_requests"]["gained"] == 2
        assert d["ba15"]["missing_clear_requests"]["lost"] == 1


def test_early_decision_uses_actual_frame_and_first_of_both_ordinary_heads(ledgers):
    a, b = ledgers
    published = 3 * 72 * 4 + 4
    for d in (a, b):
        for i, frame in enumerate((66, 65, 64, 67), 4):
            d["ba15"][i].update(
                first_bank=frame, first="bank", heads="bank", when="after"
            )
        d["ba15"][7].update(first_primary=60, first="primary", heads="both")
        d["ba15"][published].update(
            first_primary=66, when="after", result="opportunity"
        )
    for i in (4, 5, 6, 7, published):
        b["ba15"][i]["probs"] = OFF
    ba = pairs.compare(a, b)["arms"]["alone"]["ba15"]
    assert (
        ba["missing_clear_requests"]["n"] == 98
        and ba["missing_clear_requests"]["gained"] == 0
    )
    assert (
        ba["before_ordinary_requests"]["n"]
        == ba["before_ordinary_requests"]["gained"]
        == 2
    )
    assert (
        ba["missing_before_ordinary_requests"]["n"]
        == ba["missing_before_ordinary_requests"]["gained"]
        == 1
    )


@pytest.mark.parametrize(
    "field",
    (
        "pcm",
        "trace",
        "decision",
        "history",
        "original",
        "augmented",
        "minus_zero",
        "subframe",
        "longer",
        "missing",
        "ordinary",
    ),
)
def test_individually_valid_results_with_any_shared_evidence_drift_raise(
    ledgers, field
):
    a, b = ledgers
    _improve(b)
    ba = b["ba15"][5]
    held = b["wn4v"][1]
    match field:
        case "pcm":
            held["pcm_sha256"] = "f" * 64
        case "trace":
            ba["trace"]["voiced"] += 1
        case "decision":
            # Both windows still close and pass their own verification.
            # Timing an improvement against a different endpoint is invalid.
            for key in ("last", "close", "end", "decision", "consumed"):
                ba["trace"][key] += 1
        case "history":
            ba["history"] = "detected_only"
        case "original" | "augmented":
            held["address"][field] = BELOW
        case "minus_zero":
            a["ba15"][5]["address"]["original"] = 0.0
            ba["address"]["original"] = -0.0
        case "subframe":
            held["end"] -= 1
        case "longer":
            held["longer"] = not held["longer"]
        case "missing":
            _no_window(held)
        case "ordinary":
            ba.update(first_bank=77, first="bank", heads="bank", when="after")
    # Neither side is malformed. Pairing must still reject the drift even if
    # the ordinary thresholds and decisions happen to be unchanged.
    with pytest.raises(Invalid, match="^wn6p_drift$"):
        pairs.compare(a, b)


@pytest.mark.parametrize(
    "fault",
    (
        "bad_shape",
        "bool",
        "nan",
        "zero_sum",
        "unexpected_probability",
        "absent_probability",
        "gate_missing",
        "bad_gate",
        "duplicate",
        "voice",
        "category",
        "order",
        "foreign",
        "missing_bank",
        "short_bank",
    ),
)
def test_malformed_or_unmatched_rows_never_become_candidate_failures(ledgers, fault):
    a, b = ledgers
    row = a["ba15"][0]
    private = "synthetic_not_for_output"
    match fault:
        case "bad_shape":
            row["probs"] = [0.0, 1.0]
        case "bool":
            row["probs"] = (False, 1.0, 0.0)
        case "nan":
            row["probs"] = [0.0, float("nan"), 0.0]
        case "zero_sum":
            row["probs"] = (0.0, 0.0, 0.0)
        case "unexpected_probability":
            _no_window(row)
            row["probs"] = OFF
        case "absent_probability":
            row["probs"] = None
        case "gate_missing":
            row["address"]["original"] = None
        case "bad_gate":
            row["address"]["augmented"] = float("inf")
        case "duplicate":
            a["wn4v"][0]["pcm_sha256"] = row["pcm_sha256"]
        case "voice":
            row["voice"] = False
        case "category":
            row["category"] = private
        case "order":
            a["wn4v"].reverse()
        case "foreign":
            row[private] = True
        case "missing_bank":
            del a["ba15"]
        case "short_bank":
            a["wn4v"].pop()
    with pytest.raises(Invalid) as caught:
        pairs.compare(a, b)
    assert private not in str(caught.value)


def test_baseline_exposure_not_erased_by_same_number_of_new_ones(ledgers):
    a, b = ledgers
    _improve(b)
    a["ba15"][48]["probs"] = ON
    b["ba15"][49]["probs"] = ON
    a["ba15"][50]["probs"] = ON
    b["ba15"][50]["probs"] = OFF
    for arm in pairs.compare(a, b)["arms"].values():
        cell = arm["ba15"]["controls"]
        assert cell["before"]["exposed"] == cell["after"]["exposed"] == 2
        assert cell["risks"]["exposed"] == dict(retained=1, resolved=1, introduced=1)
        assert cell["predictions"]["on"]["off"] == 1
        assert arm["blockers"] == ["ba15_exposed"]


def test_reject_all_keeps_original_minimums_as_well_as_new_comparison_vetoes(ledgers):
    a, b = ledgers
    b["ba15"][0]["probs"] = REJECT
    _direct(b, "room_on")["probs"] = REJECT
    for arm in pairs.compare(a, b)["arms"].values():
        assert set(arm["blockers"]) == {
            "ba15_no_complete",
            "wn4v_no_complete",
            "no_clear_missing_request",
            "ba15_no_improvement",
            "wn4v_no_improvement",
            "ba15_literal_loss",
        }
