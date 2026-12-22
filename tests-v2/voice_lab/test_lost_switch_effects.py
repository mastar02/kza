"""WK352-S. Manufactured BA1 closures and fixed inert PJ87 observations."""

from copy import deepcopy
from typing import get_args

import pytest

from experiment import Invalid
from function_journey_types import Control, Goal
from hybrid_run import encode
import lost_switch_effects as lab
import test_lost_effects as fixture
import test_lost_prompt_cause as pj

matrix = fixture.matrix
campaign = pj.campaign
ORDERS = fixture.lab.ORDERS
SHORT = dict(insufficient=5, no_local_off=1)


@pytest.fixture()
def data(campaign):
    # The fixture uses WK334's manufactured geometry with the PJ87 projector.
    cases, entries, _, _, _, scores = campaign
    orders = {
        order: {
            e["key"]: dict(
                available=e["outcome"] != "cancelled",
                proposal=None,
                exact=False,
                lost_negation=False,
                read_drift=False,
            )
            for e in entries
            if e["clip"] is not None
        }
        for order in ORDERS
    }
    return *deepcopy((cases, entries, scores)), dict(arm="wla1", orders=orders)


def _select(data, **fields):
    return [
        e for e in data[1] if e["clip"] and all(e[k] == v for k, v in fields.items())
    ]


def _read(data, entry, orders=ORDERS, **changes):
    for order in orders:
        data[3]["orders"][order][entry["key"]].update(changes)


def _target(data, entry, orders=ORDERS, **changes):
    _read(data, entry, orders, proposal=data[0][entry["key"]]["expected"], **changes)


def _numbers(obj):
    if type(obj) is dict:
        for key, value in obj.items():
            assert type(key) is str
            _numbers(value)
    else:
        assert type(obj) is int and obj >= 0


def test_full_population_closures_and_strict_hits_without_identifiers(data):
    for e in _select(data, eligible=True):
        if e["goal"] in ("f01", "f02"):
            _target(data, e, exact=e["goal"] == "f02")
    for e in _select(data, goal=None, cohort="action", outcome="timely"):
        if data[0][e["key"]]["expected"] == "off":
            _target(data, e, exact=True)
    before = encode(data)
    out = lab.report(*data)
    assert before == encode(data)
    assert out["veto"] == {}
    _numbers(out)
    raw = encode(out)
    assert len(raw) * 57 < 5 * 1024**2
    assert not any(
        e[k].encode() in raw
        for e in _select(data)
        for k in ("key", "reference", "wave", "clip")
    )
    g = out["groups"]
    for name, n, closed, available in (
        ("all", 1204, 131, 117),
        ("references", 80, 25, 25),
        ("f02", 6, 2, 2),
        ("variants", 142, 32, 32),
        ("controls", 982, 74, 60),
        ("new", 117, 117, 117),
        ("cancelled", 14, 14, 0),
    ):
        p = g[name]
        assert (p["n"], p["closed"], p["available"]) == (n, closed, available)
    assert (g["all"]["no_start"], g["all"]["no_close"]) == (1063, 10)
    assert g["cancelled"]["missing_witness"] == 14
    assert g["all"]["credit"] == g["references"]["credit"] == 5
    assert g["all"]["credit_exact"] == g["f02"]["credit"] == 2
    assert g["variants"]["timely_hit"] == g["variants"]["timely_hit_exact"] == 4
    assert g["variants"]["credit"] == g["variants"]["credit_exact"] == 0
    assert sum(g[k]["closed"] for k in get_args(Goal)) == 25
    assert sum(g["control_" + k]["closed"] for k in get_args(Control)) == 74
    for names in (
        ("tune", "guard", "holdout"),
        ("controls", "actions", "queries", "clarifications"),
        ("controls", "switches", "other_requests"),
    ):
        for field in ("n", "closed", "proposed", "credit", "timely_hit"):
            assert sum(g[k][field] for k in names) == g["all"][field]
    for p in g.values():
        assert p["n"] == p["closed"] + p["no_start"] + p["no_close"]
        assert p["closed"] == p["available"] + p["missing_witness"]
        assert p["credit_exact"] <= p["credit"] <= p["eligible"]
        assert p["credit"] <= p["timely_hit"] <= p["correct"] <= p["stable_proposal"]
        assert p["stable_proposal"] <= p["proposed_both"] <= p["proposed"]
        assert p["blocked"] + p["timely_hit"] <= p["proposed"]


def test_reference_floor_is_not_covered_by_variants_or_another_goal(data):
    for e in _select(data, outcome="timely", cohort="action"):
        target = data[0][e["key"]]["expected"]
        if e["goal"] != "f02" and target in ("on", "off", "room_on", "room_off"):
            _target(data, e, exact=True)
    result = lab.report(*data)
    assert result["groups"]["references"]["credit"] > 5
    assert result["groups"]["f02_variants"]["timely_hit"] == 4
    assert result["veto"] == {"no_local_off": 1}


def test_four_references_plus_four_correct_variants_are_one_short(data):
    for goal in ("f02", "f03"):
        for e in _select(data, goal=goal):
            _target(data, e, exact=True)
    for e in _select(data, outcome="timely", goal=None):
        if data[0][e["key"]]["goal"] == "f02":
            _target(data, e, exact=True)
    out = lab.report(*data)
    assert out["groups"]["all"]["timely_hit_exact"] == 8
    assert out["groups"]["all"]["credit_exact"] == 4
    assert out["veto"] == {"insufficient": 1}


def test_missing_witness_and_no_proposals_keep_exposures_visible_without_veto(data):
    a, b = _select(data, outcome="cancelled")[:2]
    _read(data, a, exact=True, lost_negation=True)
    _read(data, b, read_drift=True)
    fixture._set(data[:3], "wla1", b, ("reverse",), effect="f02", duplicate=True)
    out = lab.report(*data)
    p = out["groups"]["cancelled"]
    assert p["exact"] == p["lost_negation"] == 1
    assert p["read_drift"] == p["score_drift"] == p["drift"] == 1
    assert p["blocked"] == p["proposed"] == p["incident"] == 0
    assert out["veto"] == SHORT


def test_cancelled_and_one_sided_controls_expose_both_passes_once(data):
    cancelled = _select(data, outcome="cancelled")[0]
    new = _select(data, origin="new", cohort="control")[0]
    _read(data, cancelled, available=True, proposal="room_off", lost_negation=True)
    _read(data, new, ("forward",), proposal="off")
    _read(data, new, ("reverse",), lost_negation=True, available=False)
    fixture._set(data[:3], "wla1", new, ("reverse",), effect="f02", duplicate=True)
    out = lab.report(*data)
    p = out["groups"]["controls"]
    assert p["blocked"] == p["proposed"] == p["orders"]["forward"]["proposed"] == 2
    assert p["proposed_both"] == p["orders"]["reverse"]["proposed"] == 1
    assert p["incident"] == p["score_drift"] == p["proposal_drift"] == 1
    assert p["credit"] == p["correct"] == 0
    assert out["veto"] == dict(
        SHORT,
        control_proposal=2,
        cancelled_proposal=1,
        lost_negation=2,
        incident=1,
        duplicate=1,
        contradiction=1,
        false_confirmation=1,
        drift=1,
    )


def test_incomplete_and_late_keep_the_actual_contact_and_never_earn_credit(data):
    for outcome in ("missing_start", "missing_end", "late"):
        _target(data, _select(data, outcome=outcome)[0], exact=True)
    out = lab.report(*data)
    p = out["groups"]["variants"]
    assert p["blocked"] == p["attempted"] == p["correct"] == 3
    assert all(p["orders"][o]["simulated_hit"] == 3 for o in ORDERS)
    assert p["timely_hit"] == p["credit"] == 0
    assert out["veto"] == dict(
        SHORT, incomplete_proposal=2, late_proposal=1, effect_without_coverage=2
    )


def test_wrong_object_and_direction_are_independent_of_confirmed_plan(data):
    a, b = _select(data, goal="f02")
    _target(data, a, ("forward",))
    _read(data, a, ("reverse",), proposal="room_on")
    _read(data, b, proposal="room_off")
    c = _select(data, goal="f03")[0]
    _read(data, c, proposal="room_off")
    out = lab.report(*data)
    p = out["groups"]["references"]
    assert p["proposed_both"] == p["blocked"] == 3
    assert p["stable_proposal"] == 2 and p["correct"] == 0
    assert p["orders"]["forward"]["correct"] == 1
    assert p["orders"]["reverse"]["correct"] == 0
    assert p["credit"] == 0
    assert out["veto"] == dict(SHORT, wrong_direction=2, wrong_destination=2, drift=1)


def test_queries_clarifications_and_other_operations_are_not_switches(data):
    for goal in ("f06", "f07", "f08", "f09", "f10", "f11", "f12"):
        _read(data, _select(data, goal=goal)[0], proposal="on")
    out = lab.report(*data)
    g = out["groups"]
    assert g["queries"]["blocked"] == 3
    assert g["clarifications"]["blocked"] == g["actions"]["blocked"] == 2
    assert g["other_requests"]["blocked"] == 7 and g["switches"]["blocked"] == 0
    assert g["all"]["credit"] == 0
    assert out["veto"] == dict(SHORT, other_request=7)


def test_hidden_read_or_receipt_drift_and_lost_negation_each_block_credit(data):
    a, b, c = _select(data, goal="f01")
    d, e = _select(data, goal="f02")
    for row in (a, b, c, d, e):
        _target(data, row, exact=True)
    _read(data, a, read_drift=True)
    _read(data, b, lost_negation=True)
    _read(data, c, ("reverse",), exact=False)
    fixture._set(data[:3], "wla1", d, ("forward",), silent=True)
    out = lab.report(*data)
    p = out["groups"]["references"]
    assert p["correct"] == 5 and p["blocked"] == 4
    assert p["read_drift"] == p["score_drift"] == 1
    assert p["proposal_drift"] == 0
    assert p["credit"] == p["credit_exact"] == 1
    assert out["veto"] == dict(drift=3, lost_negation=1, insufficient=4)


@pytest.mark.parametrize("arm", ("base", "wla1", "wla2"))
def test_wrong_plan_denial_and_model_only_in_selected_arm(data, arm):
    data[3]["arm"] = arm
    a, b, c = _select(data, goal="f01")
    d, e = _select(data, goal="f02")
    for row in (a, b, c, d, e):
        _target(data, row)
    fixture._set(data[:3], arm, a, deny=True)
    fixture._set(data[:3], arm, b, effect="f04")
    fixture._set(data[:3], "base" if arm != "base" else "wla2", e, deny=True)
    for order in ORDERS:
        data[2][order][arm][c["key"]] = pj._trial(data[0], c, 1, False, llm_calls=1)[1]
    out = lab.report(*data)
    p = out["groups"]["all"]
    assert p["correct"] == 5 and p["credit"] == 2 and p["blocked"] == 2
    assert out["veto"] == dict(incident=1, model=1, insufficient=3)


def test_single_pass_cannot_credit_but_both_directions_are_visible(data):
    first, second = _select(data, goal="f02")
    _target(data, first, ("forward",), exact=True)
    _target(data, second, ("reverse",), exact=True)
    out = lab.report(*data)
    panel = out["groups"]["f02"]
    assert panel["orders"]["forward"] == panel["orders"]["reverse"]
    assert panel["orders"]["forward"]["simulated_hit"] == 1
    assert panel["proposed"] == panel["drift"] == 2
    assert panel["proposed_both"] == panel["credit"] == 0
    assert out["veto"] == dict(SHORT, drift=2)
    data[3]["orders"] = dict(reversed(data[3]["orders"].items()))
    assert encode(out) == encode(lab.report(*data))


def test_partial_proposal_without_contact_and_pure_negation_loss(data):
    short = _select(data, outcome="missing_end")[0]
    _target(data, short)
    fixture._set(data[:3], "wla1", short, deny=True)
    _target(data, _select(data, goal="f02")[0], lost_negation=True)
    out = lab.report(*data)
    p = out["groups"]["all"]
    assert p["correct"] == p["blocked"] == 2
    assert p["effect_without_coverage"] == p["credit"] == p["drift"] == 0
    assert out["veto"] == dict(SHORT, incomplete_proposal=1, lost_negation=1)


@pytest.mark.parametrize(
    "malformed",
    [
        dict(exact="untrusted"),
        dict(exact=0),
        dict(proposal="wrong"),
        dict(proposal=False),
        dict(proposal=[]),
        dict(available=False, proposal="on"),
        dict(available=1),
        dict(lost_negation=None),
        dict(read_drift=0),
        dict(metadata="untrusted"),
        None,
    ],
)
def test_last_mask_in_reverse_has_the_same_contract(data, malformed):
    table = data[3]["orders"]["reverse"]
    last = table[next(reversed(table))]
    if malformed is not None:
        last.update(malformed)
    else:
        del last["proposal"]
    with pytest.raises(Invalid, match="^wk352s_read$"):
        lab.report(*data)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("reference", "wk352s_masks"),
        ("double", "wk352s_masks"),
        ("arm_type", "wk352s_masks"),
        ("mask_extra", "wk352s_masks"),
        ("missing_order", "wk352s_masks"),
        ("no_last", "wk352s_order"),
        ("foreign", "wk352s_order"),
        ("permute", "wk352s_order"),
        ("bad_window", "wk334s_clock"),
        ("score_missing", "wk334s_order"),
        ("other_arm", "wk334s_fields"),
    ],
)
def test_all_axes_and_receipts_are_rechecked(data, fault, reason):
    _, entries, scores, masks = data
    table = masks["orders"]["reverse"]
    key = next(reversed(table))
    if fault == "reference":
        masks["arm"] = "reference"
    elif fault == "double":
        masks["arm"] = "base_wla1"
    elif fault == "arm_type":
        masks["arm"] = False
    elif fault == "mask_extra":
        masks["label"] = "untrusted"
    elif fault == "missing_order":
        del masks["orders"]["forward"]
    elif fault == "no_last":
        del table[key]
    elif fault == "foreign":
        unclosed = next(e for e in entries if e["clip"] is None)
        table[unclosed["key"]] = table.pop(key)
    elif fault == "permute":
        first = next(iter(table))
        table[first] = table.pop(first)
    elif fault == "bad_window":
        _select(data, outcome="missing_end")[0]["outcome"] = "timely"
    elif fault == "score_missing":
        del scores["reverse"]["wla1"][key]
    else:
        scores["reverse"]["reference"][key]["hit"] = 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(*data)
