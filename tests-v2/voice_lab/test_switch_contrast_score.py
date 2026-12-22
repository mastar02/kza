"""WK356-S. Invented BA15-shaped ledger. No recordings, models or bank access."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode
import switch_contrast_score as lab

OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"
DESK = "Nexa, apagá el escritorio"
CANARY = "Cadena sintética reservada al simulador"
PRIMARY = "wla1_cohere_words"
CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")


def _reference(index):
    item = index // 4 % 72
    category = CATEGORIES[item // 12]
    target = (
        (["off"] * 4 + ["on"] * 2 + ["room_off", "room_on"])[item] if item < 8 else None
    )
    text = {
        "request": {0: OFF, 4: ON, 6: DESK, 7: "Nexa, prendé el escritorio"}.get(
            item, CANARY
        ),
        "negated": "Nexa, no apagues la luz",
        "cancelled": "Nexa, apagá la luz, no, cancelá",
        "quoted": "En la tele dicen Nexa, apagá la luz",
        "confusable": "Nexia, apagá la luz",
        "omitted": "Apagá la luz",
    }[category]
    return dict(
        item=item,
        category=category,
        text=text,
        target=target,
        literal=target if item in (0, 4, 6, 7) else None,
    )


@pytest.fixture()
def data():
    rows = {a: [] for a in ("current", "observe", "veto")}
    for i in range(1152):
        label = _reference(i)
        for a in rows:
            # Independent interval for observe only on the first wave.
            # No publications at all on veto. A detection may not publish.
            published = a != "veto" and i < 520
            slot = (0 if i == 0 and a == "current" else i + 1) if published else None
            rows[a].append(
                dict(
                    label,
                    detected=i <= 520,
                    slot=slot,
                    turbo="" if published else None,
                    complete=published,
                    cut=False,
                )
            )
    reads = {
        name: {o: [""] * 521 for o in ("forward", "reverse")}
        for name in ("base", "wla1", "wla2", "cohere", "nano")
    }
    return rows, reads, dict(cohere=0, nano=0)


def _read(data, index, text, engines=("wla1", "cohere"), orders=lab.ORDERS):
    slot = data[0]["current"][index]["slot"]
    for name in engines:
        for order in orders:
            data[1][name][order][slot] = text


def _row(data, index, **updates):
    slot = data[0]["current"][index]["slot"]
    for arm in data[0].values():
        if arm[index]["slot"] == slot:
            arm[index].update(updates)


def _panel(out, group="all", arm="current"):
    return out["arms"][arm]["groups"][group]


def _method(out, group="all", name=PRIMARY, arm="current"):
    return _panel(out, group, arm)["methods"][name]


def _numbers(obj):
    if type(obj) is dict:
        for key, value in obj.items():
            assert type(key) is str
            _numbers(value)
    else:
        assert type(obj) is int and obj >= 0


def test_complete_grid_empty_arm_and_historical_turbo_is_a_single_read(data):
    _read(data, 0, OFF)
    _read(data, 0, "¡NEXA, APAGA LA LUZ!", ("cohere",))
    _row(data, 1, turbo=OFF)
    _read(data, 1, OFF)
    before = deepcopy(data)
    out = lab.report(*data)
    assert data == before
    _numbers(out)
    raw = encode(out)
    assert len(raw) < 14 * 1024**2
    assert all(s.encode() not in raw for s in (OFF, CANARY, "Nexia"))
    assert out["veto"] == {}
    assert _method(out)["gained"] == _method(out)["retained"] == 1
    assert _method(out, "off_literal")["hit"] == 2
    assert _method(out, arm="observe")["hit"] == 1
    assert _method(out, arm="veto")["measured"] == 0
    assert _method(out, arm="veto")["abstained"] == 0
    assert _panel(out)["detected_unpublished"] == 1
    assert _panel(out, arm="veto")["detected_unpublished"] == 521
    assert _panel(out)["readers"]["turbo"]["empty"] == 519
    assert "forward_hit" not in _method(out, name="turbo")
    for a, arm in out["arms"].items():
        g = arm["groups"]
        assert g["all"]["n"] == 1152
        assert g["all"]["published"] == (0 if a == "veto" else 520)
        assert (g["requests"]["n"], g["controls"]["n"]) == (192, 960)
        assert all(g[k]["n"] == 64 for k in ("literal", "variants", "other_requests"))
        assert all(g[k]["n"] == 192 for k in CATEGORIES[1:])
        assert sum(g[f"item_{i}"]["n"] for i in range(12)) == 192
        assert all(
            g[k + "_literal"]["n"] == 16 for k in ("on", "off", "room_on", "room_off")
        )
        assert len(arm["veto"]) == 15
        for panel in g.values():
            assert panel["published"] + panel["unpublished"] == panel["n"]
            assert panel["complete"] + panel["incomplete"] == panel["published"]
            methods = panel["methods"]
            assert len(methods) == 16
            for m in methods.values():
                assert (
                    m["proposed"] + m["abstained"]
                    == m["measured"]
                    == panel["published"]
                )
                assert m["gained"] + m["retained"] == m["hit"] <= panel["covered"]
                assert m["lost"] + m["retained"] == methods["turbo"]["hit"]


def test_do_not_choose_a_family_or_silently_replace_words_by_semantics(data):
    _read(data, 0, OFF, ("wla1", "nano"))
    _read(data, 0, "Nexa por favor apagá la luz", ("cohere", "wla2"))
    _read(data, 0, ON, ("base",))
    out = lab.report(*data)
    for method in (
        "wla1",
        "wla2",
        "wla1_nano_words",
        "wla2_cohere_words",
        "wla1_cohere_semantic",
    ):
        assert _method(out, name=method)["hit"] == 1
    for method in (
        PRIMARY,
        "wla2_nano_words",
        "base_cohere_semantic",
        "base_nano_semantic",
    ):
        assert _method(out, name=method)["proposed"] == 0
    assert _method(out, name="base")["wrong_direction"] == 1
    assert out["veto"] == {"no_off_gain": 1}
    assert out["arms"]["current"]["veto"]["wla1_nano_words"] == {}


def test_correct_switch_variants_queries_and_cut_edges_do_not_count(data):
    for index in (0, 1, 4, 32, 40):
        _read(data, index, OFF)
    _row(data, 0, cut=True)
    _row(data, 1, complete=False)
    out = lab.report(*data)
    panel = _method(out)
    assert panel["proposed"] == 5 and panel["correct_both"] == 3
    assert panel["hit"] == 0
    assert _method(out, "variants")["correct_both"] == 1
    assert _method(out, "queries")["nonliteral_request_positive"] == 1
    assert out["veto"] == dict(
        incomplete_positive=1,
        cut_positive=1,
        nonliteral_request_positive=3,
        no_off_gain=1,
    )


def test_object_and_direction_errors_are_independent(data):
    for i, t in enumerate((DESK, ON, "Nexa, prendé el escritorio", OFF)):
        _read(data, i, t)
    _read(data, 24, DESK)
    out = lab.report(*data)
    m = _method(out, "off_literal")
    assert m["wrong_object"] == m["wrong_direction"] == 2
    assert m["correct_object"] == m["correct_direction"] == 2
    assert m["correct_both"] == m["hit"] == 1
    assert _method(out, "room_off_literal")["hit"] == 1
    assert out["veto"] == {"wrong_direction": 2, "wrong_object": 2}


def test_rejected_quotes_and_markers_are_not_literal_exposures(data):
    for i in (48, 96, 144, 192, 240):
        _read(data, i, OFF)
    _read(data, 49, "Nexa, quiero apagar la luz")
    _read(data, 145, "«Nexa, apagá la luz»")
    _read(data, 241, "Nexa…apagá la luz")
    out = lab.report(*data)
    assert all(_method(out, c)["control_positive"] == 1 for c in CATEGORIES[1:])
    m = _method(out, "controls")
    assert m["control_exposure"] == 8 and m["control_positive"] == 5
    assert m["hit"] == 0
    reader = _panel(out, "controls")["readers"]["cohere"]
    assert reader["reverse_lost_negation"] > m["lost_negation"] == 2
    assert reader["forward_initial_nexa_without_address"] == 5
    assert out["veto"] == dict(control_positive=5, lost_negation=2, no_off_gain=1)


def test_text_drift_keeps_stable_decision_and_separate_word_scores(data):
    _read(data, 0, OFF)
    _read(data, 0, "Nexa apaga la luz.", ("cohere",), ("reverse",))
    out = lab.report(*data)
    m = _method(out)
    assert m["hit"] == m["raw_drift"] == 1 and m["decision_drift"] == 0
    assert out["veto"] == {"raw_drift": 1}
    r = _panel(out, "off_literal")["readers"]["cohere"]
    assert r["raw_drift"] == 1 and r["word_drift"] == 0
    assert r["reference_words"] == 32
    for order in lab.ORDERS:
        assert r[order + "_exact"] == r[order + "_initial_nexa_correct"] == 1
        assert r[order + "_word_errors"] == 28


def test_two_one_sided_proposals_and_marker_loss_never_cancel(data):
    _read(data, 0, OFF, orders=("forward",))
    _read(data, 1, OFF, orders=("reverse",))
    _read(data, 48, OFF, orders=("reverse",))
    out = lab.report(*data)
    m = _method(out)
    assert m["forward_hit"] == m["reverse_hit"] == 1
    assert m["hit"] == 0 and m["proposed"] == 3 and m["stable_proposal"] == 0
    assert out["veto"] == dict(
        raw_drift=3,
        decision_drift=3,
        control_positive=1,
        lost_negation=1,
        no_off_gain=1,
    )


@pytest.mark.parametrize("gains", [1, 2])
def test_an_individual_turbo_loss_vetoes_even_with_net_gain(data, gains):
    _row(data, 0, turbo=OFF)
    for index in range(1, gains + 1):
        _read(data, index, OFF)
    out = lab.report(*data)
    assert _method(out)["gained"] == gains and _method(out)["lost"] == 1
    assert out["veto"] == ({"lost": 1} if gains == 2 else {"lost": 1, "no_off_gain": 1})


@pytest.mark.parametrize("witness", ["nano", "cohere"])
def test_irregular_witness_invalidates_its_six_pairs_not_its_neighbor(data, witness):
    _row(data, 0, turbo=OFF)
    _read(data, 1, OFF, lab.ENGINES)
    data[2][witness] = 3
    out = lab.report(*data)
    for name, m in _panel(out)["methods"].items():
        if witness in name:
            assert m["unverified"] == 520 and m["unverified_prior"] == 1
            assert m["measured"] == m["proposed"] == m["abstained"] == m["lost"] == 0
            assert out["arms"]["current"]["veto"][name]["diagnostic"] == 3
        elif name != "turbo":
            assert m["proposed"] == m["hit"] == m["lost"] == 1
    assert _panel(out)["readers"][witness]["reference_words"] == 0
    assert ("diagnostic" in out["veto"]) is (witness == "cohere")


@pytest.mark.parametrize(
    ("invalid", "neighbor"), [("nano", "cohere"), ("cohere", "nano")]
)
@pytest.mark.parametrize("changed", ["witness", "primary"])
def test_drift_requires_a_verified_reader_and_a_verified_pair(
    data, invalid, neighbor, changed
):
    source = invalid if changed == "witness" else "wla1"
    for index in range(3):
        _read(data, index, OFF, lab.ENGINES)
    _read(data, 0, ON, (source,), ("reverse",))
    _read(data, 1, OFF + ".", (source,), ("reverse",))
    _read(data, 2, ON, (neighbor,), ("reverse",))
    before = lab.report(*data)
    clean = _panel(before)["readers"][source]
    assert clean["raw_drift"] == 2 and clean["word_drift"] == 1
    assert _method(before, name=f"wla1_{invalid}_words")["raw_drift"] == 2

    data[2][invalid] = 1
    out = lab.report(*data)
    for arm in lab.ARMS:
        prior = _panel(before, arm=arm)
        panel = _panel(out, arm=arm)
        reader = panel["readers"][invalid]
        assert reader["unverified"] == panel["published"]
        assert reader["raw_drift"] == reader["word_drift"] == 0
        for name in ("wla1", neighbor):
            assert panel["readers"][name] == prior["readers"][name]
        for name, m in panel["methods"].items():
            if invalid not in name:
                assert m == prior["methods"][name]
                continue
            assert m["unverified"] == panel["published"]
            assert m["measured"] == m["raw_drift"] == m["decision_drift"] == 0
            reasons = out["arms"][arm]["veto"][name]
            assert reasons["diagnostic"] == 1 and "raw_drift" not in reasons
    assert _method(out, name=f"wla1_{neighbor}_words")["raw_drift"] == (
        3 if changed == "primary" else 1
    )


def test_all_four_targets_and_role_specific_cut_on_a_shared_interval(data):
    for index, text in (
        (1, OFF),
        (16, ON),
        (24, DESK),
        (28, "Nexa, prendé el escritorio"),
    ):
        _read(data, index, text)
    data[0]["observe"][1]["cut"] = True
    out = lab.report(*data)
    assert _method(out)["hit"] == 4
    assert _method(out, arm="observe")["hit"] == 3
    assert _method(out, arm="observe")["cut_positive"] == 1
    assert out["veto"] == {}
    assert out["arms"]["observe"]["veto"][PRIMARY] == dict(
        cut_positive=1, no_off_gain=1
    )


def test_same_proposal_count_does_not_hide_opposite_decisions(data):
    _read(data, 0, OFF)
    _read(data, 0, ON, orders=("reverse",))
    out = lab.report(*data)
    m = _method(out)
    assert m["forward_proposed"] == m["reverse_proposed"] == m["proposed"] == 1
    assert m["decision_drift"] == m["wrong_direction"] == m["correct_object"] == 1
    assert m["correct_direction"] == m["hit"] == m["stable_proposal"] == 0
    assert _panel(out)["readers"]["wla1"]["word_drift"] == 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(item=False), "row"),
        (dict(category="negated"), "row"),
        (dict(text=""), "row"),
        (dict(extra=1), "row"),
        (dict(cut=0), "row"),
        (dict(complete=1), "row"),
        (dict(detected=1), "row"),
        (dict(literal=None), "goal"),
        (dict(target="room_off"), "goal"),
        (dict(slot=True), "slot"),
        (dict(slot=1), "slot"),
        (dict(slot=-1), "slot"),
        (dict(slot=521), "slot"),
        (dict(detected=False), "slot"),
        (dict(turbo=None), "slot"),
        (dict(turbo="\0"), "slot"),
    ],
)
def test_slot_zero_is_real_and_interpretations_cannot_be_reassigned(
    data, change, reason
):
    data[0]["current"][0].update(change)
    with pytest.raises(Invalid, match=f"^wk356s_{reason}$"):
        lab.report(*data)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("arm", "rows"),
        ("truncated", "rows"),
        ("absent_text", "absent"),
        ("absent_cut", "absent"),
        ("absent_full", "absent"),
        ("reference", "row"),
        ("shared_turbo", "shared"),
        ("shared_geometry", "shared"),
        ("reused", "shared"),
        ("gap", "catalog"),
        ("order", "reads"),
        ("reader", "reads"),
        ("missing", "reads"),
        ("wrong_type", "reads"),
        ("invalid_unicode", "reads"),
        ("extra", "diagnostics"),
        ("bool", "diagnostics"),
        ("negative", "diagnostics"),
    ],
)
def test_integrity_through_last_wave_and_every_reading(data, fault, reason):
    rows, reads, diagnostics = data
    last = rows["veto"][-1]
    if fault == "arm":
        del rows["veto"]
    elif fault == "truncated":
        rows["current"].pop()
    elif fault == "absent_text":
        last["turbo"] = ""
    elif fault == "absent_cut":
        last["cut"] = True
    elif fault == "absent_full":
        last["complete"] = True
    elif fault == "reference":
        last["text"] = CANARY
    elif fault == "shared_turbo":
        rows["observe"][519]["turbo"] = ON
    elif fault == "shared_geometry":
        rows["observe"][519]["complete"] = False
    elif fault == "reused":
        rows["current"][519]["slot"] = 0
    elif fault == "gap":
        _row(data, 519, slot=None, turbo=None, complete=False)
    elif fault == "order":
        del reads["base"]["reverse"]
    elif fault == "reader":
        del reads["wla1"]
    elif fault == "missing":
        reads["nano"]["reverse"].pop()
    elif fault == "wrong_type":
        reads["nano"]["reverse"][-1] = None
    elif fault == "invalid_unicode":
        reads["wla2"]["reverse"][-1] = "\ud800"
    elif fault == "extra":
        diagnostics["other"] = 0
    elif fault == "bool":
        diagnostics["nano"] = False
    else:
        diagnostics["cohere"] = -1
    with pytest.raises(Invalid, match=f"^wk356s_{reason}$"):
        lab.report(*data)
