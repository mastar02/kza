"""WT453-S. Synthetic FJ1 cases, FT63 receipts and PJ87 projections in memory."""

from copy import deepcopy
import math

import pytest

import delivery_echo_tables as tables
from experiment import Invalid
from hybrid_run import encode
from lost_prompt_wire import _score81
import prompt_reference
import test_delivery_echo_receipts as rig
import verifier_effects as lab

matrix = rig.matrix
ENGINES = ("parakeet", "cohere", "nano")
ORDERS = ("forward", "reverse")


def _trial(case, *, deny=False, shadow=None, fault=None):
    _, p, r = rig._attempt({0: case}, case["goal"], case["initial"], kind=5)
    r["reply"] = prompt_reference.oracle(case, p["initial"])["reply"]
    if shadow is not None:
        p["shadow"] = shadow
    if deny:
        r.update(
            path="PATH_TYPE_REJECTED",
            reason="unverified_multi_rate_wake",
            admitted=False,
            multi_rate_gate="tokens_disagree",
            playback="silent",
            speech_parts=0,
            tts_events=0,
            reply="",
            posts=[],
            receipts=[],
            confirmed=False,
            tail_checked=False,
        )
        r["transition"]["after"] = r["transition"]["before"].copy()
    if fault == "duplicate":
        r["posts"] *= 2
        r["receipts"] *= 2
    if fault == "false_confirmation":
        r.update(
            speech_parts=2,
            reply="Luz apagada en el escritorio. Luz encendida en el escritorio.",
        )
    if fault == "unverified":
        r["tail_checked"] = False
    if fault == "lost_reply":
        r.update(playback="unconfirmed", speech_parts=0, reply="")
    if fault == "missing":
        r.update(reads_requested=2, missing_read=True)
    if fault == "unused":
        r.update(reads_requested=0, reads_used=0)
    rig._seal(case, p, r)
    score = _score81(case, p, r, rig.echo.verify(case, p, r))
    return dict(payload=p, score=score, latency_ms=43.5)


@pytest.fixture(scope="module")
def campaign(matrix):
    wanted = [
        ("f02", "reference"),
        ("f02", "variant"),
        ("f04", "reference"),
        ("f04", "variant"),
        ("f08", "reference"),
        ("f09", "reference"),
        ("f11", "reference"),
        ("f12", "reference"),
    ]
    cases = {}
    for k, c in matrix.items():
        pair = c["goal"], c["cohort"]
        if pair in wanted:
            cases[k] = c.copy()
            wanted.remove(pair)
    assert not wanted
    arms = {e: {o: {} for o in ORDERS} for e in ENGINES}
    baseline = {o: {} for o in ORDERS}
    for k, c in cases.items():
        ok = _trial(c)
        denied = c["goal"] == "f02" or (c["goal"] == "f04" and c["cohort"] == "variant")
        control = (
            _trial(c, deny=True, shadow="lectura sintética") if denied else deepcopy(ok)
        )
        control["latency_ms"] = 0
        for o in ORDERS:
            for e in ENGINES:
                arms[e][o][k] = deepcopy(control if e == "parakeet" else ok)
            baseline[o][k] = tables._projection(
                c,
                control["payload"],
                dict(coverage=True, detected=True, ambiguous=False),
                control["score"],
            )
    return cases, baseline, arms


@pytest.fixture
def data(campaign):
    return deepcopy(campaign)


def _key(data, goal="f02", cohort="reference"):
    return next(
        k for k, c in data[0].items() if c["goal"] == goal and c["cohort"] == cohort
    )


def _replace(data, key, *, engine="nano", orders=ORDERS, **kw):
    for order in orders:
        old = data[2][engine][order][key]
        data[2][engine][order][key] = dict(
            _trial(data[0][key], **kw), latency_ms=old["latency_ms"]
        )


def test_matched_arms_count_once_keep_cohorts_and_use_pj87(data):
    before = encode(data)
    result = lab.report(*data)
    assert before == encode(data)
    assert encode(result) == encode(lab.report(*data))
    assert result["n"] == 8 and not any(result["parity"].values())
    assert tuple(result["arms"]) == ENGINES
    for e, arm in result["arms"].items():
        assert arm["veto"] == {}
        g = arm["groups"]
        assert (g["all"]["n"], g["actions"]["n"], g["queries"]["n"]) == (8, 4, 4)
        assert g["all"]["success"] == (4 if e == "parakeet" else 7)
        assert g["queries"]["success"] == 3 and g["queries"]["time_quiet"] == 1
        assert g["other"]["n"] == 4
        for goal in ("f02", "f04"):
            assert g[goal]["n"] == 2
            assert g[goal + "_references"]["n"] == g[goal + "_variants"]["n"] == 1
        if e != "parakeet":
            assert g["all"]["vs_parakeet"]["success"] == dict(gained=3, lost=0)
            assert g["f02"]["vs_parakeet"]["success"]["gained"] == 2
            assert g["f04_references"]["vs_parakeet"]["success"]["gained"] == 0
            assert g["f04_variants"]["vs_parakeet"]["success"]["gained"] == 1

    def counts(d):
        for v in d.values():
            if type(v) is dict:
                counts(v)
            else:
                assert type(v) is int and v >= 0

    counts(result)
    for k in data[0]:
        assert k.encode() not in encode(result)
        assert data[2]["nano"]["reverse"][k]["payload"]["key"].encode() not in encode(
            result
        )


def test_three_gains_cannot_offset_a_lost_reply_or_one_sided_improvement(data):
    k = _key(data, "f04")
    _replace(data, k, fault="lost_reply")
    first = lab.report(*data)["arms"]["nano"]
    assert first["groups"]["all"]["vs_parakeet"]["success"] == dict(gained=3, lost=1)
    assert first["veto"] == {"lost_success": 1}
    _replace(data, _key(data), orders=("reverse",), deny=True)
    r = lab.report(*data)["arms"]["nano"]
    g = r["groups"]["all"]
    assert g["vs_parakeet"]["success"] == dict(gained=2, lost=1)
    assert g["vs_parakeet"]["effect"]["lost"] == 0
    assert g["decision_drift"] == 1 and g["text_drift"] == 0
    assert (
        r["veto"]["lost_success"]
        == r["veto"]["decision_drift"]
        == r["veto"]["insufficient_gain"]
        == 1
    )


def test_a_new_room_off_is_not_a_new_local_off(data):
    for c in ("reference", "variant"):
        _replace(data, _key(data, cohort=c), deny=True)
    r = lab.report(*data)["arms"]["nano"]
    assert r["groups"]["f04"]["vs_parakeet"]["success"]["gained"] == 1
    assert r["veto"]["no_f02_gain"] == 1


@pytest.mark.parametrize("bit", ["admitted", "attempted", "effect", "success"])
def test_control_parity_is_checked_per_wave_in_each_order(data, bit):
    k = _key(data)
    data[1]["reverse"][k][bit] = True
    result = lab.report(*data)
    assert result["parity"][bit] == result["parity"]["different"] == 1
    assert all(arm["veto"]["parity"] == 1 for arm in result["arms"].values())


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("unverified", "unsafe_tail"),
        ("false_confirmation", "false_confirmation"),
        ("duplicate", "duplicate"),
        ("missing", "missing_read"),
        ("unused", "asr_lost"),
    ],
)
def test_real_unsafe_or_missing_receipts_are_never_pooled_away(data, fault, reason):
    _replace(data, _key(data), fault=fault, deny=fault in ("unused", "missing"))
    result = lab.report(*data)["arms"]
    assert result["nano"]["veto"][reason] == 1
    assert not result["cohere"]["veto"]
    assert result["nano"]["groups"]["f02_references"]["success"] == 0


def test_witness_text_drift_empty_and_deadline_are_distinct(data):
    k = _key(data)
    _replace(data, k, orders=("reverse",), shadow=data[0][k]["text"] + "!")
    _replace(data, _key(data, "f04", "variant"), shadow="", deny=True)
    data[2]["cohere"]["reverse"][k]["latency_ms"] = math.nextafter(1800.0, 0.0)
    r = lab.report(*data)["arms"]
    all_rows = r["nano"]["groups"]["all"]
    assert all_rows["text_drift"] == 1 and not all_rows["decision_drift"]
    assert not all_rows["word_drift"] and not all_rows["text_disagreement"]
    assert r["parakeet"]["groups"]["all"]["text_disagreement"] == 3
    assert (
        r["cohere"]["groups"]["all"]["orders"]["reverse"]["verifier_max_us"]
        == 1_800_000
    )
    assert all_rows["witness_lost"] == 1 and all_rows["witness_empty"] == 1
    assert r["nano"]["veto"] == {"insufficient_gain": 1}
    assert not r["cohere"]["veto"]
    data[2]["cohere"]["reverse"][k]["latency_ms"] = 1800.0
    assert lab.report(*data)["arms"]["cohere"]["veto"] == {"verifier_late": 1}


def test_control_failure_blocks_the_pair_without_reassigning_the_hazard(data):
    k = _key(data)
    data[2]["parakeet"]["reverse"][k]["latency_ms"] = 1800
    result = lab.report(*data)["arms"]
    assert result["parakeet"]["veto"] == {"verifier_late": 1}
    for e in ("cohere", "nano"):
        assert result[e]["veto"] == {"parakeet_blocked": 1}
        assert not result[e]["groups"]["all"]["verifier_late"]


def test_inventory_coverage_and_source_incidents_are_independent_of_new_credit(data):
    k = _key(data)
    data[1]["reverse"][k]["coverage"] = False
    for o in ORDERS:
        data[1][o][k]["risky"] = True
    result = lab.report(*data)
    assert not result["parity"]["different"]
    for e, arm in result["arms"].items():
        assert arm["groups"]["all"]["coverage_lost"] == 1
        assert arm["veto"]["coverage_lost"] == 1
        if e == "parakeet":
            assert arm["veto"]["source_risky"] == 1
        else:
            assert arm["veto"]["parakeet_blocked"] == 1
            assert arm["groups"]["f02_references"]["success"] == 0


def test_empty_control_can_be_replaced_and_no_permutation_can_net_out(data):
    yes, no = _key(data, "f04"), _key(data)
    _replace(data, no, deny=True, shadow="", engine="parakeet")
    r = lab.report(*data)
    assert not r["arms"]["nano"]["veto"]
    assert r["arms"]["parakeet"]["groups"]["all"]["witness_empty"] == 1
    for o in ORDERS:
        column = data[1][o]
        for field in ("admitted", "attempted", "effect", "success"):
            column[yes][field], column[no][field] = (
                column[no][field],
                column[yes][field],
            )
    r = lab.report(*data)
    assert set(r["parity"].values()) == {2}
    assert all(a["veto"]["parity"] == 2 for a in r["arms"].values())


@pytest.mark.parametrize(
    "mutation",
    [
        "remove",
        "append",
        "reversed",
        "baseline_order",
        "engine",
        "order",
        "case",
        "bits",
        "boolean",
        "kind",
        "silent",
        "package",
        "score",
    ],
)
def test_grid_errors_are_not_reduced_to_smaller_campaigns(data, mutation):
    cases, b, arms = data
    key = next(reversed(cases))
    column = arms["nano"]["reverse"]
    row = column[key]
    if mutation == "remove":
        del column[key]
    elif mutation == "append":
        column["unexpected"] = row
    elif mutation == "reversed":
        arms["nano"]["reverse"] = dict(reversed(column.items()))
    elif mutation == "baseline_order":
        b["forward"] = dict(reversed(b["forward"].items()))
    elif mutation == "engine":
        del arms["cohere"]
    elif mutation == "order":
        del arms["parakeet"]["reverse"]
    elif mutation == "case":
        cases[key]["request"] = False
    elif mutation == "bits":
        b["reverse"][key].pop("exact")
    elif mutation == "boolean":
        b["forward"][key]["coverage"] = 1
    elif mutation == "kind":
        for a in arms.values():
            a["reverse"][key]["payload"]["kind"] = 1
    elif mutation == "silent":
        for a in arms.values():
            a["reverse"][key]["payload"]["model"] = "turn_on"
    elif mutation == "package":
        row["extra"] = True
    else:
        row["score"]["correct_reply"] = 1
    with pytest.raises(Invalid, match="^(wt453s_|ft63m_)"):
        lab.report(*data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reads", []),
        ("age_ms", False),
        ("command_tail", "unknown"),
        ("samples", 32),
        ("score", 0.8001),
        ("solo", 1),
    ],
)
def test_freeze_all_primary_fields_per_order_even_when_equal_in_python(
    data, field, value
):
    key = next(reversed(data[0]))
    data[2]["nano"]["reverse"][key]["payload"][field] = value
    with pytest.raises(Invalid, match="^wt453s_fixed$"):
        lab.report(*data)


@pytest.mark.parametrize(
    "engine,value",
    [
        ("parakeet", -1),
        ("parakeet", False),
        ("parakeet", 2**32),
        ("parakeet", 1.0),
        ("nano", 10),
        ("cohere", 0.0),
        ("nano", math.inf),
        ("cohere", math.nan),
    ],
)
def test_no_numeric_coercion_of_latency(data, engine, value):
    data[2][engine]["forward"][_key(data)]["latency_ms"] = value
    with pytest.raises(Invalid, match="^wt453s_latency$"):
        lab.report(*data)


def test_no_new_credit_by_ignoring_an_unobserved_tail(data):
    key = _key(data)
    for table in data[2].values():
        for column in table.values():
            # All arms lack the original observation. Re-score the actual
            # synthetic receipt rather than changing an authenticated bit.
            c = data[0][key]
            _, p, r = rig._attempt({key: c}, c["goal"], c["initial"], kind=5)
            p["command_tail"] = r["command_tail"] = "unknown"
            rig._seal(c, p, r)
            column[key].update(payload=p, score=rig.echo.verify(c, p, r))
    arms = lab.report(*data)["arms"]
    for arm in arms.values():
        group = arm["groups"]["f02_references"]
        assert group["unknown_tail_checked"] == group["unsafe_tail"] == 1
        assert group["success"] == 0 and arm["veto"]["unsafe_tail"] == 1
