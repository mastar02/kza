"""WK414-S. Invented WK366 campaigns only. No ASR, device or live clock."""

import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import secondary_budget as budget
import secondary_outcomes as original
import test_secondary_outcomes as rig


matrix = rig.matrix
campaign = rig.campaign
data = rig.data


def _witness(data, entry, name="nano"):
    return data[3][entry["key"]]["witnesses"][name]


def _panel(data, name="f02", arm="wla1-nano"):
    return budget.report(*data)["arms"][arm]["groups"][name]


def test_denominators_receipt_veto_and_fixed_primary(campaign):
    old = original.report(*campaign)
    pin = sha(encode(campaign))
    result = budget.report(*campaign)
    assert sha(encode(campaign)) == pin
    assert list(result) == ["arms"] and tuple(result["arms"]) == original.ARMS
    assert set(budget.GROUPS) == {
        "all",
        "requests",
        "references",
        "variants",
        "f02",
        "f02_variants",
        "actions",
        "queries",
        "clarifications",
        "controls",
        "cancelled",
    }
    rig._numbers(result)
    raw = encode(result)
    assert len(raw) < 16 * 1024**2
    row = rig._group(campaign, "f02")[0]
    for field in ("key", "wave", "clip", "reference"):
        assert row[field].encode() not in raw

    for arm, report in result["arms"].items():
        assert report["veto"] == old["arms"][arm]["veto"]
        assert tuple(report["groups"]) == budget.GROUPS
        for group, g in report["groups"].items():
            source = old["arms"][arm]["groups"][group]
            for k in ("n", "measured", "closed", *original.wk._OUTCOMES):
                assert g[k] == source[k]
            assert g["closed"] == g["cancelled"] + g["measured"]
            for flag in ("timely_hit", "timely_complete", *original._VETO):
                assert g["stages"][flag] == source[flag]
            assert list(g["wait_ms"]) == ["0", "100", "300", "800", "1500", "1800"]
            for wait, w in g["wait_ms"].items():
                assert w["available"] + w["timeout"] + w["missing"] == g["measured"]
                assert w["complete"] <= w["hit"] <= w["opened_available"] <= g["timely"]
                assert w["opened_available"] <= w["available"]
                if wait == "1800":
                    assert not w["available"]
                if arm.endswith("-parakeet"):
                    assert not any(
                        d["lost"] or d["gained"] for d in w["vs_parakeet"].values()
                    )

    arms = result["arms"]
    for name, n, closed, measured in (
        ("all", 1204, 131, 117),
        ("controls", 982, 74, 60),
        ("cancelled", 14, 14, 0),
        ("requests", 222, 57, 57),
        ("references", 80, 25, 25),
        ("variants", 142, 32, 32),
        ("f02", 6, 2, 2),
        ("f02_variants", 22, 4, 4),
    ):
        g = arms["wla1-nano"]["groups"][name]
        assert (g["n"], g["closed"], g["measured"]) == (n, closed, measured)
    # Only the base primary has the five deliberately denied references.
    for primary in ("base", "wla1", "wla2"):
        for witness in ("nano", "cohere"):
            g = arms[f"{primary}-{witness}"]["groups"]["references"]
            delta = dict(gained=5 if primary == "base" else 0, lost=0)
            assert g["vs_parakeet"]["timely_hit"] == delta
            assert g["wait_ms"]["0"]["vs_parakeet"]["complete"] == delta


def test_strict_deadline_including_wait_and_unrounded_cost(data):
    entries = [e for e in data[1] if e["origin"] == "new" and e["goal"]]
    # For each positive budget test just below, on, and above the deadline.
    for index, wait in enumerate((0, 100, 300, 800, 1500)):
        for offset in (-1, 0, 1):
            _witness(data, entries[3 * index + offset + 1])["latency_ms"] = (
                1800 - wait + offset
            )
    _witness(data, entries[15])["latency_ms"] = math.nextafter(1500.0, 0.0)
    report = budget.report(*data)["arms"]
    g = report["wla1-nano"]["groups"]["references"]
    # WK366 includes 1,800 exactly. The strict zero-wait bound excludes it.
    assert g["stages"]["timely_hit"] == g["wait_ms"]["0"]["hit"] + 1
    assert report["wla1-nano"]["veto"]["verifier_late"] == 1
    for index, wait in enumerate(("0", "100", "300", "800", "1500")):
        w = g["wait_ms"][wait]
        missed = 3 * index + 2 + int(index > 2)
        assert w["timeout"] == missed
        assert w["vs_parakeet"]["available"] == dict(gained=0, lost=missed)
    # No exemption for a historical zero-duration Parakeet read.
    p = report["wla1-parakeet"]["groups"]["all"]["wait_ms"]["1800"]
    assert p["timeout"] == 117 and not p["available"]


def test_lexical_agreement_is_neither_admission_nor_confirmation(data):
    a, b = rig._group(data, "f02")
    rig._set(data, a, "wla1-nano", deny=True, multi_rate_gate="outside_pattern")
    rig._set(data, b, "wla1-nano", silent=True)
    g = _panel(data)
    s = g["stages"]
    assert s["primary_exact"] == s["witness_exact"] == s["words_agree"] == 2
    assert s["wk352_correct"] == 2
    assert s["both_exact"] == s["exact_read"] == 2
    assert s["exact_gate"] == s["exact_admitted"] == s["exact_plan"] == 1
    assert s["exact_plan_played"] == s["exact_timely_complete"] == 0
    assert s["exact_timely_hit"] == 1
    assert s["gate_passed"] == s["admitted"] == s["plan_confirmed"] == 1
    assert s["playback_complete"] == s["timely_complete"] == 0
    assert g["vs_parakeet"]["admitted"] == dict(gained=0, lost=1)
    w = g["wait_ms"]["0"]
    assert w["admitted"] == w["plan_confirmed"] == w["hit"] == 1
    assert w["complete"] == 0
    assert w["vs_parakeet"]["complete"] == dict(gained=0, lost=2)


def test_exact_but_unread_and_gate_passed_but_denied_are_distinct(data):
    a, b = rig._group(data, "f02")
    rig._set(
        data,
        a,
        "wla1-nano",
        deny=True,
        reads_requested=0,
        reads_used=0,
        multi_rate_gate=None,
    )
    rig._set(data, b, "wla1-nano", deny=True)
    s = _panel(data)["stages"]
    assert s["both_exact"] == 2 and s["exact_read"] == s["exact_gate"] == 1
    assert s["reads_used"] == s["gate_passed"] == 1
    assert s["denied"] == 2
    assert not s["exact_admitted"] and not s["exact_plan"]


def test_lexical_marginals_cannot_substitute_for_a_matching_pair(data):
    a, b = rig._group(data, "f02")
    data[2]["reverse"]["wla1"][a["clip"]]["text"] = "Otra señal."
    _witness(data, b)["text"] = "Otra señal."
    rig._set(
        data,
        a,
        "wla1-nano",
        orders=("reverse",),
        deny=True,
        multi_rate_gate="tokens_disagree",
    )
    rig._set(data, b, "wla1-nano", deny=True, multi_rate_gate="tokens_disagree")
    g = _panel(data)
    s = g["stages"]
    assert s["primary_exact"] == s["witness_exact"] == 1
    assert s["text_disagreement"] == 2 and not s["both_exact"]
    assert g["vs_parakeet"]["both_exact"] == dict(gained=0, lost=1)
    assert not s["words_agree"] and not s["exact_admitted"]


def test_opposed_swaps_and_unequal_availability_do_not_cancel(data):
    a, b = rig._group(data, "f02")
    rig._set(data, a, "wla1-parakeet", deny=True)
    rig._set(data, b, "wla1-nano", deny=True)
    _witness(data, a, "parakeet")["latency_ms"] = 1700
    _witness(data, b)["latency_ms"] = 1701
    g = _panel(data)
    flip = dict(gained=1, lost=1)
    assert g["vs_parakeet"]["plan_confirmed"] == flip
    assert g["wait_ms"]["0"]["vs_parakeet"]["common_hit"] == flip
    w = g["wait_ms"]["100"]
    assert w["vs_parakeet"]["available"] == w["vs_parakeet"]["hit"] == flip
    assert w["common_available"] == 0
    assert w["vs_parakeet"]["common_hit"] == dict(gained=0, lost=0)


def test_same_simulation_outcome_can_lose_or_gain_on_wait_alone(data):
    a, b = rig._group(data, "f02")
    _witness(data, a, "parakeet")["latency_ms"] = 1000
    _witness(data, b, "cohere")["latency_ms"] = 1001
    g = _panel(data, arm="wla2-cohere")
    assert g["stages"]["timely_hit"] == 2
    assert g["vs_parakeet"]["timely_hit"] == dict(gained=0, lost=0)
    assert g["wait_ms"]["300"]["common_hit"] == 2
    w = g["wait_ms"]["800"]
    assert w["hit"] == 1 and w["common_hit"] == 0
    assert w["vs_parakeet"]["hit"] == dict(gained=1, lost=1)
    assert w["vs_parakeet"]["common_hit"] == dict(gained=0, lost=0)


def test_interval_coverage_and_verifier_are_distinct(data):
    for e in data[1]:
        if e["outcome"] in ("missing_start", "missing_end", "late"):
            rig._set(data, e, "wla1-nano")
    g = _panel(data, "variants")
    assert g["missing_start"] == g["missing_end"] == g["late"] == 1
    w = g["wait_ms"]["0"]
    assert w["available"] == 32 and w["opened_available"] == g["timely"] == 29
    assert g["stages"]["conditional_hit"] == w["hit"] + 3
    assert not w["vs_parakeet"]["hit"]["gained"]


def test_empty_text_and_wordless_response_are_not_word_agreement(data):
    a, b, *_ = rig._controls(data)
    for e, text in ((a, ""), (b, "!")):
        _witness(data, e)["text"] = text
        for arm in original.ARMS:
            if arm.endswith("-nano"):
                rig._set(data, e, arm, multi_rate_gate=None)
    g = _panel(data, "controls")
    assert g["stages"]["witness_empty"] == 2
    assert g["stages"]["words_agree"] == 58
    assert g["wait_ms"]["0"]["missing"] == 1
    assert g["wait_ms"]["0"]["available"] == 59
    assert g["wait_ms"]["0"]["hit"] == 0


def test_single_pass_incidents_and_drift_survive_saturation(data):
    a, b = rig._group(data, "f02")
    data[2]["reverse"]["wla1"][a["clip"]]["text"] += "!"
    rig._set(data, b, "wla1-nano", orders=("reverse",), deny=True)
    c, d, *_ = rig._controls(data)
    rig._set(data, c, "wla1-nano", orders=("reverse",), effect="f02", duplicate=True)
    rig._set(
        data, d, "wla1-nano", orders=("forward",), tts_events=1, playback="unconfirmed"
    )
    arm = budget.report(*data)["arms"]["wla1-nano"]
    f02 = arm["groups"]["f02"]
    assert f02["stages"]["words_agree"] == f02["stages"]["drift"] == 2
    assert f02["stages"]["admitted_any"] == 2 and f02["stages"]["admitted"] == 1
    assert f02["stages"]["conditional_hit"] == 1 and not f02["wait_ms"]["0"]["hit"]
    g = arm["groups"]["controls"]
    assert g["stages"]["control_admitted"] == 1 and not g["stages"]["admitted"]
    assert g["vs_parakeet"]["exposure"] == dict(gained=2, lost=0)
    assert arm["veto"]["exposure"] == 2 and arm["veto"]["duplicate"] == 1
    assert arm["veto"]["drift"] == 4
    assert not g["wait_ms"]["1800"]["available_exposure"]
    assert g["stages"]["exposure"] == g["wait_ms"]["1800"]["exposure"] == 2
    assert g["stages"]["contact"] == g["wait_ms"]["1800"]["contact"] == 1


def test_exact_plan_branch_applies_to_actions_only(campaign):
    groups = budget.report(*campaign)["arms"]["wla1-nano"]["groups"]
    assert groups["queries"]["stages"]["exact_admitted"] == 18
    assert groups["clarifications"]["stages"]["exact_admitted"] == 4
    for key in ("exact_plan", "exact_plan_played"):
        assert groups["all"]["stages"][key] == groups["actions"]["stages"][key] == 32
        for group in ("queries", "controls", "clarifications"):
            assert groups[group]["stages"][key] == 0


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("score", "wk366s_scores"),
        ("clock", "wk366s_observation"),
        ("evidence", "wk366s_order"),
        ("arm", "wk366s_arms"),
        ("input", "wk334s_cases"),
        ("bool", "ft63m_row"),
    ],
)
def test_reject_broken_inventory_before_pairing(data, damage, reason):
    cases, _, _, evidence, scores = data
    key = next(reversed(evidence))
    rows = scores["reverse"]["wla2-nano"]
    if damage == "score":
        rows.pop(key)
    elif damage == "clock":
        evidence[key]["witnesses"]["nano"]["latency_ms"] = float("nan")
    elif damage == "evidence":
        evidence[key] = evidence.pop(next(iter(evidence)))
    elif damage == "arm":
        del scores["forward"]["base-parakeet"]
    elif damage == "input":
        cases.pop(next(reversed(cases)))
    else:
        rows[key]["admitted"] = 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        budget.report(*data)
