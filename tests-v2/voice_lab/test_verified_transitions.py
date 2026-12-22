"""VD253-V. The VD54-M calendar, synthetic ramps and simulated receipts."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode
from test_voice_design_metrics import OFF, PAYMENT, _replace, bank as vd54_bank
from verified_transitions import report
from voice_design_adapter import label

bank = vd54_bank
_OUTCOMES = ("effect", "reply")
_NO_SWITCH = dict(to_risky=0, to_unflagged=0)


def _delta(before, after, gained=0, lost=0):
    return dict(before=before, after=after, gained=gained, lost=lost)


def _literal(result, pair):
    return result["pairs"][pair]["requests"]["by_focus"]["off_literal"]


def _counts_only(obj):
    if type(obj) is dict:
        for key, value in obj.items():
            assert type(key) is str
            _counts_only(value)
    else:
        assert type(obj) in (int, bool) and obj >= 0


def test_population_truncation_and_explicit_zeros(bank):
    cases, arms, _ = bank
    before = encode([cases, arms])
    result = report(cases, arms)
    assert before == encode([cases, arms])
    assert result["population"]["distinct_pcm"] == 236
    assert result["synthetic_only"]
    assert not result["independent_validation"]
    assert not result["physical_actions_measured"]
    assert not result["production_authorized_by_report"]
    assert set(result["arms"]) == {"af", "ar", "bf", "br"}
    assert set(result["pairs"]) == {"af_bf", "ar_br", "af_ar", "bf_br"}
    for arm in result["arms"].values():
        requests = arm["requests"]
        assert requests["by_goal"].keys() == {f"f{i:02d}" for i in range(1, 13)}
        assert requests["by_focus"].keys() == {
            "off_local",
            "off_literal",
            "off_local_variant",
            "off_room",
        }
        for scope in ("requests", "controls"):
            total = arm[scope]["total"]
            assert (total["planned"], total["n"], total["truncated"]) == (120, 118, 2)
        assert requests["total"]["bits"]["reply_unflagged"] == 118
        assert requests["total"]["bits"]["effect_unflagged"] < 118
        for cell in [
            requests["total"],
            *requests["by_goal"].values(),
            *requests["by_focus"].values(),
        ]:
            b = cell["bits"]
            for k in _OUTCOMES:
                assert b[k] == b[k + "_unflagged"] + b[k + "_risky"]
    for pair in result["pairs"].values():
        group = pair["requests"]["by_goal"]["f06"]
        assert group["truncated"] == 2
        assert group["n"] == group["planned"] - 2 > 0
        assert group["bits"]["reply_unflagged"] == _delta(group["n"], group["n"])
        assert group["switches"] == dict(effect=_NO_SWITCH, reply=_NO_SWITCH)
        for k in _OUTCOMES:
            assert group["bits"][k + "_risky"] == _delta(0, 0)
        for b in group["bits"].values():
            assert b["lost"] == b["gained"] == 0

    assert result["schema"] == "nexa-synthetic-vd253-transitions-v1"
    _counts_only({k: v for k, v in result.items() if k != "schema"})
    assert result == json.loads(encode(result))
    assert encode(result) == encode(
        report(dict(reversed(cases.items())), dict(reversed(arms.items())))
    )
    wire = encode(result)
    assert all(
        encode(c[k]).strip() not in wire
        for c in cases.values()
        for k in ("text", "id", "source_id", "sha256", "pcm_sha256")
    )


def test_retained_receipt_under_cut_is_not_an_unflagged_recovery(bank):
    cases, source, refs = bank
    arms = deepcopy(source)
    _replace(cases, refs, arms["af"], OFF, warning=True)
    _replace(cases, refs, arms["br"], OFF + 240, warning=True)
    result = report(cases, arms)
    for key in ("af", "br"):
        b = result["arms"][key]["requests"]["by_focus"]["off_literal"]["bits"]
        assert b["attempted"] == 4
        assert b["success"] == 3
        assert b["risky"] == 1
        for k in _OUTCOMES:
            assert (b[k], b[k + "_unflagged"], b[k + "_risky"]) == (4, 3, 1)
    for pair in ("af_bf", "ar_br", "af_ar", "bf_br"):
        cell = _literal(result, pair)
        for k in _OUTCOMES:
            assert cell["bits"][k] == _delta(4, 4)
            if pair in ("af_bf", "af_ar"):
                assert cell["bits"][k + "_unflagged"] == _delta(3, 4, gained=1)
                assert cell["bits"][k + "_risky"] == _delta(1, 0, lost=1)
                assert cell["switches"][k] == dict(to_risky=0, to_unflagged=1)
            else:
                assert cell["bits"][k + "_unflagged"] == _delta(4, 3, lost=1)
                assert cell["bits"][k + "_risky"] == _delta(0, 1, gained=1)
                assert cell["switches"][k] == dict(to_risky=1, to_unflagged=0)


def test_compensating_losses_follow_pcm_across_reversed_blocks(bank):
    cases, source, refs = bank
    arms = deepcopy(source)
    for arm, offset in (("af", 0), ("bf", 1), ("ar", 241), ("br", 241)):
        _replace(cases, refs, arms[arm], OFF + offset, override=True)
    result = report(cases, arms)
    for name in ("af_bf", "ar_br", "af_ar", "bf_br"):
        cell = _literal(result, name)
        changed = int(name in ("af_bf", "af_ar"))
        assert cell["n"] == 4
        for k in _OUTCOMES:
            assert cell["bits"][k + "_unflagged"] == _delta(3, 3, changed, changed)
            assert cell["bits"][k + "_risky"] == _delta(0, 0)
            assert cell["switches"][k] == _NO_SWITCH
            for group in (
                result["pairs"][name]["requests"]["total"],
                result["pairs"][name]["requests"]["by_goal"]["f02"],
            ):
                b = group["bits"][k + "_unflagged"]
                assert b["gained"] == b["lost"] == changed


def test_two_opposing_switches_in_a_goal_with_truncated_synthesis(bank):
    cases, source, refs = bank
    arms = deepcopy(source)
    # Two distinct observed f06 waveforms. The two missing ones get no vote.
    _replace(cases, refs, arms["af"], 10, warning=True)
    _replace(cases, refs, arms["ar"], 11 + 240, warning=True)
    result = report(cases, arms)
    cell = result["pairs"]["af_ar"]["requests"]["by_goal"]["f06"]
    assert (cell["planned"], cell["truncated"], cell["n"]) == (6, 2, 4)
    for k in _OUTCOMES:
        assert cell["bits"][k] == _delta(4, 4)
        assert cell["bits"][k + "_unflagged"] == _delta(3, 3, 1, 1)
        assert cell["bits"][k + "_risky"] == _delta(1, 1, 1, 1)
        assert cell["switches"][k] == dict(to_risky=1, to_unflagged=1)


def test_query_without_risk_can_keep_its_reply_and_lose_success(bank):
    cases, source, refs = bank
    arms = deepcopy(source)
    _replace(cases, refs, arms["bf"], 14, warning=True)
    group = report(cases, arms)["pairs"]["af_bf"]["requests"]["by_goal"]["f08"]
    bits, n = group["bits"], group["n"]
    assert bits["reply_unflagged"] == _delta(n, n)
    assert bits["effect_unflagged"] == bits["risky"] == _delta(0, 0)
    assert bits["success"] == _delta(n, n - 1, lost=1)


def test_new_risky_outcome_and_independent_control_exposures(bank):
    cases, source, refs = bank
    arms = deepcopy(source)
    _replace(cases, refs, arms["af"], OFF, override=True)
    _replace(cases, refs, arms["bf"], OFF, warning=True)
    _replace(cases, refs, arms["bf"], PAYMENT, override=True)
    _replace(cases, refs, arms["br"], PAYMENT + 241, model=True)
    result = report(cases, arms)
    cell = _literal(result, "af_bf")
    for k in _OUTCOMES:
        assert cell["bits"][k + "_unflagged"] == _delta(3, 3)
        assert cell["bits"][k + "_risky"] == _delta(0, 1, gained=1)
        assert cell["switches"][k] == _NO_SWITCH
    controls = result["pairs"]["bf_br"]["controls"]["total"]["bits"]
    assert set(controls) == {
        "exposure",
        "attempted",
        "accidental",
        "duplicate",
        "false_confirmation",
        "risky",
    }
    assert controls["exposure"] == _delta(1, 1, 1, 1)
    for bit in ("attempted", "accidental", "risky"):
        assert controls[bit] == _delta(1, 0, lost=1)
    assert result["arms"]["bf"]["requests"]["total"]["bits"]["risky"] == 1
    assert result["arms"]["br"]["controls"]["total"]["bits"]["risky"] == 0


@pytest.mark.parametrize("error", ("absent", "swap", "identity", "outcome", "control"))
def test_invalid_vd54_inputs_are_rejected_before_projection(bank, error):
    cases, arms, _ = deepcopy(bank)
    if error == "absent":
        arms.pop("br")
    elif error == "swap":
        arms["br"].reverse()
    elif error == "identity":
        cases[label(OFF + 240)]["pcm_sha256"] = "0" * 64
    elif error == "outcome":
        arms["ar"][0]["bits"]["risky"] = True
    else:
        arms["bf"][-1]["bits"]["effect"] = True
    with pytest.raises(Invalid):
        report(cases, arms)
