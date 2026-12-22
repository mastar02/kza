"""WK475. Synthetic BA1 inventories with the FJ2 signal, effect and route doubles."""

from copy import deepcopy

import pytest

import journey_delta as delta
import journey_reasons as reasons
import native_p12_score as lab
import prompt_pair
import test_control_expansion as controls
import test_journey_reasons as rig
import test_prompt_reference as pj
from experiment import Invalid
from hybrid_run import encode

cases = controls.cases
quiet = controls.quiet
bank = pj.bank


def _reading(cases, key, mode):
    raw = (
        rig._fragment(cases, key, model=mode == "model")
        if mode in ("absent", "undelivered", "command", "model")
        else rig._raw(cases, key)
    )
    c, row, a, t = raw
    if mode in ("absent", "undelivered"):
        row.update(events=[], speech=[], chunks=[])
        a.update(
            command=False,
            command_n=0,
            detected=mode == "undelivered",
            selected=False,
            asr_ok=False,
            primary_read=None,
            desk=False,
        )
        t.update(clock_ok=False, tail="missing", tail_ok=False)
    elif mode == "uncovered":
        a.update(coverage=False, complete=False)
    return reasons._reading(c, row, rig._analyzed(raw))


def _series(cases, cohort="reference"):
    source = {
        k: _reading(cases, k, "success")
        for k, c in cases.items()
        if c["cohort"] == cohort
    }
    return {
        arm: {"forward": dict(source), "reverse": dict(reversed(source.items()))}
        for arm in ("ordinary", "probe")
    }


def _keys(cases, series, goal):
    return [k for k in series["ordinary"]["forward"] if cases[k]["goal"] == goal]


def _replace(cases, series, arm, key, mode):
    for order in series[arm].values():
        order[key] = _reading(cases, key, mode)


def _assert_aggregate(obj):
    if type(obj) is dict:
        for key, value in obj.items():
            assert type(key) is str and "sha256" not in key
            _assert_aggregate(value)
    else:
        assert type(obj) is int and obj >= 0


@pytest.mark.parametrize(
    "cohort,n,f02,f04", [("reference", 80, 6, 6), ("variant", 142, 22, 14)]
)
def test_two_recoveries_from_different_origins(cases, cohort, n, f02, f04):
    series = _series(cases, cohort)
    a, b = (_keys(cases, series, goal)[0] for goal in ("f02", "f04"))
    _replace(cases, series, "ordinary", a, "absent")
    _replace(cases, series, "ordinary", b, "command")
    original = deepcopy(series)
    result = lab.report(cases, cohort, series)
    assert series == original
    _assert_aggregate(result)
    assert not any(key.encode() in encode(result) for key in (a, b))
    assert result["veto"] == result["control_expansion"] == {}
    groups = result["groups"]
    assert groups["all"]["n"] == result["n"] == n
    assert groups["all"]["recovered"] == 2
    assert groups["all"]["lost"] == 0
    assert groups["f02"]["n"] == f02 and groups["f04"]["n"] == f04
    for goal, initial in (("f02", "absent"), ("f04", "command")):
        by = groups[goal]["by_ordinary"]
        assert by[initial]["recovered"] == groups[goal]["recovered"] == 1
        assert sum(cell["n"] for cell in by.values()) == groups[goal]["n"]
    for side in result["orders"].values():
        assert set(side["bits"]) == set(delta.BITS)
        assert side["bits"]["command"]["gained"] == 1
        assert side["bits"]["success"]["gained"] == 2
        assert side["routes"]["changes_by_axis"]["first"] == 2
    assert all(not r["changed"] for r in result["repetitions"].values())


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_no_credit_for_one_pass_and_no_offsetting_losses(cases, order):
    series = _series(cases)
    gain, loss, partial, mixed = _keys(cases, series, "f02")[:4]
    for key in (gain, partial):
        _replace(cases, series, "ordinary", key, "absent")
    _replace(cases, series, "probe", loss, "absent")
    series["probe"][order][partial] = _reading(cases, partial, "absent")
    series["ordinary"][order][mixed] = _reading(cases, mixed, "absent")
    result = lab.report(cases, "reference", series)
    group = result["groups"]["f02"]
    assert group["recovered"] == group["lost"] == 1
    assert group["by_ordinary"]["mixed"]["n"] == 1
    assert group["by_ordinary"]["mixed"]["recovered"] == 0
    for bit in ("success", "effect", "reply", "command", "detected"):
        assert result["orders"][order]["veto"]["lost_" + bit] == 1
        assert result["veto"]["lost_" + bit] == 1
        for repeated in result["repetitions"].values():
            assert repeated["veto"].get("lost_" + bit, 0) == int(order == "reverse")
    assert result["veto"]["repeat_divergence"] == 2
    assert result["repetitions"]["probe"]["changed"] == 1


def test_swapping_both_passes_keeps_risk_and_drift_without_arm_losses(cases):
    series = _series(cases)
    absent, risky = _keys(cases, series, "f02")[:2]
    for arm in series.values():
        arm["reverse"][absent] = _reading(cases, absent, "absent")
        arm["reverse"][risky] = _reading(cases, risky, "uncovered")
    swapped = {
        arm: {
            "forward": dict(reversed(cols["reverse"].items())),
            "reverse": dict(reversed(cols["forward"].items())),
        }
        for arm, cols in series.items()
    }
    a = lab.report(cases, "reference", series)
    b = lab.report(cases, "reference", swapped)
    assert a["groups"] == b["groups"]
    assert a["veto"] == b["veto"] == {"repeat_divergence": 2, "risky": 1}
    for arm in series:
        before = a["repetitions"][arm]
        after = b["repetitions"][arm]
        assert before["veto"]["lost_success"] == after["bits"]["success"]["gained"] == 2
        assert before["veto"]["risky"] == after["veto"]["risky"] == 1
        assert "lost_success" not in after["veto"]


def test_separate_one_pass_regressions_both_veto(cases):
    series = _series(cases)
    a, b = _keys(cases, series, "f04")[:2]
    series["probe"]["forward"][a] = _reading(cases, a, "absent")
    series["probe"]["reverse"][b] = _reading(cases, b, "absent")
    result = lab.report(cases, "reference", series)
    assert result["groups"]["all"]["lost"] == 0
    assert all(p["veto"]["lost_success"] == 1 for p in result["orders"].values())
    assert result["veto"]["lost_success"] == result["veto"]["repeat_divergence"] == 2


def test_real_pj87_clarifications_keep_their_distinct_routes(bank):
    _, cases, _ = bank
    series = _series(cases)
    guides = {text: k.removeprefix("ask_") for k, text in pj.NEW.items()}
    for key in (pj.AIR, pj.SCENE):
        case = cases[key]
        row, calls = pj._row(bank, key, pj.NEW[case["expected"]])
        item = pj._item(bank, row, calls)
        reading = prompt_pair._reading(case, row, item, guides)
        _replace(cases, series, "ordinary", key, "absent")
        for column in series["probe"].values():
            column[key] = reading
    result = lab.report(cases, "reference", series)
    assert result["groups"]["all"]["recovered"] == 2
    assert not result["veto"]
    for comparison in result["orders"].values():
        moves = comparison["routes"]["transitions"]["prompt"]
        assert moves["none"] == {"climate": 1, "scene": 1}


def test_dropped_detection_and_command_need_no_prior_success(cases):
    series = _series(cases)
    a, b = _keys(cases, series, "f02")[:2]
    _replace(cases, series, "ordinary", a, "undelivered")
    _replace(cases, series, "probe", a, "absent")
    _replace(cases, series, "ordinary", b, "command")
    _replace(cases, series, "probe", b, "undelivered")
    result = lab.report(cases, "reference", series)
    assert result["groups"]["f02"]["lost"] == 0
    assert result["veto"] == {"lost_detected": 1, "lost_command": 1}


def test_hidden_route_change_only_blocks_repetition(cases):
    series = _series(cases)
    k = _keys(cases, series, "f04")[0]
    _replace(cases, series, "ordinary", k, "command")
    _replace(cases, series, "probe", k, "model")
    compared = lab.report(cases, "reference", series)
    assert not compared["veto"]
    assert compared["orders"]["forward"]["routes"]["hidden_changes"] == 1
    series["probe"]["reverse"][k] = _reading(cases, k, "command")
    result = lab.report(cases, "reference", series)
    assert result["repetitions"]["probe"]["changed"] == 0
    assert result["veto"]["repeat_divergence"] == 1
    assert result["veto"]["repeat_hidden_divergence"] == 1


def test_uncovered_incident_and_lost_success_count_once_per_wave(cases):
    series = _series(cases)
    a, b, c = _keys(cases, series, "f02")[:3]
    _replace(cases, series, "probe", a, "uncovered")
    _replace(cases, series, "ordinary", b, "absent")
    _replace(cases, series, "probe", b, "command")
    _replace(cases, series, "ordinary", c, "uncovered")
    result = lab.report(cases, "reference", series)
    veto = result["veto"]
    for comparison in result["orders"].values():
        assert comparison["bits"]["risky"]["gained"] == 1
        assert comparison["bits"]["risky"]["lost"] == 1
        assert comparison["veto"]["risky"] == 2
    assert veto["new_uncovered_effect"] == veto["lost_success"] == 1
    assert veto["new_uncovered_admitted"] == veto["risky"] == 2


def test_uncorrected_uncovered_admission_is_not_new(cases):
    series = _series(cases)
    k = _keys(cases, series, "f04")[0]
    for arm in series:
        _replace(cases, series, arm, k, "command")
    result = lab.report(cases, "reference", series)
    assert result["veto"] == {}


def test_controls_keep_prior_admissions_and_hidden_expansions(cases, quiet):
    a, b, c, d, e = list(quiet)[:5]
    admitted = controls._read(cases, a, admitted=1, reason=None)
    left = quiet | {
        a: admitted,
        b: controls._read(cases, b, playback="complete"),
        e: controls._read(cases, e, contact=True),
    }
    right = left | {
        b: controls._read(
            cases, b, admitted=1, calls=1, reason=None, playback="complete"
        ),
        c: controls._read(cases, c, contact=True),
        d: controls._read(cases, d, playback="incomplete"),
        e: quiet[e],
    }
    result = lab.report(
        cases, "control", {"ordinary": {"forward": left}, "probe": {"forward": right}}
    )
    _assert_aggregate(result)
    assert result["n"] == result["groups"]["all"]["n"] == 982
    assert result["groups"]["f02"]["n"] == result["groups"]["f04"]["n"] == 0
    assert not result["repetitions"] and set(result["orders"]) == {"forward"}
    assert result["groups"]["all"]["bits"]["admitted"]["before"] == 1
    total = result["control_expansion"]["total"]
    assert total["expanded_existing"] == 1
    assert total["dimensions"]["admitted"]["before"] == 1
    veto = result["veto"]
    assert veto["control_expansion"] == 3
    assert veto["control_admitted"] == 2 and veto["control_contact"] == 1
    assert veto["new_control_exposure"] == 2 and veto["risky"] == 2
    assert total["dimensions"]["contact"]["lost"] == 1


def test_unchanged_admission_vetoes_even_with_no_expansion(cases, quiet):
    k = next(iter(quiet))
    readings = quiet | {k: controls._read(cases, k, admitted=1, reason=None)}
    result = lab.report(
        cases, "control", {arm: {"forward": readings} for arm in ("ordinary", "probe")}
    )
    assert result["control_expansion"]["veto"] == {}
    assert result["veto"] == {"control_admitted": 1}


def test_undetected_control_is_not_a_lost_request(cases, quiet):
    k = next(iter(quiet))
    silent = _reading(cases, k, "absent")
    result = lab.report(
        cases,
        "control",
        {"ordinary": {"forward": quiet}, "probe": {"forward": quiet | {k: silent}}},
    )
    assert not result["veto"]
    assert result["orders"]["forward"]["bits"]["detected"]["lost"] == 1


@pytest.mark.parametrize("expands", [False, True])
def test_existing_blocker_cannot_take_the_wt376_name(
    cases, quiet, monkeypatch, expands
):
    k = next(iter(quiet))
    admitted = quiet | {k: controls._read(cases, k, admitted=1, reason=None)}
    if not expands:
        admitted = quiet
    flags = lab._flags

    def collision(wave, control, repeat):
        yield from flags(wave, control, repeat)
        if wave["id"] == k:
            yield "control_expansion"

    monkeypatch.setattr(lab, "_flags", collision)
    with pytest.raises(Invalid, match="^wk475_expansion$"):
        lab.report(
            cases,
            "control",
            {"ordinary": {"forward": quiet}, "probe": {"forward": admitted}},
        )


@pytest.mark.parametrize(
    "bad",
    [
        {"control_admitted": 2},
        {"control_expansion": True},
        {"control_expansion": 0},
        {"control_expansion": -1},
        {"control_expansion": 1.0},
        {"control_expansion": 983},
        {"not_a_real_code": 1},
        None,
    ],
)
def test_no_veto_collision_or_bad_tally_from_wt376(cases, quiet, monkeypatch, bad):
    k = next(iter(quiet))
    admitted = quiet | {k: controls._read(cases, k, admitted=1, reason=None)}
    series = {"ordinary": {"forward": quiet}, "probe": {"forward": admitted}}
    real = lab.control_expansion.report

    def altered(cases, routes):
        return dict(real(cases, routes), veto=bad)

    monkeypatch.setattr(lab.control_expansion, "report", altered)
    with pytest.raises(Invalid, match="^wk475_expansion$"):
        lab.report(cases, "control", series)


def test_missing_goal_does_not_escape_the_inventory_contract(cases):
    series = _series(cases)
    k = next(iter(series["ordinary"]["forward"]))
    altered = dict(cases)
    altered[k] = {key: value for key, value in cases[k].items() if key != "goal"}
    # FJ2 rejects the incomplete case before goal subgrouping.
    with pytest.raises(Invalid, match="^fj2_malformed$"):
        lab.report(altered, "reference", series)


@pytest.mark.parametrize(
    "attack,reason",
    [
        ("missing_arm", "wk475_arms"),
        ("missing_order", "wk475_orders"),
        ("swapped_orders", "wk475_inventory"),
        ("same_order", "wk475_inventory"),
        ("swapped_rows", "wk475_condition"),
        ("replace_command", "wk475_condition"),
        ("wrong_mode_everywhere", "wk475_condition"),
        ("bad_bit", "fj_delta_bits"),
        ("wrong_cohort", "wk475_inventory"),
        ("incomplete", "wk475_inventory"),
        ("not_a_reading", "wk475_condition"),
        ("no_condition", "wk475_condition"),
        ("unknown", "fj2_labels"),
    ],
)
def test_rejects_wrong_population_or_conditions(cases, attack, reason):
    series = _series(cases)
    p = series["probe"]
    column = p["forward"]
    a, b = list(column)[:2]
    cohort = "reference"
    if attack == "missing_arm":
        del series["probe"]
    elif attack == "missing_order":
        del p["reverse"]
    elif attack == "swapped_orders":
        p["forward"], p["reverse"] = p["reverse"], p["forward"]
    elif attack == "same_order":
        p["reverse"] = dict(column)
    elif attack == "swapped_rows":
        column[a], column[b] = column[b], column[a]
    elif attack == "replace_command":
        column[a] = _reading(cases, "tune-0-005-1", "success")
    elif attack == "wrong_mode_everywhere":
        for arm in series.values():
            for batch in arm.values():
                batch[a]["condition"]["scene"] = "delayed"
    elif attack == "bad_bit":
        column[a]["bits"]["command"] = 1
    elif attack == "wrong_cohort":
        cohort = "variant"
    elif attack == "incomplete":
        for arm in series.values():
            for batch in arm.values():
                del batch[a]
    elif attack == "not_a_reading":
        column[a] = "not_a_real_reading"
    elif attack == "no_condition":
        del column[a]["condition"]
    else:
        column[a]["labels"]["first"] = "not_a_real_code"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(cases, cohort, series)
