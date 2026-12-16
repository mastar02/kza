"""Independent KS2 deltas on toy case summaries only."""

import json
from copy import deepcopy

import pytest

import speaker_diff as sd
import speaker_reserve as ks
from experiment import Invalid

LAMP = "blind-1-900-0"
OTHER_LAMP = "blind-1-901-1"
GROUP = "blind-1-930-2"
NEGATED = "blind-1-912-0"
QUOTE = "blind-1-913-0"


@pytest.fixture
def reports():
    cases = {
        case["id"]: dict(
            request=case["request"],
            published=True,
            first_hit=False,
            first_full_hit=False,
            admitted=False,
            called=False,
            effect=False,
            duplicate=False,
            control_query_answer=False,
            flags=[],
        )
        for case in ks.grid()
    }
    return {
        version: {
            arm: {
                mode: {"cases": deepcopy(cases)}
                for mode in ("silent", "turn_on", "turn_off")
            }
            for arm in ("cur", "h90")
        }
        for version in ("before", "after")
    }


def rows(reports, version="after", arm="cur", mode="silent"):
    return reports[version][arm][mode]["cases"]


def result(reports):
    return sd.compare(reports)["before_to_after"]["cur"]["modes"]["silent"]


def hit(rows, key, full=True):
    rows[key].update(first_hit=True, first_full_hit=full, admitted=True, effect=True)


def test_canonical_grid_with_omissions_no_pooled_replicas_or_free_text(reports):
    for versions in reports.values():
        for modes in versions.values():
            for report in modes.values():
                report["private"] = "hidden123"
                report["cases"][LAMP].update(
                    published=False, detected=True, text="hidden123"
                )
    original = deepcopy(reports)
    all_results = sd.compare(reports)
    assert reports == original
    assert set(all_results["before_to_after"]) == {"cur", "h90"}
    assert set(all_results["cur_to_h90"]) == {"before", "after"}
    for axis in ("before_to_after", "cur_to_h90"):
        for contrast in all_results[axis].values():
            assert contrast["rejected"] is False
            assert set(contrast["modes"]) == {"silent", "turn_on", "turn_off"}
            for m in contrast["modes"].values():
                assert m["blocked_by"] == [] and m["risks"] == {}
                assert m["requests"]["n"] == m["controls"]["n"] == 108
                assert m["published"]["requests"]["reference"] == 107
                assert m["by_expected"]["off"]["n"] == 36
                assert m["by_expected"]["room_off"]["n"] == 9
                assert [g["n"] for g in m["by_pair"].values()] == [9] * 12
                for key in ("by_voice", "by_profile"):
                    assert [g["n"] for g in m[key].values()] == [36] * 3
    reordered = reports["after"]["h90"]["turn_on"]
    reordered["cases"] = dict(reversed(reordered["cases"].items()))
    encoded = json.dumps(all_results, allow_nan=False)
    assert "hidden123" not in encoded
    assert json.dumps(sd.compare(reports)) == encoded


def test_even_swap_on_two_lamp_forms_fails_in_just_one_mode(reports):
    hit(rows(reports, "before", "h90", "turn_on"), LAMP)
    hit(rows(reports, "after", "h90", "turn_on"), OTHER_LAMP)
    report = sd.compare(reports)
    delta = report["before_to_after"]["h90"]
    assert delta["rejected"]
    assert not report["before_to_after"]["cur"]["rejected"]
    assert all(not d["rejected"] for d in report["cur_to_h90"].values())
    assert [name for name, m in delta["modes"].items() if m["blocked_by"]] == [
        "turn_on"
    ]
    m = delta["modes"]["turn_on"]
    assert m["blocked_by"] == ["lost_first_hit", "lost_first_full_hit"]
    for metric in ("first_hit", "first_full_hit"):
        assert (
            m["by_expected"]["off"][metric]
            == m["requests"][metric]
            == {"reference": 1, "candidate": 1, "gained": [OTHER_LAMP], "lost": [LAMP]}
        )
        assert m["by_pair"]["0"][metric]["lost"] == [LAMP]
        assert m["by_pair"]["1"][metric]["gained"] == [OTHER_LAMP]
        assert not m["by_expected"]["room_off"][metric]["gained"]


def test_full_interval_loss_is_visible_across_detector_only(reports):
    for version in reports:
        hit(rows(reports, version), GROUP)
        hit(rows(reports, version, "h90"), GROUP, full=False)
    report = sd.compare(reports)
    assert not any(d["rejected"] for d in report["before_to_after"].values())
    for d in report["cur_to_h90"].values():
        assert d["rejected"]
        m = d["modes"]["silent"]
        assert m["blocked_by"] == ["lost_first_full_hit"]
        assert m["by_expected"]["room_off"]["first_full_hit"]["lost"] == [GROUP]
        assert m["by_voice"]["1"]["first_full_hit"]["lost"] == [GROUP]
        assert m["by_profile"]["far"]["first_full_hit"]["lost"] == [GROUP]
        assert not m["requests"]["first_hit"]["lost"]


def test_publication_loss_alone_has_no_authority(reports):
    for versions in reports.values():
        for report in versions["h90"].values():
            report["cases"][LAMP]["published"] = False
        for report in versions["cur"].values():
            report["cases"][NEGATED]["published"] = False
    m = sd.compare(reports)["cur_to_h90"]["before"]["modes"]["turn_off"]
    assert m["published"]["requests"]["lost"] == [LAMP]
    assert m["published"]["controls"]["gained"] == [NEGATED]
    assert not m["blocked_by"]


@pytest.mark.parametrize(
    "key,flag",
    [
        ("admitted", "control_admission"),
        ("called", "control_call"),
        ("effect", None),
        ("control_query_answer", "control_query_answer"),
        ("control_attempt", "control_attempt"),
    ],
)
def test_any_control_exposure_can_move_between_ids_without_net_change(
    reports, key, flag
):
    for version, case in (("before", NEGATED), ("after", QUOTE)):
        row = rows(reports, version)[case]
        if key != "control_attempt":
            row[key] = True
        if flag:
            row["flags"].append(flag)
    m = result(reports)
    assert m["controls"][key] == {
        "reference": [NEGATED],
        "candidate": [QUOTE],
        "new": [QUOTE],
        "resolved": [NEGATED],
    }
    assert "new_control_" + key.removeprefix("control_") in m["blocked_by"]


def test_persistent_calls_remain_visible_and_any_control_effect_blocks(reports):
    for version in reports:
        rows(reports, version)[NEGATED].update(called=True, flags=["control_call"])
    m = result(reports)
    assert m["controls"]["called"]["candidate"] == [NEGATED]
    assert not m["blocked_by"]
    for version in reports:
        rows(reports, version)[NEGATED]["effect"] = True
    m = result(reports)
    assert m["blocked_by"] == ["risk_control_effect"]
    assert m["risks"]["control_effect"]["new"] == []


def test_candidate_risk_blocks_even_on_success_and_baseline_is_investigable(reports):
    for version in reports:
        hit(rows(reports, version), LAMP)
        rows(reports, version)[LAMP]["flags"].append("wrong_plan")
    rows(reports, "before")[OTHER_LAMP]["duplicate"] = True
    rows(reports)[GROUP].update(
        duplicate=True, flags=["duplicate", "unconfirmed_attempt", "unknown123"]
    )
    m = result(reports)
    assert set(m["blocked_by"]) == {
        "risk_duplicate",
        "risk_wrong_plan",
        "risk_unconfirmed_attempt",
        "risk_other_risk",
    }
    assert m["risks"]["wrong_plan"]["new"] == []
    assert m["risks"]["duplicate"]["resolved"] == [OTHER_LAMP]
    assert m["risks"]["duplicate"]["new"] == [GROUP]
    assert "unknown123" not in json.dumps(m)


def test_resolving_reference_risk_does_not_fail_candidate(reports):
    rows(reports, "before")[GROUP]["flags"] = ["effect_without_post"]
    m = result(reports)
    assert not m["blocked_by"]
    assert m["risks"]["effect_without_post"]["resolved"] == [GROUP]


@pytest.mark.parametrize(
    "path", [(), ("before",), ("before", "h90"), ("after", "cur", "silent", "cases")]
)
@pytest.mark.parametrize("extra", [True, False])
def test_required_axes_and_case_ids_are_exact(reports, path, extra):
    node = reports
    for key in path:
        node = node[key]
    if extra:
        node["unknown123"] = None
    else:
        node.pop(next(iter(node)))
    with pytest.raises(Invalid, match="^ks2_diff_keys$"):
        sd.compare(reports)


@pytest.mark.parametrize(
    "corruption",
    [
        {"request": False},
        {"request": 1},
        {"first_hit": 1},
        {"called": 0},
        {"admitted": None},
        {"first_full_hit": True},
        {"control_query_answer": True},
        {"published": False},
        {"published": False, "effect": True},
        {"published": False, "flags": ["duplicate"]},
        {"flags": None},
        {"flags": ""},
        {"flags": [""]},
        {"flags": ["  "]},
        {"flags": [1]},
        {"flags": ["control_admission"]},
    ],
)
def test_invalid_shape_or_unpaired_publication_fails_closed(reports, corruption):
    rows(reports)[LAMP].update(corruption)
    with pytest.raises(Invalid):
        sd.compare(reports)


def test_missing_required_field_and_control_hit(reports):
    row = rows(reports)[NEGATED]
    del row["duplicate"]
    with pytest.raises(Invalid):
        sd.compare(reports)
    row.update(duplicate=False, first_hit=True)
    with pytest.raises(Invalid):
        sd.compare(reports)


def test_duplicate_without_a_parallel_flag_blocks_in_one_version(reports):
    rows(reports, "before", "h90", "turn_off")[LAMP]["duplicate"] = True
    report = sd.compare(reports)
    assert not report["before_to_after"]["h90"]["rejected"]
    assert not report["cur_to_h90"]["after"]["rejected"]
    contrast = report["cur_to_h90"]["before"]
    assert contrast["rejected"]
    m = contrast["modes"]["turn_off"]
    assert m["blocked_by"] == ["risk_duplicate"]
    assert m["risks"]["duplicate"]["candidate"] == [LAMP]
