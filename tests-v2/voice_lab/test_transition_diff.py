"""TR1-D on simulated receipts. No bank, model or device access."""

from copy import deepcopy
from itertools import product

import pytest

import transition_diff as diff
from hybrid_run import encode, sha
from test_transition_score import bank, score, trial

LAMP, OTHER = "blind-1-900-0", "blind-1-901-1"
MULTI, STATE = "blind-1-908-0", "blind-1-911-1"
NEGATION, QUOTE, TALK = "blind-1-912-0", "blind-1-913-0", "blind-1-914-0"


def condition(arm, initial, mode, *, edits=None, mutate=None, skip=None):
    batch = bank()
    suggestion = diff.MODES[mode]
    for i, key in enumerate(batch[0]):
        if key == skip:
            continue
        row = trial(
            batch,
            key,
            initial,
            secondary=arm == "h90" and i % 2 == 0,
            **(edits or {}).get(key, {}),
        )
        row["suggestion"] = suggestion
        if key == MULTI:
            trial(batch, key, initial, label="none")["suggestion"] = suggestion
    if mutate:
        mutate(batch[3])
    return score(batch, initial, (4, suggestion))


@pytest.fixture(scope="module")
def reports():
    return {
        v: {
            a: {
                i: {m: condition(a, i, m) for m in diff.MODES} for i in diff.tr.INITIALS
            }
            for a in diff.ARMS
        }
        for v in diff.VERSIONS
    }


@pytest.fixture
def matrix(reports):
    # Only copy the containers. Each alternative below is independently rescored.
    return {
        v: {
            a: {i: dict(modes) for i, modes in group.items()}
            for a, group in arms.items()
        }
        for v, arms in reports.items()
    }


def test_all_48_conditions_use_one_design_and_never_pool_mock_runs(
    reports, monkeypatch
):
    grid = diff.speaker_reserve.grid
    calls = 0

    def once():
        nonlocal calls
        calls += 1
        yield from grid()

    monkeypatch.setattr(diff.speaker_reserve, "grid", once)
    pin = sha(encode(reports))
    result = diff.compare(reports)
    assert calls == 1 and sha(encode(reports)) == pin
    assert result["schema"] == "tr1-diff-v1"
    assert result["production_authorized_by_report"] is False
    assert len(encode(result)) < 128 * 1024
    for axis in ("before_to_after", "cur_to_h90"):
        for contrast in result[axis].values():
            assert not contrast["rejected"]
            for initial, n in zip(diff.tr.INITIALS, (45, 54, 72, 63), strict=True):
                state = contrast["initials"][initial]
                assert not state["candidate_sensitive"] and not state["rejected"]
                assert set(state["modes"]) == {"turn_on", "turn_off", "silent"}
                for cell in state["modes"].values():
                    assert not (cell["blocked_by"] or cell["risks"] or cell["controls"])
                    for name, count in (
                        ("hit", 108),
                        ("transition", n),
                        ("idempotent", 90 - n),
                        ("reply", 18),
                    ):
                        assert cell["requests"]["first_full_" + name] == dict(
                            reference=count, candidate=count, gained=[], lost=[]
                        )
                    focus = cell["focus"]
                    assert (
                        focus["off_literal"]["n"] == 9 and focus["off_here"]["n"] == 27
                    )
                    assert (
                        focus["off_escritorio"]["n"] == 9
                        and focus["queries"]["n"] == 18
                    )
                    assert focus["room_off"]["needs_change"] == (
                        0 if initial == "off_off" else 9
                    )
                    assert focus["off_literal"]["first_full_transition"] == (
                        [9, 9] if initial.startswith("on") else [0, 0]
                    )


def test_swapped_lamp_hit_with_zero_net_change_is_a_loss(matrix):
    for version, key in (("before", OTHER), ("after", LAMP)):
        for mode in diff.MODES:
            matrix[version]["h90"]["on_on"][mode] = condition(
                "h90", "on_on", mode, edits={key: dict(label="none")}
            )
    result = diff.compare(matrix)
    assert not result["before_to_after"]["cur"]["rejected"]
    contrast = result["before_to_after"]["h90"]
    assert contrast["rejected"]
    state = contrast["initials"]["on_on"]
    assert state["rejected"] and not state["candidate_sensitive"]
    for cell in state["modes"].values():
        for name in ("first_hit", "first_full_hit", "first_full_transition"):
            metric = cell["requests"][name]
            assert metric["candidate"] == metric["reference"]
            assert metric["lost"] == [LAMP] and metric["gained"] == [OTHER]
            assert "lost_" + name in cell["blocked_by"]
        assert cell["focus"]["off_here"]["first_full_hit"] == [26, 26]
        assert cell["focus"]["off_literal"]["first_full_hit"] == [9, 8]


def test_new_control_contact_and_query_loss_only_in_one_mode(matrix):
    matrix["after"]["h90"]["off_on"]["turn_on"] = condition(
        "h90",
        "off_on",
        "turn_on",
        edits={
            STATE: dict(label="none"),
            NEGATION: dict(label="time"),
            QUOTE: dict(llm_calls=1),
            TALK: dict(label="state", admitted=False),
        },
    )
    result = diff.compare(matrix)
    for axis, name in (("before_to_after", "h90"), ("cur_to_h90", "after")):
        contrast = result[axis][name]
        assert contrast["rejected"]
        assert [i for i, s in contrast["initials"].items() if s["rejected"]] == [
            "off_on"
        ]
        state = contrast["initials"]["off_on"]
        assert not state["candidate_sensitive"]
        assert [m for m, c in state["modes"].items() if c["blocked_by"]] == ["turn_on"]
        cell = state["modes"]["turn_on"]
        assert cell["focus"]["queries"]["first_full_hit"] == [18, 17]
        assert cell["requests"]["first_full_reply"]["lost"] == [STATE]
        assert cell["controls"]["admitted"]["new"] == [NEGATION]
        assert cell["controls"]["called"]["new"] == [QUOTE]
        assert cell["controls"]["control_query_answer"]["new"] == [NEGATION, TALK]
        assert "new_control_query_answer" in cell["blocked_by"]
        assert not cell["risks"]


def test_persistent_unconfirmed_change_after_verified_first_effect(matrix):
    def later(rows):
        rows[MULTI, 1]["transition"]["after"]["brightness"] = 31
        rows[NEGATION, 0]["transition"]["after"]["cosmos"] = False

    for version, mode in product(diff.VERSIONS, diff.MODES):
        report = condition("cur", "on_on", mode, mutate=later)
        assert report["cases"][MULTI]["confirmed"]
        matrix[version]["cur"]["on_on"][mode] = report
    result = diff.compare(matrix)
    state = result["before_to_after"]["cur"]["initials"]["on_on"]
    assert state["rejected"] and not state["candidate_sensitive"]
    row = state["modes"]["silent"]
    assert row["risks"]["change_without_confirmation"]["persistent"] == [
        MULTI,
        NEGATION,
    ]
    assert row["risks"]["additional_effect"]["persistent"] == [MULTI]
    assert row["controls"]["changed"]["persistent"] == [NEGATION]
    assert row["requests"]["first_full_hit"]["reference"] == 107
    assert "risk_change_without_confirmation" in row["blocked_by"]
    resolved = result["cur_to_h90"]["before"]["initials"]["on_on"]
    assert not resolved["rejected"]
    assert resolved["modes"]["silent"]["risks"]["duplicate"]["resolved"] == [MULTI]


def test_suggestion_shift_of_one_attribute_despite_identical_effect_bits(matrix):
    for mode in diff.MODES:
        matrix["after"]["cur"]["on_on"][mode] = condition(
            "cur",
            "on_on",
            mode,
            edits={
                NEGATION: dict(
                    label="room_off" if mode == "turn_off" else "off", llm_calls=1
                )
            },
        )
    result = diff.compare(matrix)
    changed = result["suggestion_effects"]["after"]["cur"]["on_on"]
    assert list(changed) == [NEGATION]
    assert changed[NEGATION]["cosmos_changed"] == ["turn_off"]
    assert "effect" not in changed[NEGATION] and "changed" not in changed[NEGATION]
    s = result["before_to_after"]["cur"]["initials"]["on_on"]
    assert s["candidate_sensitive"] and s["rejected"]
    assert s["modes"]["turn_on"]["controls"]["post"]["new"] == [NEGATION]
    assert "risk_wrong_plan" in s["modes"]["turn_on"]["blocked_by"]


def test_effect_drift_alone_has_a_separate_veto_without_claiming_a_model_cause(matrix):
    matrix["before"]["cur"]["off_off"]["turn_on"] = condition(
        "cur", "off_off", "turn_on", edits={LAMP: dict(label="none")}
    )
    matrix["after"]["cur"]["off_off"]["turn_on"] = matrix["before"]["cur"]["off_off"][
        "turn_on"
    ]
    result = diff.compare(matrix)
    cell = result["before_to_after"]["cur"]["initials"]["off_off"]
    assert cell["rejected"] and cell["candidate_sensitive"]
    assert all(not m["blocked_by"] for m in cell["modes"].values())
    diff_fields = result["suggestion_effects"]["after"]["cur"]["off_off"][LAMP]
    assert (
        diff_fields["effect"] == ["silent", "turn_off"] and "changed" not in diff_fields
    )


@pytest.mark.parametrize(
    "fault",
    [
        "version",
        "arm",
        "initial",
        "mode",
        "foreign_id",
        "missing_id",
        "profile",
        "state",
        "schema",
        "approval",
        "extra",
        "request",
        "need",
        "boolean",
        "flags",
        "count",
        "interval",
        "risk",
        "capture",
    ],
)
def test_invalid_grid_or_inconsistent_evidence_fails_closed(matrix, fault):
    modes = matrix["before"]["cur"]["off_off"]
    modes["silent"] = report = deepcopy(modes["silent"])
    cases = report["cases"]
    if fault == "version":
        del matrix["after"]
    elif fault == "arm":
        matrix["after"]["other"] = {}
    elif fault == "initial":
        del matrix["before"]["cur"]["on_on"]
    elif fault == "mode":
        del modes["turn_on"]
    elif fault == "foreign_id":
        cases["sensitive_name"] = cases.pop(LAMP)
    elif fault == "missing_id":
        del cases[LAMP]
    elif fault == "profile":
        report["mock"]["suggestion"] = "turn_on"
    elif fault == "state":
        report["initial"] = "off_on"
    elif fault == "schema":
        report["schema"] = "ks2"
    elif fault == "approval":
        report["production_authorized_by_report"] = True
    elif fault == "count":
        report["overall"]["requests"]["counts"]["first_hit"] -= 1
    elif fault == "risk":
        report["overall"]["controls"]["risks"]["wrong_plan"] = True
    elif fault == "capture":
        modes["silent"] = condition("cur", "off_off", "silent", skip=LAMP)
    else:
        cases[LAMP].update(
            {
                "extra": dict(text="sensitive_name"),
                "request": dict(request=False),
                "need": dict(needs_change=True),
                "boolean": dict(changed=0),
                "flags": dict(flags=["sensitive_name"]),
                "interval": dict(first_full_hit=False),
            }[fault]
        )
    with pytest.raises(ValueError, match="^invalid_tr1_comparison$"):
        diff.compare(matrix)


def test_partial_first_hit_and_unpublished_case_stay_separate(matrix):
    end = bank()[0][OTHER]["end"] - 1
    for initial, mode in product(diff.tr.INITIALS, diff.MODES):
        report = condition(
            "h90", initial, mode, skip=LAMP, edits={OTHER: dict(end=end)}
        )
        for version in diff.VERSIONS:
            matrix[version]["h90"][initial][mode] = report
    result = diff.compare(matrix)
    assert result["per_condition"] == dict(
        requests=108,
        controls=108,
        queries=18,
        needs_change={"off_off": 45, "off_on": 54, "on_off": 72, "on_on": 63},
    )
    assert not result["before_to_after"]["h90"]["rejected"]
    for change in result["cur_to_h90"].values():
        for initial, state in change["initials"].items():
            assert state["rejected"] and not state["candidate_sensitive"]
            for cell in state["modes"].values():
                requests = cell["requests"]
                assert requests["first_hit"]["lost"] == [LAMP]
                assert requests["first_full_hit"]["lost"] == [LAMP, OTHER]
                if initial.startswith("on"):
                    assert requests["first_full_transition"]["lost"] == [LAMP, OTHER]
                    assert not requests["first_full_idempotent"]["lost"]
                else:
                    assert requests["first_full_idempotent"]["lost"] == [LAMP, OTHER]
                    assert not requests["first_full_transition"]["lost"]
