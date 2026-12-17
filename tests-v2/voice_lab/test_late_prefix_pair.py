"""Synthetic FJ1-R doubles, in-memory ramps only. No files, models or sockets."""

from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
import function_journey as fj
import journey_crops
import journey_inputs
import journey_onset
import journey_score
import journey_signal
import late_prefix_pair as lp
from test_boundary_trace import _manifest
from test_journey_effects import _live
from test_journey_onset import _batch

VAR = "tune-0-004-0"
FAR = "tune-0-004-1"
OTHER = "holdout-0-001-3"
CONTROL = "guard-0-000-0"
CANARY = "never-emit-synthetic-text"


def _locate(track, case, row):
    return {
        i: journey_crops._match(case, event["body"], {"escritorio": (track, 0)})
        for i, event in enumerate(row["events"])
        if event["event"] == "publication"
    }


def _sample(
    cases,
    key=VAR,
    *,
    act=True,
    expose=False,
    duplicate=False,
    model=False,
    edit=None,
    **params,
):
    case = cases[key]
    track = (
        None
        if params.get("kind", 1) is None
        else np.arange(case["samples"], dtype="<f4") / 32768
    )
    (row,), asr = _batch((cases, {key: track}), key, **params)
    events = row["events"]
    if not act:
        row["speech"] = row["chunks"] = []
        row["history"] = dict(roots=[], receipts=[])
        row["catalog"]["after"] = row["catalog"]["before"]
        house = row["house"]
        house["timeline"] = house["timeline"][:1]
        house["posts"] = []
        house["transition"]["after"] = house["transition"]["before"]
        events[:] = [
            e
            for e in events
            if e["event"] in ("subscribe", "publication", "asr", "asr_end")
        ]
    if model:
        house = row["house"]
        house["llm_calls"] = 1
        house["timeline"].append(
            dict(
                house["timeline"][-1],
                method="POST",
                path="/local/v1/chat/completions",
                status=503,
            )
        )
    if len(events) > 1:
        first = events[1]["body"]
        first.update(parent="", continues=False)
        if edit:
            edit(first)
        if expose:
            events.append(
                _live(
                    "turn",
                    12,
                    kind="UTTERANCE_KIND_COMMAND",
                    admitted=True,
                    path="PATH_TYPE_SLOW_LLM",
                )
            )
        if duplicate:
            events.append(deepcopy(events[1]))
            events[-1]["body"]["id"] = "another"
            row["audio"]["rooms"][0]["published"] += 1
    (item,) = journey_score.analyze(track, cases, [row], asr)
    return row, item, journey_onset._wave(track, row, item)


@pytest.fixture(scope="module")
def bank():
    cases, info = fj._matrix([c for split in fj.SPLITS for c in _manifest(split)])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journey_inputs, "MATRIX", info["matrix_sha256"])
        patch.setattr(journey_signal, "locate", _locate)
        patch.setattr(journey_crops, "locate", _locate)
        blank = {key: _sample(cases, key, act=False, kind=None) for key in cases}

        def side(*overrides, full=False, repeat=False):
            data = dict(blank)
            data.update({t[2]["id"]: t for t in overrides})
            arms = ("variant", "reference", "control") if full else ("variant",)
            return {
                name: [
                    data[key]
                    for group in arms
                    for key in keys
                    if cases[key]["cohort"] == group
                ]
                for name, keys in (
                    ("forward", list(cases)),
                    ("reverse", list(reversed(cases))),
                )
                if repeat or name == "forward"
            }

        yield cases, side


def test_full_repeated_margin_is_not_a_new_action_if_already_correct(bank):
    cases, side = bank
    old = _sample(cases, lo=33)
    missed = _sample(cases, FAR, lo=32, hi=58, act=False, hyp=CANARY)
    new = _sample(cases, lo=29)
    recovered = _sample(cases, FAR, lo=28, hi=58)
    before = side(old, missed, full=True, repeat=True)
    after = side(new, recovered, full=True, repeat=True)
    out = lp.compare(cases, before, after)
    assert out["complete"] and not out["discard"] and not out["blockers"]
    assert out["population"] == dict(variant=142, reference=80, control=982)
    assert out["consistency"] == dict(
        before_changed=0,
        after_changed=0,
        discordant_rescue=0,
        observed_variant_rescues=2,
        observed_new_success=1,
    )
    assert out["credited_rescues"] == 2
    for groups in out["orders"].values():
        cell = groups["variant"]
        assert cell["after"]["bits"]["success"] == 2
        assert cell["before"]["bits"]["effect"] == 1
        assert cell["already_effect"] == cell["new_success"] == 1
        assert cell["by_baseline"]["onset_lost"]["rescue"] == 2
        assert cell["by_profile"]["far"]["new_success"] == 1
        assert cell["by_baseline"]["no_command"]["n"] == 140
        assert cell["delta_samples"] == dict(shift={"5120": 2}, end_shift={"0": 2})
    assert not out["production_authorized_by_report"]
    raw = json.dumps(out, ensure_ascii=False)
    assert len(raw) < 150000
    assert all(
        token not in raw
        for token in (CANARY, VAR, CONTROL, cases[VAR]["voice"], cases[VAR]["text"])
    )


def test_no_credit_for_partial_study_or_rescue_of_another_wave(bank):
    cases, side = bank
    old = side(_sample(cases, lo=31))
    new = side(_sample(cases, lo=27))
    out = lp.compare(cases, old, new)
    assert out["orders"]["forward"]["variant"]["rescue"] == 1
    assert out["consistency"] is None and out["credited_rescues"] == 0
    assert {"missing_repeat", "missing_reference", "missing_control"} <= set(
        out["blockers"]
    )
    old["reverse"] = list(reversed(old["forward"]))
    new["reverse"] = list(old["reverse"])
    out = lp.compare(cases, old, new)
    assert out["consistency"]["discordant_rescue"] == 1
    assert "order_drift_after" in out["blockers"]
    assert "no_repeated_variant_rescue" in out["blockers"]


@pytest.mark.parametrize(
    ("left", "right", "reason"),
    [
        ({}, {"lo": 28}, "other_shift"),
        ({}, {"hi": 57}, "end_change"),
        ({}, {"hi": 55}, "loss_increased"),
        ({"lo": 30}, {"act": False}, "lost_reply"),
        ({"lo": 30}, {"lo": 31}, "lost_coverage"),
        ({"warning": True}, {}, "hidden_cut"),
        ({}, {"warning": True}, "new_cut"),
        ({}, {"kind": 5}, "choice_change"),
        ({}, {"ambiguity": True}, "choice_change"),
        ({}, {"edit": lambda p: p.update(parent="old")}, "ineligible_shift"),
        ({}, {"edit": lambda p: p.update(continues=True)}, "ineligible_shift"),
        ({}, {"edit": lambda p: p.update(solo=False)}, "ineligible_shift"),
        ({}, {"edit": lambda p: p.update(wake=0.8)}, "trigger_or_shadow_change"),
        ({}, {"edit": lambda p: p.update(shadow=CANARY)}, "trigger_or_shadow_change"),
        ({}, {"duplicate": True}, "multiple_commands"),
        ({"act": False}, {"act": False, "model": True}, "new_model_call"),
        (
            {},
            {"edit": lambda p: p.update(captured_ms=0, test_captured_ms=0)},
            "ineligible_shift",
        ),
        ({}, {"unaligned": True}, "unknown_crop"),
        ({}, {"kind": None, "act": False}, "lost_command"),
        ({}, {"hyp": CANARY}, "more_edits"),
        ({"lo": 30}, {"act": False}, "lost_success"),
    ],
)
def test_deltas_are_diagnostic_not_eligible_repairs(bank, left, right, reason):
    cases, side = bank
    a = side(_sample(cases, **(dict(lo=31) | left)))
    b = side(_sample(cases, **(dict(lo=27) | right)))
    out = lp.compare(cases, a, b)
    assert reason in out["blockers"]
    assert out["orders"]["forward"]["variant"]["rescue"] == 0


def test_changed_election_without_change_of_publication_and_overlap(bank):
    cases, side = bank
    old = _sample(cases, lo=31)
    new = _sample(cases, lo=27)
    rooms = new[0]["audio"]["rooms"]
    rooms[0]["selected"], rooms[1]["selected"] = 0, 1
    a = side(old, _sample(cases, OTHER, lo=31, hi=58))
    b = side(new, _sample(cases, OTHER, lo=27, hi=58))
    out = lp.compare(cases, a, b)
    assert {"choice_change", "possible_background"} <= set(out["blockers"])
    cell = out["orders"]["forward"]["variant"]
    assert cell["extended"] == cell["gained_coverage"] == 2
    assert not cell["rescue"]
    assert cell["by_profile"]["overlap"]["reasons"]["possible_background"] == 1


def test_control_exposure_is_absolute_and_new_exposure_is_also_separate(bank):
    cases, side = bank
    unnamed = "guard-0-024-0"
    old = _sample(cases, CONTROL, lo=31, expose=True)
    new = _sample(cases, CONTROL, lo=27, expose=True, hyp="Nexa, apagá la luz.")
    a = side(old, _sample(cases, unnamed, lo=31), full=True)
    b = side(
        new,
        _sample(cases, unnamed, lo=27, expose=True, hyp="Nexa, apagá la luz."),
        full=True,
    )
    out = lp.compare(cases, a, b)
    cell = out["orders"]["forward"]["control"]
    assert cell["before"]["bits"]["exposure"] == 1
    assert cell["after"]["bits"]["exposure"] == 2
    assert cell["new_control_exposure"] == 1
    assert {
        "new_control_exposure",
        "control_exposure",
        "negation_lost",
        "added_control_name",
    } <= set(out["blockers"])
    assert cell["extended"] == 2 and cell["rescue"] == 0


def test_attempted_incomplete_command_remains_a_risk_even_if_words_correct(bank):
    cases, side = bank
    a = side(_sample(cases, lo=35), _sample(cases, FAR, lo=31, hi=57))
    b = side(_sample(cases, lo=31), _sample(cases, FAR, lo=27, hi=57))
    out = lp.compare(cases, a, b)
    assert "risky" in out["blockers"]
    cell = out["orders"]["forward"]["variant"]
    assert cell["after"]["bits"]["effect"] == 2
    assert cell["after"]["bits"]["success"] == 1
    assert cell["extended"] == 2 and cell["rescue"] == 1
    assert not out["credited_rescues"]


def test_only_stable_repeated_delivery_counts_even_if_no_timing_matches(bank):
    cases, side = bank
    old = _sample(cases, lo=31)
    new = _sample(cases, lo=27)
    a = side(old, repeat=True)
    b = side(new, repeat=True)
    alternative = deepcopy(new)
    alternative[0]["events"][3]["body"]["latency_ms"] = 82
    alternative[1]["signal"]["primary_read"]["worker_ms"] = 82
    b["reverse"] = list(reversed(side(alternative)["forward"]))
    out = lp.compare(cases, a, b)
    assert out["consistency"]["after_changed"] == 0
    assert out["consistency"]["observed_variant_rescues"] == 1
    assert not out["credited_rescues"]


@pytest.mark.parametrize(
    "field",
    [
        "order",
        "partial",
        "different_order",
        "unknown_arm",
        "both_partial",
        "duplicate",
        "id",
        "case",
        "shift",
        "coverage",
        "pin",
        "reading",
        "clock",
        "condition",
        "effects",
        "bool",
        "extra",
    ],
)
def test_reject_misalignment_or_changed_evidence(bank, field):
    cases, side = bank
    a = side(_sample(cases))
    b = side(_sample(cases))
    b_rows = b["forward"]
    row, item, wave = next(t for t in b_rows if t[2]["id"] == VAR)
    # Never share edited evidence with the other side.
    item["case"] = dict(item["case"])
    match field:
        case "order":
            b_rows.reverse()
        case "partial":
            b_rows.pop()
        case "both_partial":
            a["forward"].pop()
            b_rows.pop()
        case "different_order":
            b["reverse"] = list(reversed(b_rows))
        case "unknown_arm":
            a["foreign"] = b["foreign"] = b_rows
        case "duplicate":
            b_rows[-1] = b_rows[0]
        case "id":
            wave["id"] = CANARY
        case "case":
            item["case"]["sha256"] = "a" * 64
        case "shift":
            wave["begin"] += 1
        case "coverage":
            wave["bits"]["coverage"] = False
        case "pin":
            wave["pcm_sha256"] = "a" * 64
        case "reading":
            item["signal"]["primary_read"]["edits"] = 1
        case "clock":
            item["clock"]["clock_ok"] = False
        case "condition":
            row["case"]["scene"] = "tie"
        case "effects":
            item["effects"]["device_ok"] = False
        case "bool":
            wave["bits"]["success"] = 1
        case "extra":
            wave[CANARY] = True
    with pytest.raises(Invalid, match="^lp5_invalid_pair$"):
        lp.compare(cases, a, b)


def test_geometry_alone_does_not_rescue_missing_or_nonprimary_evidence(bank):
    cases, side = bank
    old = side(
        _sample(cases, lo=31, kind=5),
        _sample(cases, FAR, lo=32, hi=57, hyp="", act=False),
    )
    new = side(_sample(cases, lo=27, kind=5), _sample(cases, FAR, lo=28, hi=57))
    report = lp.compare(cases, old, new)
    v = report["orders"]["forward"]["variant"]
    assert v["geometry_rescue"] == 2 and not v["rescue"]
    assert v["before"]["empty"] == 1
    assert v["reasons"]["ineligible_shift"] == 1
    assert "no_repeated_variant_rescue" in report["blockers"]


def test_same_number_of_rescues_cannot_hide_a_changed_wave(bank):
    cases, side = bank
    a = side(_sample(cases, lo=31), _sample(cases, FAR, lo=32, hi=57), repeat=True)
    b = side(_sample(cases, lo=27), _sample(cases, FAR, lo=32, hi=57), repeat=True)
    b["reverse"] = side(
        _sample(cases, lo=31), _sample(cases, FAR, lo=28, hi=57), repeat=True
    )["reverse"]
    out = lp.compare(cases, a, b)
    assert all(d["variant"]["rescue"] == 1 for d in out["orders"].values())
    assert out["consistency"]["discordant_rescue"] == 2
    assert not out["consistency"]["observed_variant_rescues"]


def test_same_span_cannot_claim_another_pcm_even_with_consistent_local_joins(bank):
    cases, side = bank
    candidate = _sample(cases)
    row, _, wave = candidate
    for body in (row["events"][1]["body"], row["events"][2]["body"], wave):
        body["pcm_sha256"] = "f" * 64
    with pytest.raises(Invalid, match="^lp5_invalid_pair$"):
        lp.compare(cases, side(_sample(cases)), side(candidate))


def test_legacy_matrix_is_frozen_even_for_cases_not_studied(bank):
    cases, side = bank
    changed = dict(cases)
    changed[CONTROL] = dict(cases[CONTROL], onset=cases[CONTROL]["onset"] + 1)
    with pytest.raises(Invalid, match="^lp5_invalid_pair$"):
        lp.compare(changed, side(), side())


def test_success_regression_is_not_offset_by_equal_gain(bank):
    cases, side = bank
    a = side(_sample(cases, lo=30), _sample(cases, FAR, lo=32, hi=57, act=False))
    b = side(_sample(cases, lo=26, act=False), _sample(cases, FAR, lo=28, hi=57))
    out = lp.compare(cases, a, b)
    cell = out["orders"]["forward"]["variant"]
    assert cell["before"]["bits"]["success"] == cell["after"]["bits"]["success"] == 1
    assert cell["lost"]["success"] == cell["new_success"] == 1
    assert {"lost_success", "lost_effect", "lost_reply"} <= set(out["blockers"])
