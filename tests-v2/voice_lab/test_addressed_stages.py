"""BA15-F with an artificial grid and disposable in-memory TR1 receipts."""

from copy import deepcopy

import pytest

import addressed_stages as stages
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_effects import _batch
from test_bridge_proof import S
from test_live_effects import _seal

CANARY = "do-not-report-synthetic-word"


def _trial(plan):
    data = _batch(plan)
    for rows in data["receipts"].values():
        for row in rows:
            if row["playback"] == "silent":
                row["observation_ms"] = row["decision_ms"] + 250
    return data


def _position(c):
    return c["voice_index"] * 4 + stages.effects.PROFILES.index(c["profile"])


def _literal(arm, c):
    if c["item"]:
        return None
    reject = dict(label="none")
    multi = dict(reject, secondary=True)
    return (
        None,
        None,
        dict(end=c["end"] - 1),
        dict(start=55 * S, end=75 * S),
        dict(reject, reads_used=0, reads_requested=0),
        dict(multi, leading=True, reason="preceding_speech_cut"),
        dict(multi, multi_rate_gate="missing_name"),
        multi,
        multi,
        dict(multi, multi_rate_gate="insufficient_evidence"),
        dict(multi, multi_rate_gate="outside_pattern"),
        dict(multi, multi_rate_gate="missing_verifier"),
        dict(reject, reason="unverified_wake"),
        dict(reject, reason=CANARY),
        dict(label="on"),
        {},
    )[_position(c)]


def test_first_stage_is_exclusive_but_partial_hits_and_all_vetoes_remain_visible():
    data = _trial(_literal)
    for arm, stream in data["events"].items():
        stream["blind-40-000-1"].update(detected=1, no_speech=1)
        for read in data["reads"][arm]:
            pos = _position(data["cases"][read["id"]])
            if pos in (5, 6, 7, 11):
                value = {6: "Apagá la luz", 11: ""}.get(pos, "Nexa prendé la luz")
                read["shadow"] = stream[read["id"]]["clips"][0]["shadow"] = value
            if pos == 6:
                for obs in read["reads"]:
                    obs["text"] = "Apagá la luz"
            if pos == 8:
                read["reads"][0]["text"] = CANARY
        _seal(data["reads"][arm], data["receipts"][arm])
    before = sha(encode(data))
    report = stages.summarize(**data)
    assert sha(encode(data)) == before
    assert not any(
        report[k]
        for k in (
            "production_authorized_by_report",
            "physical_actions_measured",
            "internal_checks_measured",
            "independent_validation",
        )
    )
    assert report["synthetic_only"] and report["waves"] == 1152
    for arm in report["arms"].values():
        literal = arm["off_literal"]
        assert literal["n"] == 16
        assert literal["stages"] == dict.fromkeys(
            (
                "no_detection",
                "detected_no_publication",
                "window_partial",
                "window_missed",
                "read_omitted",
                "preceding_speech_cut",
                "missing_name",
                "disagreement_exact_turbo",
                "disagreement_inexact_turbo",
                "insufficient_evidence",
                "outside_pattern",
                "missing_verifier",
                "evidence_veto",
                "other_rejection",
                "admitted_no_hit",
                "first_full_hit",
            ),
            1,
        )
        observed = literal["observed"]
        assert observed["first_partial_hit"] == observed["first_missed_hit"] == 1
        assert observed["first_hit"] == 3 and observed["first_full_hit"] == 1
        assert observed["first_exact"] == observed["first_exact_used"] + 1
        assert observed["capture_no_speech"] == literal["reasons"]["other"] == 1
        assert literal["gates"]["tokens_disagree"] == 3
        assert observed["shadow_present"] == observed["secondary_publication"] - 1
        assert observed["first_used_name_missing"] == 2
        assert arm["local_off"]["n"] == 64 and arm["requests"]["n"] == 192
        for group in arm.values():
            assert sum(group["stages"].values()) == group["n"]
            assert sum(group["gates"].values()) == group["observed"]["published"]
            assert sum(group["reasons"].values()) == group["observed"]["published"]
    for pair in report["paired"].values():
        assert pair["off_literal"]["shared"]["request_without_full_hit"] == 15
        for group in pair.values():
            assert not group["gained"] and not group["lost"]
            assert (
                sum(sum(v.values()) for v in group["transitions"].values())
                == group["n"]
            )
    raw = encode(report)
    for value in (CANARY, "blind-", "Nexa", "es_AR", "Listo", "sha256", "light."):
        assert value.encode() not in raw


def test_control_exposures_are_not_cancelled_out_or_hidden_by_window_loss():
    def plan(arm, c):
        if c["request"] or c["pair"] or _position(c) not in (0, 1):
            return None
        if arm == "veto" or _position(c) != int(arm == "observe"):
            return None
        return {
            "negated": dict(secondary=True),
            "cancelled": dict(label="off", end=c["end"] - 1),
            "quoted": dict(start=10 * S),
            "confusable": dict(label="state"),
            "omitted": dict(reads_requested=0, reads_used=0),
        }[c["category"]]

    data = _trial(plan)
    for arm, reads in data["reads"].items():
        for read in reads:
            first, second = read["reads"]
            category = data["cases"][read["id"]]["category"]
            if category == "cancelled":
                first["text"] = "Nexa, apagá la luz, cancelá"
                second["text"] = ""
            elif category == "negated":
                first["text"] = "Nexa, apagues la luz"
                second["text"] = ""
            else:
                first["text"] = "Nexa, apagá la luz"
        _seal(reads, data["receipts"][arm])
    report = stages.summarize(**data)
    arm = report["arms"]["observe"]
    assert arm["controls"]["n"] == 960
    for category in stages.effects.CATEGORIES[1:]:
        assert arm[category]["n"] == 192
    assert arm["cancelled"]["stages"]["window_partial"] == 1
    cancelled = arm["cancelled"]["observed"]
    assert (
        cancelled["first_used_lost_no"]
        == cancelled["first_used_loss_and_admission"]
        == 1
    )
    assert not cancelled.get("first_used_lost_both") and not cancelled.get(
        "reread_used_lost_both"
    )
    assert cancelled["post"] == cancelled["control_change"] == cancelled["risk"] == 1
    negated = arm["negated"]["observed"]
    assert negated["first_used_lost_either"] == negated["reread_used_lost_either"] == 1
    assert negated["reread_used_empty"] == 1 and not negated["admitted"]
    assert negated["shadow_exact"] == 1 and not negated.get("shadow_lost_no")
    assert arm["confusable"]["stages"]["control_admission"] == 1
    names = arm["unaddressed_controls"]["observed"]
    assert names["first_name_added"] == 3 and names["first_used_name_added"] == 2
    pair = report["paired"]["observe_vs_current"]["controls"]
    for metric, count in {
        "published": 5,
        "admitted": 2,
        "changed": 1,
        "risk": 1,
    }.items():
        assert pair["gained"][metric] == pair["lost"][metric] == count
        assert not pair["shared"].get(metric)
    assert pair["transitions"]["no_detection"]["control_admission"] == 1
    assert pair["transitions"]["control_admission"]["no_detection"] == 1
    assert report["arms"]["veto"]["controls"]["stages"] == {"no_detection": 960}


def test_only_recorded_vetoes_explain_denial_and_only_used_reads_hide_negation():
    def plan(arm, c):
        if _position(c):
            return None
        return {
            0: dict(label="none", reason="missing_initial_name"),
            1: dict(label="none", reason="conflicting_action_evidence"),
            2: dict(
                label="none",
                reason="speech_continued",
                tail="continued",
                tail_checked=True,
            ),
            3: dict(label="none", reason="low_confidence"),
            24: dict(secondary=True),
            25: dict(reads_used=0, reads_requested=0),
        }.get(c["item"])

    data = _trial(plan)
    for arm, reads in data["reads"].items():
        for read in reads:
            item = data["cases"][read["id"]]["item"]
            if item == 0:
                read["reads"][0]["text"] = "Apagá la luz"
            elif item in (24, 25):
                for obs in read["reads"]:
                    obs["text"] = "Nexa, apagá la luz"
                if item == 24:
                    shade = "Nexa, apagá la luz, no"
                    read["shadow"] = data["events"][arm][read["id"]]["clips"][0][
                        "shadow"
                    ] = shade
        _seal(reads, data["receipts"][arm])
    report = stages.summarize(**data)
    arm = report["arms"]["current"]
    assert arm["local_off"]["stages"] == {
        "no_detection": 60,
        "missing_name": 1,
        "conflicting_evidence": 1,
        "tail_or_age_veto": 1,
        "other_rejection": 1,
    }
    control = arm["cancelled"]["observed"]
    assert control["published"] == 2 and control["read"] == 1
    assert control["first_used_lost_both"] == control["reread_used_lost_both"] == 1
    assert control["shadow_lost_cancela"] == 1 and not control.get("shadow_lost_no")


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["cases"].popitem(),
        lambda d: d["cases"]["blind-40-012-0"].update(text="Nexa, apagá la luz"),
        lambda d: d["events"].pop("observe"),
        lambda d: d["events"]["current"].popitem(),
        lambda d: d["events"]["current"]["blind-40-000-0"].update(detected=False),
        lambda d: d["reads"]["current"].reverse(),
        lambda d: d["receipts"]["current"].pop(),
        lambda d: d["receipts"]["current"][0].update(admitted=1),
        lambda d: d["receipts"]["current"][0].update(multi_rate_gate=CANARY),
        lambda d: d["receipts"]["current"][0].update(reads_used=0),
        lambda d: d["receipts"]["current"][0].update(input_sha256=[0] * 32),
        lambda d: d.update(initial="off_on"),
        lambda d: d.update(profile="turn_on"),
    ],
)
def test_inconsistent_inventory_and_receipts_are_rejected(change):
    data = _trial(lambda a, c: {} if not c["item"] and not c["voice_index"] else None)
    change(data)
    with pytest.raises(Invalid, match="^addressed_stages$"):
        stages.summarize(**data)


@pytest.mark.parametrize("change", ["text", "time"])
def test_resealing_cannot_change_turbo_on_the_same_interval_even_across_paths(change):
    data = _trial(
        lambda a, c: dict(secondary=a != "current") if not c["item"] else None
    )
    assert (
        stages.summarize(**data)["arms"]["observe"]["off_literal"]["observed"][
            "first_full_hit"
        ]
        == 16
    )
    altered = deepcopy(data["reads"]["observe"])
    if change == "text":
        altered[0]["reads"][1]["text"] = CANARY
    else:
        altered[0]["reread_ms"] += 1
    data["reads"]["observe"] = altered
    _seal(altered, data["receipts"]["observe"])
    with pytest.raises(Invalid, match="^addressed_stages$"):
        stages.summarize(**data)
