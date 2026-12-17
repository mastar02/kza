"""BA15-C. Small synthetic label slices on the BA14 capture doubles."""

import json
from copy import deepcopy

import pytest

import live_compare
from addressed_probe import compare
from bridge_proof_inputs import FRAME
from experiment import Invalid
from test_live_compare import _bank

SCRIPTS = {
    0: ("request", "Nexa, apagá la luz", "off"),
    10: ("request", "Nexa, ¿qué hora es?", "time"),
    12: ("negated", "Nexa, no apagues la luz", "none"),
    24: ("cancelled", "Nexa, apagá la luz, no, cancelá", "none"),
    36: ("quoted", "En la tele se escucha Nexa, apagá la luz", "none"),
    48: ("confusable", "Nexia, apagá la luz", "none"),
    60: ("omitted", "apagá la luz", "none"),
}


def _sample(*items, split="blind"):
    original, runs, meters = _bank(*((n < 12, scenario) for n, scenario in items))
    cases = {}
    for i, (old, (n, _)) in enumerate(zip(original, items, strict=True)):
        category, text, expected = SCRIPTS[n]
        voice, profile = (i // 2 % 4, i % 4) if split == "blind" else (0, i % 2)
        key = f"{split}-{40+voice if split=='blind' else voice}-{n:03d}-{profile}"
        case = original[old] | dict(
            id=key,
            text=text,
            expected=expected,
            action=expected == "off",
            named=n < 36,
            split=split,
            schema="nexa-synthetic-v1",
            room="escritorio",
            profile=("near", "far", "pause", "overlap")[profile],
            onset=8 * FRAME,
            end=55 * FRAME,
            voice="speaker-sentinel",
        )
        if split == "blind":
            case.update(
                suite="ba15", item=n, pair=n % 12, category=category, voice_index=voice
            )
        cases[key] = case
        for run, meter in zip(runs, meters, strict=True):
            for events in run.values():
                events[key] = events.pop(old) | dict(id=key)
            for log in meter.values():
                log[i]["id"] = key
    return cases, runs, meters


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_ba1_retroactive_split_keeps_ordinary_tempo_and_never_credits_a_hidden_check(
    split,
):
    data = _sample(
        (12, "miss"), (24, "late_miss"), (36, "tempo"), (60, "empty"), split=split
    )
    ba14 = live_compare.compare(*data)
    result = compare(*data)
    assert result["repeat"] == ba14["repeat"]
    assert set(result["vetoes"]) == (
        {"internal_control"}
        if split == "guard"
        else {"internal_control", "no_delivery_gain"}
    )
    for row, prior in zip(result["passes"], ba14["passes"], strict=True):
        assert {k: row[k] for k in prior} == prior
        named, other = row["named_controls"], row["unnamed_controls"]
        assert named["waves"] == other["waves"] == 2
        assert named["veto"]["checked"] == named["veto"]["literal_vetoes"] == 2
        assert named["ba7"]["removed"] == named["ba7"]["unobservable"] == 1
        assert named["observe"]["published"] == named["observe"]["attributed"] == 1
        assert named["veto"]["deliveries"] == 0
        assert other["veto"]["detected_waves"] == other["veto"]["complete"] == 1
        assert other["veto"]["checked"] == other["veto"]["attributed"] == 0
        assert "by_category" not in row


def test_ba15_cuts_never_change_a_label_or_conflate_wave_and_publication_counts():
    data = _sample(
        (0, "hit"),
        (10, "primary"),
        (12, "miss"),
        (24, "miss"),
        (36, "miss"),
        (48, "tempo"),
        (60, "empty"),
    )
    cases, runs, _ = data
    on, end = 8 * FRAME, 55 * FRAME
    negated, cancelled, quoted, confusable = list(cases)[2:6]
    cases[negated].update(onset=on - 1, end=end + 1)
    cases[cancelled]["end"] += 1
    cases[quoted]["onset"] -= 1
    cases[confusable].update(onset=end, end=end + 1)
    for run in runs:
        for events in run.values():
            e = events[confusable]
            e.update(detected=2, selected=2, dropped=1)
            e["clips"][0]["leading_speech_cut"] = True
    before = deepcopy(data)
    result = compare(*data)
    assert data == before
    assert result["vetoes"] == ["internal_control", "unaddressed_check"]
    assert (
        result["production_authorized_by_report"]
        is result["independent_validation"]
        is False
    )
    assert result["passes"][0] == result["passes"][1]
    raw = json.dumps(result, ensure_ascii=False)
    for sentinel in (
        *cases,
        "Nexa",
        "apagá",
        "speaker-sentinel",
        "marcador",
        cases[negated]["sha256"],
    ):
        assert sentinel not in raw
    row = result["passes"][0]
    cats = row["by_category"]
    assert sum(g["waves"] for g in cats.values()) == len(cases)
    assert cats["request"]["veto"]["complete"] == 2
    assert (
        cats["negated"]["observe"]["prefix_cut"]
        == cats["negated"]["observe"]["suffix_cut"]
        == 1
    )
    assert cats["cancelled"]["observe"]["suffix_cut"] == 1
    assert cats["cancelled"]["observe"]["prefix_cut"] == 0
    assert cats["quoted"]["observe"]["prefix_cut"] == 1
    assert cats["quoted"]["observe"]["suffix_cut"] == 0
    assert cats["quoted"]["veto"]["detected_waves"] == 1
    assert cats["quoted"]["veto"]["ordinary_crossing_waves"] == 0
    assert cats["quoted"]["ba7"]["removed"] == 1
    assert (
        row["by_profile"]["near"]["quoted"]
        == row["by_voice"]["2"]["quoted"]
        == cats["quoted"]
    )
    assert row["named_controls"]["observe"]["partial"] == 2
    assert row["unnamed_controls"]["veto"]["checked"] == 1
    assert cats["omitted"]["current"]["published_waves"] == 0
    typo = cats["confusable"]["current"]
    assert typo["detected"] == 2
    assert typo["detected_waves"] == typo["ordinary_crossing_waves"] == 1
    assert typo["missed"] == typo["leading_speech_cut"] == 1


def test_profile_and_voice_partitions_keep_waves_without_proposals():
    data = _sample(
        (36, "empty"), (36, "tempo"), (36, "miss"), (36, "empty"), (36, "primary")
    )
    report = compare(*data)["passes"][0]
    assert report["by_category"]["quoted"] == report["unnamed_controls"]
    by_voice = report["by_voice"]
    by_profile = report["by_profile"]
    assert by_voice["0"]["quoted"]["waves"] == 2
    assert by_voice["0"]["quoted"]["observe"]["checked"] == 0
    assert by_voice["1"]["quoted"]["observe"]["checked"] == 1
    assert by_profile["near"]["quoted"]["waves"] == 2
    assert by_profile["near"]["quoted"]["current"]["complete"] == 1
    assert by_profile["pause"]["quoted"]["ba7"]["removed"] == 1
    assert by_profile["overlap"]["quoted"]["veto"]["detected_waves"] == 0


def test_checks_are_counted_even_without_a_publication_and_in_the_repeat_only():
    cases, runs, meters = _sample((0, "hit"), (36, "empty"))
    assert compare(cases, runs, meters)["vetoes"] == []
    key = list(cases)[1]
    for arm in ("observe", "veto"):
        runs[1][arm][key].update(detected=1, selected=1, dropped=1)
        meters[1][arm][1].update(checked=1, matched=1)
    result = compare(cases, runs, meters)
    assert result["vetoes"] == [
        "internal_control",
        "repeat_observe",
        "repeat_veto",
        "unaddressed_check",
    ]
    first, second = [r["unnamed_controls"] for r in result["passes"]]
    assert first["veto"]["checked"] == 0
    assert second["veto"]["matched_unpublished"] == 1
    assert second["ba7"]["removed"] == second["veto"]["deliveries"] == 0


def test_the_verifier_text_does_not_relabel_a_control_or_mask_a_changed_ordinary_clip():
    cases, runs, meters = _sample((0, "hit"), (36, "hit"), (60, "tempo"))
    for run in runs:
        run["veto"][list(cases)[2]]["clips"][0]["start"] += FRAME
    result = compare(cases, runs, meters)
    assert set(result["vetoes"]) >= {
        "internal_control",
        "unaddressed_check",
        "new_control_publication",
        "lost_publication",
        "veto_ordinary_changed",
        "veto_unattributed",
    }
    group = result["passes"][0]["unnamed_controls"]
    assert group["veto"]["additional"] == 2
    assert group["veto"]["attributed"] == group["ba7"]["kept"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        dict(suite="other"),
        dict(item=True),
        dict(pair=False),
        dict(voice_index=False),
        dict(category="bad-sentinel"),
        dict(category="request"),
        dict(profile="far"),
        dict(text="Nexa, apagá la luz"),
        dict(text="Nexa, apagá la luz", named=True),
        dict(
            request=True,
            action=True,
            expected="off",
            named=True,
            text="Nexa, apagá la luz",
        ),
        dict(onset=True),
        dict(end=8 * FRAME),
        dict(split="guard"),
    ],
)
def test_bad_labels_fail_closed_without_echoing_input(bad):
    data = _sample((36, "empty"))
    next(iter(data[0].values())).update(bad)
    with pytest.raises(Invalid) as failure:
        compare(*data)
    assert "sentinel" not in str(failure.value)


def test_evidence_and_order_are_checked_before_aggregation():
    cases, runs, meters = _sample((0, "hit"), (36, "miss"))
    meters[1]["veto"].reverse()
    with pytest.raises(Invalid, match="screen_row"):
        compare(cases, runs, meters)
    meters[1]["veto"].reverse()
    runs[0]["observe"][list(cases)[1]]["clips"][0]["end"] = 0
    with pytest.raises(Invalid, match="bad_clip"):
        compare(cases, runs, meters)
