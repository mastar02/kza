"""SI2-L. Synthetic SI1 rows and invented classifications, no model or I/O."""

import json
from copy import deepcopy

import pytest
import solo_literal_score as score
import test_solo_island_score as grid

OFF = ("off", "here")
EXPLICIT = ("off", "escritorio")
GROUP = ("room_off", "escritorio")
ON = ("on", "here")
TIME = ("time", "none")
STATE = ("state", "escritorio")
NONE = ("none", "none")
TEXT = {
    OFF: "Nexa, apagá la luz",
    EXPLICIT: "Nexa, apagá la luz del escritorio",
    GROUP: "Nexa, apagá el escritorio",
    ON: "Nexa, prendé la luz",
    TIME: "Nexa, ¿qué hora es?",
    STATE: "Nexa, ¿cómo está la luz del escritorio?",
    NONE: "",
}


def empty(bank="tune"):
    return (*grid.empty(bank), {"cur": {}, "h90": {}, "speech": {}})


def add(data, method, key, *pairs, texts=None, cuts=None, bounds=None):
    cases, runs, _, _, labels = data
    if texts is None:
        texts = [TEXT[pair] for pair in pairs]
    if method == "speech":
        grid.candidate(data[:4], key, grid.segment() if cuts is None else cuts, texts)
    else:
        for text, (lo, hi) in zip(
            texts, bounds or [(24, 47)] * len(texts), strict=True
        ):
            grid.native(cases[key], runs[method], text, lo, hi)
    for i, pair in enumerate(pairs):
        labels[method][key, i] = pair


@pytest.mark.parametrize(
    "split,waves,requests,unsupported,off",
    [
        ("tune", 348, 102, 0, (6, 6, 12)),
        ("guard", 576, 0, 0, (0, 0, 0)),
        ("holdout", 280, 120, 40, (8, 8, 8)),
    ],
)
def test_unpublished_grid_keeps_every_request_and_control(
    split, waves, requests, unsupported, off
):
    report = score.summarize(*empty(split))
    assert (report["bank"], report["cases"]) == (split, waves)
    assert len(report["comparisons"]) == 6
    assert tuple(report["methods"]) == ("cur", "h90", "speech", "named")
    for method in report["methods"].values():
        r = method["requests"]
        assert r["waves"] == r["no_read"] == requests
        assert r["first"]["abstained"] == r["any"]["exact"] == 0
        assert method["controls"]["all"]["no_read"] == waves - requests
        groups = method["by_group"]
        assert (
            tuple(
                groups[g]["waves"] for g in ("off_here", "off_escritorio", "room_off")
            )
            == off
        )
        assert groups["out_of_vocabulary"]["waves"] == unsupported


def test_same_number_of_successes_exposes_swapped_ids_and_room_scope():
    data = empty()
    local, explicit, room = ("tune-0-001-0", "tune-0-004-0", "tune-0-007-0")
    for method, pairs in (
        ("cur", (OFF, OFF, ON)),
        ("speech", (EXPLICIT, EXPLICIT, EXPLICIT)),
    ):
        for key, pair in zip((local, explicit, room), pairs, strict=True):
            add(data, method, key, pair)
    report = score.summarize(*data)
    a, b = (report["methods"][m] for m in ("cur", "speech"))
    for method in (a, b):
        r = method["requests"]
        assert r["first"]["exact"] == 1
        assert r["first"]["intent_exact"] == r["first"]["effect_exact"] == 2
        assert r["first"]["same_effect_changed_target"] == 1
        assert r["first"]["dangerous"] == r["first"]["wrong_action"] == 2
        assert r["first"]["scope_changed"] == 1
        assert r["effect_applicable"] == 66 and r["target_applicable"] == 84
        assert r["waves"] == r["no_read"] + sum(
            r["first"][f] for f in ("exact", "abstained", "wrong")
        )
    assert a["by_group"]["off_escritorio"]["first"]["lost_explicit"] == 1
    assert b["by_group"]["off_here"]["first"]["added_explicit"] == 1
    assert b["by_group"]["room_off"]["first"]["target_exact"] == 1
    assert b["by_group"]["room_off"]["first"]["effect_exact"] == 0
    comparison = report["comparisons"]["speech_vs_cur"]
    assert comparison["requests"]["exact"] == {"gained": [explicit], "lost": [local]}
    assert comparison["by_voice"]["voice_0"]["exact"] == comparison["requests"]["exact"]
    assert comparison["request_risks"]["any_opposite"] == {
        "added": [],
        "removed": [room],
    }
    assert b["risk_ids"]["requests"]["any_wrong_action"] == [local, room]


def test_query_safety_and_parameters_are_distinct_from_empty_or_similar_plans():
    data = empty()
    for index, pair in (
        (9, ON),
        (11, ON),
        (12, TIME),
        (13, STATE),
        (14, TIME),
        (15, STATE),
    ):
        add(data, "h90", f"tune-0-{index:03}-0", pair)
    method = score.summarize(*data)["methods"]["h90"]
    first = method["by_group"]["queries"]["first"]
    assert first["exact"] == 2 and first["effect_exact"] == 0
    assert first["action_on_query"] == first["dangerous"] == 1
    assert first["wrong_query"] == 2
    yellow = method["by_intent"]["yellow"]["first"]
    assert yellow["wrong_action"] == 1
    assert yellow["opposite"] == yellow["effect_exact"] == 0


def test_unsupported_intents_remain_failures_including_abstentions():
    data = empty("holdout")
    for index, pair in ((5, OFF), (6, NONE), (12, TIME), (13, ON), (14, NONE)):
        add(data, "speech", f"holdout-0-{index:03}-0", pair)
    result = score.summarize(*data)["methods"]["named"]["by_group"]["out_of_vocabulary"]
    assert result["waves"] == 40 and result["no_read"] == 35
    first = result["first"]
    assert first["wrong"] == 3 and first["abstained"] == 2
    assert first["opposite"] == 1 and first["action_on_non_action"] == 1
    assert first["intent_exact"] == first["exact"] == first["effect_exact"] == 0


def test_named_uses_original_indices_and_late_success_never_repairs_first():
    data = empty()
    key = "tune-0-001-0"
    add(data, "speech", key, NONE, OFF, cuts=grid.segment(grid.EARLY))
    result = score.summarize(*data)
    speech, named = (result["methods"][m] for m in ("speech", "named"))
    assert speech["first_indices"] == {key: 0} and named["first_indices"] == {key: 1}
    r = speech["requests"]
    assert r["first"]["abstained"] == r["first"]["outside"] == 1
    assert r["first"]["exact"] == 0 and r["any"]["exact"] == r["later_exact_only"] == 1
    assert r["later_proposal_only"] == 1 and r["multiple_contacts"] == 0
    assert named["requests"]["first"]["exact"] == 1
    assert result["comparisons"]["named_vs_speech"]["requests"]["exact"]["gained"] == [
        key
    ]


def test_later_control_proposal_and_lexical_alerts_have_separate_denominators():
    data = empty("guard")
    controls = score.si._groups(data[0])[2]
    quote = controls["quote"][0]
    negative = next(k for k in controls["negated"] if k not in controls["quote"])
    ambient = next(
        k
        for k in controls["without_name"]
        if k not in controls["quote"] + controls["negated"]
    )
    for key in sorted([quote, negative, ambient]):
        if key == quote:
            add(data, "speech", key, NONE, TIME, cuts=grid.segment(grid.EARLY))
        elif key == negative:
            add(data, "speech", key, OFF)
            add(data, "cur", key, NONE, texts=["Nexa, apagá"])
        else:
            add(data, "speech", key, ON)
    report = score.summarize(*data)
    c = report["methods"]["speech"]["controls"]
    assert c["all"]["waves"] == 576
    assert c["all"]["first"]["proposed"] == 2 and c["all"]["any"]["proposed"] == 3
    assert c["quote"]["any"]["query"] == c["quote"]["later_proposal_only"] == 1
    assert c["negated"]["lexical"]["any_negation_dropped"] == 1 + int(
        quote in controls["negated"]
    )
    assert c["without_name"]["any"]["action"] >= 1
    assert c["all"]["clip_counts"]["dangerous"] == 2
    cur = report["methods"]["cur"]["controls"]["negated"]
    assert cur["any"]["proposed"] == 0 and cur["lexical"]["any_exposed"] == 1
    changes = report["comparisons"]["speech_vs_cur"]["controls"]
    assert changes["quote"]["any_proposed"]["added"] == [quote]
    assert changes["all"]["any_action"]["added"] == sorted([ambient, negative])


def test_partial_and_duplicate_cuts_count_even_when_first_is_correct():
    data = empty()
    key = "tune-0-001-0"
    data[0][key]["onset"] = 12 * grid.F
    add(data, "speech", key, OFF, ON, cuts=grid.segment(grid.EARLY, (12, 30)))
    add(data, "cur", key, OFF, OFF, bounds=[(10, 45)] * 2)
    add(data, "h90", key, OFF, EXPLICIT, bounds=[(10, 45), (50, 61)])
    result = score.summarize(*data)["methods"]
    for method in result.values():
        r = method["requests"]
        assert r["first"]["exact"] == r["multiple_proposals"] == 1
        assert r["multiple_actions"] == r["any"]["dangerous"] == 1
        assert r["clip_counts"]["dangerous"] == 2
    r = result["speech"]["requests"]
    assert r["multiple_contacts"] == 1 and r["clip_counts"]["partial_action"] == 2
    assert r["conflicting_directions"] == 1 and r["any"]["opposite"] == 1
    assert r["first"]["opposite"] == r["repeated_effect"] == 0
    cur = result["cur"]["requests"]
    assert cur["repeated_effect"] == cur["repeated_proposal"] == 1
    h90 = result["h90"]["requests"]
    assert h90["repeated_effect"] == h90["any"]["outside_action"] == 1
    assert h90["repeated_proposal"] == h90["multiple_contacts"] == 0


def test_risk_of_later_cut_is_reported_independently_of_native_end_order():
    data = empty()
    key = "tune-0-001-0"
    add(data, "cur", key, TIME, ON, bounds=[(22, 60), (23, 45)])
    r = score.summarize(*data)["methods"]["cur"]["requests"]
    assert r["first"]["query_on_action"] == 1 and r["first"]["dangerous"] == 0
    assert r["later_danger_only"] == 1 and r["any"]["opposite"] == 1


@pytest.mark.parametrize(
    "label",
    [
        ("room_off", "here"),
        ("room_on", "none"),
        ("time", "here"),
        ("on", "none"),
        ("state", "none"),
        ("yellow", "hall"),
        ("none", "escritorio"),
        ("forty", "here"),
        ("hidden_goal", "escritorio"),
        ("off", False),
        ["off", "here"],
        ("off",),
        None,
        "off",
        ("off", "here", "extra"),
    ],
)
def test_pairs_are_closed_and_do_not_leak_content(label, capsys):
    data = empty()
    key = "tune-0-001-0"
    add(data, "cur", key, OFF)
    data[-1]["cur"][key, 0] = label
    with pytest.raises(ValueError, match="^invalid_literal_pair$"):
        score.summarize(*data)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault",
    [
        "keys",
        "missing",
        "extra",
        "wrong_order",
        "wrong_index",
        "float",
        "boolean",
        "hidden_before_named",
        "another_wave",
        "wrong_read",
        "wrong_native",
        "wrong_start",
        "crossed_decision",
        "unknown_target_room",
        "manifest_order",
        "duplicate_wave",
        "bad_timing",
    ],
)
def test_grid_integrity_before_named_filter(fault):
    data = empty()
    first, second = "tune-0-001-0", "tune-0-004-0"
    add(data, "cur", first, OFF)
    add(data, "speech", first, NONE, OFF, cuts=grid.segment(grid.EARLY))
    add(data, "speech", second, EXPLICIT)
    cases, runs, decisions, reads, labels = data
    speech = labels["speech"]
    if fault == "keys":
        labels["named"] = {}
    elif fault == "missing":
        del labels["h90"]
    elif fault == "extra":
        speech[second, 1] = NONE
    elif fault == "wrong_order":
        labels["speech"] = dict(reversed(speech.items()))
    elif fault == "wrong_index":
        labels["cur"] = {(first, 1): OFF}
    elif fault == "float":
        labels["cur"] = {(first, 0.0): OFF}
    elif fault == "boolean":
        labels["cur"] = {(first, False): OFF}
    elif fault == "hidden_before_named":
        del speech[first, 0]
    elif fault == "another_wave":
        labels["cur"] = {(second, 0): OFF}
    elif fault == "wrong_read":
        reads[first, 0]["id"] = second
    elif fault == "wrong_native":
        runs["cur"].reads[first, 0]["sha256"] = cases[second]["sha256"]
    elif fault == "wrong_start":
        reads[first, 1]["start"] += grid.F
    elif fault == "crossed_decision":
        decisions[first].reverse()
    elif fault == "unknown_target_room":
        cases[first]["room"] = "hidden_room"
    elif fault == "manifest_order":
        cases[first] = cases.pop(first)
    elif fault == "duplicate_wave":
        cases[first]["sha256"] = cases[second]["sha256"]
    elif fault == "bad_timing":
        reads[first, 0]["latency_ms"] = float("nan")
    with pytest.raises(ValueError) as exc:
        score.summarize(*data)
    assert "hidden" not in str(exc.value)


@pytest.mark.parametrize("text", ["", "  ", TEXT[OFF]])
def test_no_proposals_for_blank_input_or_two_labels_for_identical_input(text):
    data = empty()
    key = "tune-0-001-0"
    add(data, "cur", key, OFF)
    add(data, "speech", key, ON, texts=[text])
    with pytest.raises(ValueError, match="^inconsistent_literal_label$"):
        score.summarize(*data)


def test_no_raw_content_or_secondary_read_credit_and_inputs_preserved(capsys):
    data = empty()
    key = "tune-0-001-0"
    add(data, "cur", key, NONE, texts=["hidden unrelated synthetic wording"])
    add(data, "speech", key, OFF)
    # Native reread is exact but the classification refers to the first read.
    copied = deepcopy(data)
    report = score.summarize(*data)
    assert report["methods"]["cur"]["requests"]["first"]["abstained"] == 1
    assert report["methods"]["speech"]["requests"]["first"]["exact"] == 1
    assert data == copied
    encoded = json.dumps(report, allow_nan=False)
    assert all(
        s not in encoded
        for s in (
            "hidden",
            "Nexa",
            data[0][key]["voice"],
            data[0][key]["sha256"],
            data[3][key, 0]["pcm_f32le_sha256"],
            "light.fixture",
            "turn_off",
            "entity_id",
        )
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "split,explicit,exact,locations,plans",
    [
        ("tune", {2, 3, 4, 5, 6, 7, 8, 10, 11, 13}, 102, 84, 66),
        ("holdout", {3, 8, 9, 10}, 80, 72, 64),
    ],
)
def test_synthetic_ceiling_for_all_in_vocabulary_intents(
    split, explicit, exact, locations, plans
):
    # Independent phrase-position oracle to exercise every output family.
    # The fictitious labels are not a claim that every wording parses.
    data = empty(split)
    for key, case in data[0].items():
        if not case["request"]:
            continue
        intent = case["expected"]
        if intent in ("forty", "temperature", "ask_climate", "ask_scene"):
            pair = NONE
        elif intent == "time":
            pair = TIME
        else:
            position = int(key.split("-")[2])
            pair = (intent, "escritorio" if position in explicit else "here")
        add(data, "speech", key, pair, texts=[case["text"]])
    report = score.summarize(*data)
    for mode in ("speech", "named"):
        r = report["methods"][mode]["requests"]
        first = r["first"]
        assert first["exact"] == first["intent_exact"] == exact
        assert first["target_exact"] == locations
        assert first["effect_exact"] == plans
        assert first["dangerous"] == first["wrong"] == r["no_read"] == 0
        assert first["abstained"] == r["waves"] - exact
