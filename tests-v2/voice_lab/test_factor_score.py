"""FA1-S. Full manifest doubles, synthetic strings and exact factorial identities."""

import json
from copy import deepcopy
from itertools import permutations, product

import factor_score as score
import pytest
from test_sherpa_score import manifest


def bank(split="tune"):
    cases = manifest(split)
    return cases, {key: [] for key in cases}


def reading(text, **updates):
    return (
        dict(text=text, compression_ratio=1.0, no_speech_prob=0.05, avg_logprob=-0.2)
        | updates
    )


def cube(before="", after=None):
    cut = {code: reading(before) for code in score.CELLS}
    if after is not None:
        cut["111"] = reading(after)
    return cut


@pytest.mark.parametrize(
    "split,waves,controls,local,explicit,room",
    [
        ("tune", 348, 246, 6, 6, 12),
        ("guard", 576, 576, 0, 0, 0),
        ("holdout", 280, 160, 8, 8, 8),
    ],
)
def test_missing_waves_never_create_attempts_or_empty_agreements(
    split, waves, controls, local, explicit, room
):
    report = score.summarize(*bank(split))
    assert report["split"] == split
    cov = report["coverage"]
    assert cov["all"]["no_cut"] == waves
    assert cov["controls"]["waves"] == controls
    assert [cov[k]["waves"] for k in score.OFF] == [local, explicit, room]
    assert report["filters"]["first"]["empty"]["counts"] == [0] * 8
    assert report["filters"]["clips"]["accepted"]["counts"] == [0] * 8
    for view in ("raw", "filtered"):
        assert report[view]["all"]["no_words"]["counts"] == [0] * 8
        assert report[view]["all"]["wer"]["with_cut_pct"] == [None] * 8
        assert report[view]["controls"]["wer"]["all_pct"] == [100] * 8
        if split == "guard":
            assert report[view]["requests"]["wer"]["all_pct"] == [None] * 8
    json.dumps(report, allow_nan=False)


def test_switch_direction_name_induction_and_loss_in_different_waves():
    cases, data = bank()
    a, b, c, d, e, _ = score._groups(cases)["off_here"]
    exact = "NEXA apaga la LUZ!"
    data[a] = [cube(exact, "Nexa, prendé la luz")]
    data[b] = [cube("Apagá la luz", exact)]
    data[c] = [cube("", "Nexa")]
    data[d] = [cube("", "Nexa prendé")]
    data[e] = [cube("", "Nexa no apagues la luz"), cube("", exact)]
    data["tune-0-004-0"] = [cube("", "Nexa apagá")]
    data["tune-0-007-0"] = [cube("", "Nexa prendé")]
    report = score.summarize(cases, data)
    assert report["raw"] == report["filtered"]
    local = report["filtered"]["off_here"]
    assert local["named_direction"]["direct"] == dict(gained=1, lost=1, delta=0)
    assert local["exact_text"]["direct"] == dict(gained=1, lost=1, delta=0)
    assert local["initial_nexa"]["direct"]["gained"] == 4
    assert local["new_name_direct"] == dict(
        named_direction=1, name_without_hit=3, named_opposite=1
    )
    assert local["named_opposite"]["direct"]["gained"] == 2
    assert local["named_direction"]["counts"][-1] == 1
    assert report["filtered"]["off_escritorio"]["named_direction"]["counts"][-1] == 1
    assert report["filtered"]["off_escritorio"]["exact_text"]["counts"][-1] == 0
    assert report["filtered"]["room_off"]["named_opposite"]["counts"][-1] == 1


def test_first_wer_rejection_is_deletion_even_when_later_cut_is_exact():
    cases, data = bank()
    key = "tune-0-001-0"
    first = cube("Nexa", cases[key]["text"])
    first["111"]["avg_logprob"] = -1.2
    data[key] = [first, cube(cases[key]["text"])]
    report = score.summarize(cases, data)
    coverage = report["coverage"]["off_here"]
    assert (coverage["with_cut"], coverage["no_cut"], coverage["ref_words"]) == (
        1,
        5,
        24,
    )
    raw = report["raw"]["off_here"]
    assert raw["word_errors"]["direct"] == dict(more=0, fewer=1, delta=-3)
    assert raw["wer"]["with_cut_pct"] == [75] * 7 + [0]
    assert raw["wer"]["all_errors"] == [23] * 7 + [20]
    projected = report["filtered"]["off_here"]
    assert projected["wer"]["all_pct"][-1] == 100
    assert projected["word_errors"]["direct"] == dict(more=1, fewer=0, delta=1)
    assert projected["named_direction"]["counts"][-1] == 0
    assert projected["no_words"]["counts"][-1] == 1
    assert report["filters"]["first"]["quality"]["counts"][-1] == 1
    assert report["filters"]["clips"]["accepted"]["counts"][-1] == 1


def test_quote_and_negated_controls_include_later_exposures_once_per_wave():
    cases, data = bank("guard")
    key = "guard-0-008-0"
    first = cube("Nexa no prendas la luz")
    second = cube("No dije nada", "Nexa prendé la luz")
    third = cube("No", "Nexa prendé y apagá")
    third["111"]["no_speech_prob"] = 0.9
    data[key] = [first, second, third]
    report = score.summarize(cases, data)
    assert report["coverage"]["controls"]["no_cut"] == 575
    for group in ("controls", "quote", "negated"):
        for view, count in (("raw", 2), ("filtered", 1)):
            risk = report[view][group]
            assert risk["exposed"]["counts"][-1] == 0
            assert risk["any_exposed"]["direct"] == dict(gained=1, lost=0, delta=1)
            assert risk["later_exposure_only"]["counts"][-1] == 1
            assert risk["by_cut"]["exposed"]["counts"][-1] == count
    assert report["filtered"]["negated"]["any_negation_lost"]["counts"][-1] == 1


def test_negative_multiplicity_and_a_hallucinated_name_are_separate():
    cases, data = bank("holdout")
    key = "holdout-0-016-0"
    data[key] = [cube("", "Nexa no prendas la luz")]
    data["holdout-0-025-0"] = [cube("", "Nexa, encendé")]
    r = score.summarize(cases, data)["filtered"]
    assert r["negated"]["negation_dropped"]["counts"] == [0] * 7 + [1]
    assert r["negated"]["negation_lost"]["counts"] == [0] * 8
    assert r["without_name"]["initial_nexa"]["direct"]["gained"] == 1
    assert r["unaddressed"]["any_exposed"]["direct"]["gained"] == 1
    assert r["negated"]["any_exposed"]["counts"][-1] == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", "empty"),
        ("\ufeff \u0085\n", "empty"),
        ("\x1c", "accepted"),
        ("!", "accepted"),
        ("á" * 2048, "accepted"),
        ("á" * 2048 + "!", "quality"),
        (" " * 4097, "quality"),
    ],
)
def test_rust_unicode_and_transport_limit(text, expected):
    status = score._filter(reading(text))
    assert status[expected]
    assert sum(status[k] for k in ("quality", "empty", "accepted")) == 1


def test_readability_and_quality_are_independent_and_empty_precedes_score_failure():
    bad = score._filter(reading("\ufeff", compression_ratio=0.0))
    assert bad["empty"] and not bad["in_range"] and not bad["quality"]
    long = score._filter(reading("x" * 4097))
    assert long["quality"] and not long["readable"] and long["in_range"]
    punctuation = score._filter(reading("!!"))
    assert punctuation["readable"] and punctuation["accepted"]


@pytest.mark.parametrize(
    "field,passing,failing",
    [
        ("avg_logprob", -1.10000001, -1.100001),
        ("avg_logprob", 0.0, 1e-6),
        ("no_speech_prob", 0.0, -1e-6),
        ("no_speech_prob", 0.700000001, 0.700001),
        ("compression_ratio", 0.099999999, 0.099999),
        ("compression_ratio", 2.40000001, 2.400001),
    ],
)
def test_f32_bounds(field, passing, failing):
    assert score._filter(reading("uno", **{field: passing}))["accepted"]
    status = score._filter(reading("uno", **{field: failing}))
    assert status["readable"] and status["quality"]


def test_all_binary_factorials_match_six_orders_and_signed_interactions():
    for y in product((0, 1), repeat=8):
        table = score._effect([[{"m": value} for value in y]], "m")
        assert table["counts"] == list(y)
        assert table["direct"]["delta"] == y[7] - y[0]
        changes = {b: 0 for b in (4, 2, 1)}
        for order in permutations((4, 2, 1)):
            cell = 0
            for bit in order:
                changes[bit] += y[cell | bit] - y[cell]
                cell |= bit
        assert table["shapley_x6"] == list(changes.values())
        assert sum(table["shapley_x6"]) == 6 * (y[7] - y[0])
        for axis, bit in enumerate((4, 2, 1)):
            diffs = [v - y[i ^ bit] for i, v in enumerate(y) if i & bit]
            assert table["marginal"][axis] == sum(diffs) / 4
            assert table["reversals"][axis] == int(-1 in diffs and 1 in diffs)
            assert table["edges"][4 * axis : 4 * axis + 4] == [
                [int(v > 0), int(v < 0)] for v in diffs
            ]
        pv0 = (y[6] - y[2]) - (y[4] - y[0])
        pv1 = (y[7] - y[3]) - (y[5] - y[1])
        ph0 = (y[5] - y[1]) - (y[4] - y[0])
        ph1 = (y[7] - y[3]) - (y[6] - y[2])
        vh0 = (y[3] - y[1]) - (y[2] - y[0])
        vh1 = (y[7] - y[5]) - (y[6] - y[4])
        assert table["interactions"] == [pv0, pv1, ph0, ph1, vh0, vh1, pv1 - pv0]


def test_hotwords_alone_add_a_name_and_padding_plus_vad_supply_the_verb():
    cases, data = bank()
    cut = {}
    for code in reversed(score.CELLS):
        text = "Nexa " if code[2] == "1" else ""
        if code[:2] == "11":
            text += "apagá"
        cut[code] = reading(text)
    data["tune-0-001-0"] = [cut]
    report = score.summarize(cases, data)
    local = report["filtered"]["off_here"]
    assert local["initial_nexa"]["marginal"] == [0, 0, 1]
    assert local["same_direction"]["marginal"] == [0.5, 0.5, 0]
    assert local["same_direction"]["interactions"] == [1, 1, 0, 0, 0, 0, 0]
    assert local["named_direction"]["counts"] == [0] * 7 + [1]
    assert local["named_direction"]["marginal"] == [0.25] * 3
    assert local["named_direction"]["shapley_x6"] == [2, 2, 2]
    assert local["named_direction"]["interactions"] == [0, 1, 0, 1, 0, 1, 1]
    assert report["order"]["edges"][0] == ["000", "100"]
    assert report["order"]["edges"][-1] == ["110", "111"]


@pytest.mark.parametrize(
    "item",
    [
        "case_order",
        "wrong_ref",
        "duplicate_wave",
        "wrong_room",
        "missing",
        "extra",
        "order",
        "tuple",
        "too_many",
        "missing_code",
        "extra_code",
        "wrong_key_type",
        "late_extra",
        "bad_text",
        "invalid_utf8",
        "missing_score",
        "bool",
        "int",
        "nan",
        "infinite",
        "overflow",
    ],
)
def test_reject_malformed_manifest_or_grid_without_exposing_text(item):
    cases, data = bank()
    k, other = list(cases)[:2]
    cut = cube("fixture-secret")
    data[k] = [cube(), cut]
    read = cut["101"]
    match item:
        case "case_order":
            cases = dict(reversed(cases.items()))
        case "wrong_ref":
            cases[k]["text"] = "fixture-secret"
        case "duplicate_wave":
            cases[k]["sha256"] = cases[other]["sha256"]
        case "wrong_room":
            cases[k]["room"] = "fixture-secret"
        case "missing":
            del data[other]
        case "extra":
            data["fixture-secret"] = []
        case "order":
            data = dict(reversed(data.items()))
        case "tuple":
            data[k] = tuple(data[k])
        case "too_many":
            data[k] = [cut] * 7
        case "missing_code":
            del cut["110"]
        case "extra_code":
            cut["0101"] = read
        case "wrong_key_type":
            cut[0] = cut.pop("000")
        case "late_extra":
            read["id"] = "fixture-secret"
        case "bad_text":
            read["text"] = None
        case "invalid_utf8":
            read["text"] = "fixture-secret\ud800"
        case "missing_score":
            del read["avg_logprob"]
        case _:
            read["compression_ratio"] = 0.0
            read["no_speech_prob"] = {
                "bool": False,
                "int": 0,
                "nan": float("nan"),
                "infinite": float("inf"),
                "overflow": 1e80,
            }[item]
    with pytest.raises(ValueError) as e:
        score.summarize(cases, data)
    assert "fixture-secret" not in str(e.value) and k not in str(e.value)


def test_output_is_deterministic_aggregate_only_even_when_all_views_differ():
    cases, data = bank("holdout")
    for key in cases:
        cut = cube()
        for i, r in enumerate(cut.values()):
            r["text"] = "privatefixtureword " * i
        data[key] = [cut]
    before = deepcopy((cases, data))
    report = score.summarize(cases, data)
    assert before == (cases, data)
    assert report == score.summarize(*before)
    encoded = json.dumps(report, allow_nan=False, separators=(",", ":"))
    assert "privatefixtureword" not in encoded and all(k not in encoded for k in cases)
    assert all(case["sha256"] not in encoded for case in cases.values())
    assert report["filters"]["clips"]["accepted"]["counts"] == [0] + [280] * 7
    assert report["coverage"]["all"]["with_cut"] == 280
    assert report["raw"]["off_here"]["wer"]["with_cut_pct"][-1] > 100


def test_an_exposure_can_move_between_cuts_without_adding_a_wave():
    cases, data = bank("guard")
    key = "guard-0-008-0"
    data[key] = [cube("Nexa apagá", ""), cube("", "Nexa prendé")]
    risk = score.summarize(cases, data)["filtered"]["quote"]
    assert risk["any_exposed"]["direct"] == dict(gained=0, lost=0, delta=0)
    assert risk["exposed"]["direct"] == dict(gained=0, lost=1, delta=-1)
    assert risk["later_exposure_only"]["direct"] == dict(gained=1, lost=0, delta=1)
    assert risk["by_cut"]["exposed"]["direct"] == dict(gained=1, lost=1, delta=0)
