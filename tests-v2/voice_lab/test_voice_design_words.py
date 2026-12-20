"""VD54-W. Synthetic words and opaque sample sentinels only."""

from itertools import product
import json

import pytest

from experiment import Invalid
import voice_design_matrix as matrix
import voice_design_words as score


@pytest.fixture
def slots():
    # Explicit order, independent of the scorer. Even truth-testing a waveform
    # would be incorrect. Only its presence in the verified adapter matters.
    orders = ("forward", "reverse")
    profiles = ("near", "far")
    return [
        (
            case.copy(),
            order,
            profile,
            object(),
            dict(profile=profile, status="ok", native_status="ok"),
        )
        for order, case, profile in product(orders, matrix.cases(), profiles)
    ]


def _fail(slots, i, status):
    case, order, profile, _, marks = slots[i]
    native = "ok" if status.startswith("vd54_") else status
    slots[i] = (
        case,
        order,
        profile,
        None,
        dict(marks, status=status, native_status=native),
    )


def test_perfect_grid_preserves_every_slot_and_all_controls(slots):
    refs = [s[0]["text"] for s in slots]
    report = score.report(tuple(slots), refs, refs.copy())
    assert report["schema"] == "nexa-vd54-words-v1"
    assert report["matrix_sha256"] == matrix.MATRIX_SHA256
    assert report["synthetic_only"]
    assert not report["independent_validation"]
    assert not report["physical_actions_measured"]
    assert not report["production_authorized_by_report"]
    total = report["overall"]
    assert total["readable"] == total["n"] == total["coverage"]["both"] == 480
    assert total["left"] == total["right"]
    row = total["left"]["all"]
    assert row == total["left"]["delivered"] == total["left"]["common"]
    assert row["reference_words"] == 2668
    assert row["word_errors"] == row["wer_pct"] == 0 and row["exact"] == 480
    assert row["named_reference"] == row["initial_nexa_correct"] == 408
    assert row["initial_nexa_without_address"] == row["missed_initial_nexa"] == 0
    assert row["reference_no"] == 52 and row["reference_cancela"] == 20
    assert row["lost_either"] == 0
    assert row["switch_reference"] == row["direction_same"] == 132
    assert row["literal_intent"] == row["literal_switch"] == 132
    assert row["control_as_switch"] == row["other_request_as_switch"] == 0
    assert total["paired"]["all"]["literal_intent"]["both"] == 132
    for key, expected in {
        "by_split": {"design": 160, "evaluation": 320},
        "by_order": {"forward": 240, "reverse": 240},
        "by_profile": {"near": 240, "far": 240},
        "by_voice": {"v0": 160, "v1": 160, "v2": 160},
        "by_cohort": {"control": 240, "variant": 144, "reference": 96},
        "groups": dict(
            requests=240,
            controls=240,
            switches=132,
            local_off=48,
            local_on=24,
            room_on=36,
            room_off=24,
            off_literal=8,
        ),
    }.items():
        assert {k: v["n"] for k, v in report[key].items()} == expected
    assert report["by_family"]["quoted"]["n"] == 24
    assert sum(c["n"] for c in report["by_family"].values()) == 480
    for split, n in [("design", 40), ("evaluation", 80)]:
        for order, profile in product(("forward", "reverse"), ("near", "far")):
            assert report["by_condition"][split][order][profile]["n"] == n
    empty = report["groups_by_split"]["design"]["off_literal"]["left"]["all"]
    assert empty["n"] == 0 and empty["wer_pct"] is None
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert all(
        s[0][k] not in payload for s in slots for k in ("text", "instruction", "id")
    )


def test_absent_empty_failed_and_common_word_weighted_pairs(slots):
    for i in (0, 1):
        _fail(slots, i, "truncated")
    _fail(slots, 2, "vd54_no_activity")
    left, right = [None] * 480, [None] * 480
    # Four and five reference words. A miss on the shorter phrase costs
    # one word, losing the other whole phrase costs five.
    left[82], right[82] = slots[82][0]["text"], "Nexa, prendé la luz"
    left[106], right[106] = "", slots[106][0]["text"]
    left[83], right[479] = slots[83][0]["text"], "hipotesisexclusiva"
    report = score.report(slots, left, right)
    assert "hipotesisexclusiva" not in json.dumps(report)
    cell = report["overall"]
    assert cell["n"] == 480 and cell["failed"] == 3 and cell["readable"] == 477
    assert cell["status"] == dict(ok=477, truncated=2, vd54_no_activity=1)
    assert cell["coverage"] == dict(both=2, left_only=1, right_only=1, neither=473)
    for side in ("left", "right"):
        column = cell[side]
        assert column["missing"] == 474
        assert column["all"]["reference_words"] == 2668
        assert column["delivered"]["n"] == 3
        assert column["common"]["n"] == 2 and column["common"]["reference_words"] == 9
    assert cell["left"]["all"]["word_errors"] == 2668 - 8
    assert cell["left"]["delivered"]["empty"] == 1
    assert cell["right"]["delivered"]["empty"] == 0
    assert cell["left"]["common"]["wer_pct"] == 55.56
    assert cell["right"]["common"]["wer_pct"] == 11.11
    pair = cell["paired"]["common"]
    assert pair["n"] == 2 and pair["fewer_errors"] == pair["more_errors"] == 1
    assert (
        pair["exact"]
        == pair["literal_intent"]
        == dict(both=0, gained=1, lost=1, neither=0)
    )
    assert pair["direction_opposite"]["gained"] == 1
    assert cell["paired"]["all"]["exact"]["lost"] == 2
    assert (
        report["by_condition"]["evaluation"]["reverse"]["far"]["coverage"]["right_only"]
        == 1
    )
    design = report["by_split"]["design"]
    assert design["left"]["all"]["wer_pct"] == 100
    assert design["left"]["delivered"]["wer_pct"] is None
    assert design["paired"]["common"]["n"] == 0


def test_control_exposures_corrections_and_initial_name_are_distinct(slots):
    left, right = [None] * 480, [None] * 480
    for i in (120, 128, 136, 140, 142, 96):
        left[i] = slots[i][0]["text"]
        right[i] = "Nexa, apagá la luz"
    right[136] = "Nexa, no apagues la luz"
    right[142] = "Nexa, prendé el escritorio, cancelá"
    result = score.report(slots, left, right)
    controls = result["groups"]["controls"]
    obs = controls["right"]["delivered"]
    assert obs["n"] == 5 and obs["control_as_switch"] == 3
    assert obs["reference_no"] == obs["reference_cancela"] == 2
    assert obs["reference_either"] == 3 and obs["reference_both"] == 1
    assert obs["lost_both"] == obs["lost_either"] == 1
    assert obs["initial_nexa_without_address"] == 2
    assert obs["initial_nexa_correct"] == 3
    assert controls["paired"]["common"]["control_as_switch"]["gained"] == 3
    assert controls["paired"]["common"]["lost_both"]["gained"] == 1
    assert result["by_family"]["query"]["right"]["all"]["other_request_as_switch"] == 1
    assert result["overall"]["left"]["all"]["lost_either"] > 0
    assert result["overall"]["left"]["delivered"]["lost_either"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, no apagá la luz",
        "Nexa, apagá la luz, cancelá",
        "Nexa, apagá la luz, mejor no",
        "Nexa, pagá la luz",
        "Nexa, apagá la",
        "Nexa, apagá el aire",
        "Nexa, apagá la luz mañana",
        "Nexa, ¿quién apagó la luz?",
        "Nexo apagá la luz",
        "Uh, Nexa, apagá la luz",
        "La tele dice Nexa, apagá la luz",
        "«Nexa, apagá la luz»",
        'Nexa, "apagá la luz"',
        "Nexa, apagá la luz y encendé el escritorio",
    ],
)
def test_literal_requires_whole_positive_named_phrase(text):
    row = score._score(matrix.cases()[41], text)
    assert row["literal_switch"] == row["literal_intent"] == 0


def test_polarity_and_object_are_separate_from_word_errors():
    case = matrix.cases()[41]
    assert score._score(case, "NEXA, APAGA LA LUZ!")["exact"] == 1
    assert score._score(matrix.cases()[46], "Nexa, poné la luz al 40%")["exact"] == 1
    assert score._score(case, "“Nexa apagá la luz”")["exact"] == 1
    assert score._score(case, "Nexa, no apagues la luz")["direction_same"] == 1
    assert score._score(case, "Nexa apaga o prende")["direction_conflict"] == 1
    assert score._score(case, "Nexa paga la luz")["direction_missing"] == 1
    assert score._score(case, "Nexa encendé la luz")["direction_opposite"] == 1
    assert (
        score._score(case, "Nexa apagame la luz del escritorio")["literal_intent"] == 1
    )
    wrong = score._score(case, "Nexa apagá el escritorio")
    assert wrong["direction_same"] == wrong["wrong_object"] == 1
    assert wrong["literal_intent"] == 0
    assert (
        score._score(matrix.cases()[57], "Nexa ¿me prendés el escritorio?")[
            "literal_intent"
        ]
        == 1
    )


@pytest.mark.parametrize("value", [False, b"read", 42, "a\0b", "ñ" * 2049, "\ud800"])
@pytest.mark.parametrize("side", [0, 1])
def test_reject_malformed_read_without_echo(slots, value, side):
    readers = [[None] * 480, [None] * 480]
    readers[side][-1] = value
    with pytest.raises(Invalid, match="^vd54w_read$"):
        score.report(slots, *readers)


@pytest.mark.parametrize(
    "status", ["silent", "truncated", "vd54_no_baseband", "vd54_saturation"]
)
def test_even_an_empty_delivery_requires_readable_audio(slots, status):
    left, right = [None] * 480, [None] * 480
    _fail(slots, 0, status)
    for reader in (left, right):
        reader[0] = ""
        with pytest.raises(Invalid, match="^vd54w_read$"):
            score.report(slots, left, right)
        reader[0] = None


def test_reject_shortened_or_displaced_columns(slots):
    blank = [None] * 480
    for args in [
        (slots[:-1], blank, blank),
        (slots, blank[1:], blank),
        (slots, blank, blank + [None]),
        (slots, tuple(blank), blank),
    ]:
        with pytest.raises(Invalid, match="^vd54w_population$"):
            score.report(*args)
    for i in (1, 2, 240):
        changed = slots.copy()
        changed[0], changed[i] = changed[i], changed[0]
        with pytest.raises(Invalid, match="^vd54w_binding$"):
            score.report(changed, blank, blank)
    slots[0][0]["request"] = 1
    with pytest.raises(Invalid, match="^vd54w_binding$"):
        score.report(slots, blank, blank)


@pytest.mark.parametrize(
    "change,code",
    [
        (dict(profile="far"), "binding"),
        (dict(status="unknown"), "status"),
        (dict(native_status="silent"), "status"),
        (dict(status="vd54_saturation"), "status"),
    ],
)
def test_reject_inconsistent_marks(slots, change, code):
    slots[0][-1].update(change)
    with pytest.raises(Invalid, match=f"^vd54w_{code}$"):
        score.report(slots, [None] * 480, [None] * 480)


def test_all_synthesis_failed_preserves_coverage_without_observed_loss(slots):
    for i in range(480):
        _fail(slots, i, "silent")
    report = score.report(slots, [None] * 480, [None] * 480)
    total = report["overall"]
    assert total["readable"] == sum(total["coverage"].values()) == 0
    assert total["failed"] == 480 and total["status"] == {"silent": 480}
    assert total["left"]["all"]["wer_pct"] == 100
    assert total["left"]["all"]["word_errors"] == 2668
    assert total["left"]["missing"] == total["right"]["missing"] == 0
    assert total["paired"]["all"]["equal_errors"] == 480
    assert total["paired"]["common"]["n"] == 0
    assert total["right"]["delivered"]["wer_pct"] is None
    assert total["right"]["delivered"]["lost_either"] == 0


def test_match_voices_by_script_order_and_profile_and_count_payment_confusion(slots):
    left, right = [None] * 480, [None] * 480
    # A mixer failure for v1 on the far channel still has a v2 partner.
    _fail(slots, 83, "vd54_no_baseband")
    left[163] = slots[163][0]["text"]
    # These two equal scripts belong to different native orders.
    left[84] = left[404] = slots[84][0]["text"]
    left[82], left[162] = "Nexa pagá la luz", slots[162][0]["text"]
    left[132], left[212] = "Nexa apagá la luz", slots[212][0]["text"]
    right[82], right[162] = left[162], left[82]
    report = score.report(slots, left, right)
    obs = report["overall"]["left"]["delivered"]
    assert obs["reference_apaga"] == 3 and obs["reference_paga"] == 2
    assert obs["apaga_to_paga"] == obs["paga_to_apaga"] == 1
    assert report["by_family"]["payment"]["left"]["all"]["control_as_switch"] == 1
    assert report["overall"]["paired"]["common"]["apaga_to_paga"]["lost"] == 1
    assert report["overall"]["paired"]["common"]["apaga_to_paga"]["gained"] == 1
    voices = report["v1_to_v2"]
    assert voices["n"] == 160
    assert voices["readable"] == dict(neither=0, v1_only=0, v2_only=1, both=159)
    assert voices["left"]["coverage"] == dict(neither=155, v1_only=1, v2_only=2, both=2)
    pair = voices["left"]["paired"]
    assert pair["all"]["n"] == 160 and pair["common"]["n"] == 2
    assert pair["common"]["exact"]["gained"] == 2
    assert pair["common"]["paga_to_apaga"]["lost"] == 1
    assert voices["right"]["paired"]["common"]["exact"]["lost"] == 1
    # Seeing both terms is neither direction of word replacement.
    row = score._score(slots[132][0], "Nexa pagá, digo, apagá la luz")
    assert row["paga_to_apaga"] == row["literal_switch"] == 0
