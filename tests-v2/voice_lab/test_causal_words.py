"""FT56-C. Artificial intervals and in-memory reads, without files or models."""

import json

import numpy as np
import pytest

from causal_words import report
from experiment import Invalid
from hybrid_run import encode, sha
from voice_design_matrix import cases

OFF = "Nexa, apagá la luz."
PRIVATE = "sentinela-no-publicar"


@pytest.fixture()
def bank():
    slots, column = [], []
    catalog = cases()
    for order in ("forward", "reverse"):
        for i in range(240):
            case, profile = catalog[i // 2].copy(), ("near", "far")[i % 2]
            marks = dict(
                profile=profile, wav=None, status="truncated", native_status="truncated"
            )
            wave = None
            if i // 2 not in (45, 72):
                pcm = np.full(1280, i + 1, dtype="<i2")
                wave = pcm.astype("<f4") / np.float32(32768)
                marks.update(
                    status="ok",
                    native_status="ok",
                    wav=f"{order}-{i}",
                    samples=1280,
                    active_onset=173,
                    active_end=817,
                    onset=100,
                    end=900,
                    sha256=sha(b"wav" + pcm.tobytes()),
                    pcm_sha256=sha(pcm),
                )
            slots.append((case, order, profile, wave, marks))
            column.append([] if wave is not None else None)
    return slots, column, {}


def add(bank, i, text, start=0, end=1280, *, closed=True, tokens=None, truncated=False):
    _, column, readings = bank
    key = sha(encode([i, start, end]))
    for j in (i, i + 240):
        column[j].append(dict(start=start, end=end, key=key, closed=closed))
    status = "truncated" if truncated else ("ok" if text.strip() else "empty")
    readings[key] = dict(status=status, text=text, tokens=tokens)
    return key


def test_empty_not_published_or_native_failure_are_distinct(bank):
    all_missing = report(*bank)
    assert all_missing["slots"] == 480 and all_missing["readable_slots"] == 472
    assert all_missing["synthetic_only"]
    assert not any(
        all_missing[k]
        for k in (
            "production_authorized_by_report",
            "independent_validation",
            "physical_actions_measured",
        )
    )
    for name, total, failed in [
        ("all", 240, 4),
        ("request", 120, 2),
        ("control", 120, 2),
        ("off_local", 24, 0),
        ("off_literal", 4, 0),
    ]:
        item = all_missing[name]
        assert (item["scheduled"], item["failed"]) == (total, failed)
        assert item["unpublished"] == item["readable"] == total - failed
        assert item["unpublished_active_samples"] == (total - failed) * 644
        assert item["first"]["all"]["wer_pct"] == 100.0
        assert item["first"]["delivered"]["wer_pct"] is None
        assert item["first"]["delivered"]["lost_either"] == 0
        assert item["coverage"]["union"]["n"] == item["any"]["n"] == 0
    assert all_missing["by_split"]["design"]["off_literal"]["scheduled"] == 0
    assert all_missing["by_split"]["evaluation"]["off_literal"]["scheduled"] == 4
    add(bank, 82, " ")
    first = report(*bank)["off_literal"]["first"]
    assert first["closed"] == first["delivered"]
    assert first["closed"]["empty"] == first["closed"]["n"] == 1
    assert first["closed"]["word_errors"] == 4


def test_perfect_single_reads_still_pay_four_native_omissions(bank):
    slots, column, readings = bank
    for i in range(240):
        if column[i] is not None:
            add(bank, i, slots[i][0]["text"])
    extra = sha(b"other column")
    readings[extra] = dict(status="ok", text=PRIVATE, tokens=None)
    before = encode([column, readings])
    result = report(*bank)
    assert encode([column, readings]) == before
    assert result == report(slots, column, dict(reversed(readings.items())))
    output = json.dumps(result, allow_nan=False)
    for secret in (PRIVATE, extra, "Nexa", "vd54-v", slots[0][0]["instruction"]):
        assert secret not in output
    all_ = result["all"]
    assert all_["published"] == all_["first"]["delivered"]["exact"] == 236
    assert all_["first"]["delivered"]["word_errors"] == 0
    schedule = all_["first"]["all"]
    assert (schedule["n"], schedule["reference_words"], schedule["word_errors"]) == (
        240,
        1334,
        26,
    )
    assert schedule["wer_pct"] == round(2600 / 1334, 2)
    assert schedule["named_reference"] == 204
    assert all_["coverage"]["first"] == all_["coverage"]["union"]
    assert all_["unpublished_active_samples"] == 0
    assert result["control"]["any"]["control_as_switch"] == 0
    assert result["off_literal"]["first"]["closed"]["literal_intent"] == 4
    for group in ("all", "request", "control", "off_local", "off_literal"):
        for key in ("scheduled", "failed", "readable", "published"):
            assert result[group][key] == sum(
                v[group][key] for v in result["by_split"].values()
            )


def test_open_observed_read_and_truncated_abstention_never_replace_the_first(bank):
    add(bank, 82, OFF, 0, 300, tokens=64, truncated=True)
    add(bank, 82, OFF, 300, 817, tokens=6)
    add(bank, 83, OFF, 1, 817, tokens=64, closed=False)
    add(bank, 136, OFF, 0, 320, tokens=64, truncated=True, closed=False)
    result = report(*bank)
    case = result["off_literal"]
    first, later = case["first"], case["later"]
    assert first["segments"] == 2 and first["truncated"] == first["unclosed"] == 1
    assert first["delivered"]["exact"] == first["all"]["exact"] == 1
    assert first["all"]["word_errors"] == 12
    assert first["closed"]["n"] == 0
    assert later["closed"]["exact"] == later["only"]["literal_intent"] == 1
    assert case["any"]["literal_intent"] == 2
    assert result["control"]["any"]["control_as_switch"] == 0
    assert case["coverage"]["first"]["complete"] == 1
    assert case["coverage"]["union"]["complete"] == 2


def test_later_negation_loss_is_counted_by_read_and_by_wave(bank):
    # "Nexa, apagá la luz, no, cancelá" and "Nexa, no apagues la luz".
    add(bank, 140, "Nexa, no, cancelá", 0, 223)
    add(bank, 140, OFF, 223, 351)
    add(bank, 140, OFF, 396, 592, closed=False)
    add(bank, 140, "Apagá la luz.", 592, 840)
    add(bank, 136, OFF, 0, 199)
    add(bank, 136, OFF, 210, 1280)
    add(bank, 128, "En la radio", 0, 111)
    add(bank, 128, "«Nexa, apagá la luz»", 112, 327)
    group = report(*bank)["control"]
    assert group["multiple"] == 3
    first = group["first"]["delivered"]
    assert first["control_as_switch"] == first["lost_no"] == 1
    assert first["lost_cancela"] == 0
    later = group["later"]
    assert later["delivered"]["n"] == 5
    assert (
        later["delivered"]["control_as_switch"] == later["delivered"]["lost_both"] == 3
    )
    assert later["closed"]["control_as_switch"] == 2
    assert later["delivered"]["control_bare_lost_marker"] == 1
    assert later["by_wave"]["control_switch_lost_marker"] == 2
    assert later["only"]["control_as_switch"] == 1
    assert group["any"]["control_as_literal_off"] == 2
    assert group["any"]["initial_nexa_without_address"] == 1


def test_switch_substitutions_are_separate_from_direction_and_exact(bank):
    add(bank, 132, OFF)
    add(bank, 82, "Nexa, pagá la luz.")
    add(bank, 83, "Nexa, prendé el escritorio.")
    add(bank, 124, OFF)
    result = report(*bank)
    controls = result["control"]["first"]["delivered"]
    assert controls["control_as_switch"] == 2
    assert controls["initial_nexa_without_address"] == controls["paga_to_apaga"] == 1
    off = result["off_literal"]["first"]["delivered"]
    assert off["apaga_to_paga"] == off["wrong_object"] == off["direction_opposite"] == 1
    assert off["literal_intent"] == off["exact"] == 0


def test_one_read_can_expose_multiple_distinct_references(bank):
    _, column, _ = bank
    add(bank, 82, OFF)
    for i in (132, 136):
        for offset in (0, 240):
            column[i + offset] = [column[82 + offset][0].copy()]
    result = report(*bank)
    assert result["all"]["any"]["n"] == 3
    assert result["off_literal"]["first"]["delivered"]["exact"] == 1
    controls = result["control"]["first"]["delivered"]
    assert controls["control_as_switch"] == 2
    assert controls["paga_to_apaga"] == controls["control_switch_lost_marker"] == 1


def test_disjoint_coverage_is_total_overlap_not_span_between_extremes(bank):
    add(bank, 0, PRIVATE, 0, 173)
    add(bank, 0, PRIVATE, 817, 818)  # straddle the envelope with a full gap
    add(bank, 1, PRIVATE, 817, 1280)
    add(bank, 2, PRIVATE, 174, 185)
    add(bank, 2, PRIVATE, 190, 816)
    metrics = report(*bank)["all"]["coverage"]
    first, union = metrics["first"], metrics["union"]
    assert first["no_overlap"] == 2 and first["covered_samples"] == 11
    assert union == dict(
        n=3,
        complete=0,
        no_overlap=2,
        active_samples=1932,
        covered_samples=637,
        lost_samples=1295,
        lost_start_samples=645,
        lost_end_samples=1,
        gap_samples=649,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"start": False},
        {"end": True},
        {"closed": 1},
        {"closed": "true"},
        {"start": -1},
        {"end": 1281},
        {"start": 1280},
        {"start": 0.0},
        {"key": "f" * 64},
        {"key": None},
        {"evidence": PRIVATE},
    ],
)
def test_segment_shape_and_mirror_types(bank, change):
    add(bank, 0, OFF)
    # Mutate both copies so mirror equality cannot mask a bad segment.
    for i in (0, 240):
        bank[1][i][0].update(change)
    with pytest.raises(Invalid):
        report(*bank)


@pytest.mark.parametrize(
    "change",
    [
        {"tokens": False},
        {"tokens": 0},
        {"tokens": 65},
        {"tokens": 1.0},
        {"text": None},
        {"text": "\0"},
        {"text": "\ud800"},
        {"text": PRIVATE * 512},
        {"status": "empty"},
        {"status": "unknown"},
        {"status": "truncated"},
        {"status": "truncated", "tokens": 63},
        {"other": PRIVATE},
    ],
)
def test_edited_reads_are_not_abstentions(bank, change):
    key = add(bank, 0, OFF)
    bank[2][key].update(change)
    with pytest.raises(Invalid) as err:
        report(*bank)
    assert PRIVATE not in str(err.value)


@pytest.mark.parametrize(
    "problem",
    [
        "subset",
        "unlisted",
        "missing",
        "wrong_order",
        "repeated",
        "overlap",
        "flip",
        "typed_mirror",
        "other_read",
        "gap",
        "case",
        "native",
        "wave",
        "bounds",
        "absent_read",
        "bad_key",
        "mixed",
    ],
)
def test_population_and_read_attestation(bank, problem):
    slots, column, readings = bank
    key = add(bank, 0, OFF, 0, 300)
    other = add(bank, 0, PRIVATE, 301, 800)
    if problem == "subset":
        column.pop()
    elif problem == "unlisted":
        column[90] = column[330] = []
    elif problem == "missing":
        column[0] = column[240] = None
    elif problem == "wrong_order":
        slots[0], slots[1] = slots[1], slots[0]
    elif problem == "repeated":
        for i in (0, 240):
            column[i].append(column[i][0])
    elif problem == "overlap":
        for i in (0, 240):
            column[i][1]["start"] = 299
    elif problem == "flip":
        column[240][0]["closed"] = False
    elif problem == "typed_mirror":
        column[240][0]["closed"] = 1  # 1 == True in a plain dict comparison.
    elif problem == "other_read":
        column[240][0]["key"] = other
    elif problem == "gap":
        column[240][1]["start"] = 302
    elif problem == "case":
        slots[240][0]["text"] = PRIVATE
    elif problem == "native":
        slots[240][4]["active_onset"] += 1
    elif problem == "wave":
        slots[240][3][0] = 0.75
    elif problem == "bounds":
        for i in (0, 240):
            slots[i][4]["active_end"] = 1281
    elif problem == "absent_read":
        readings.pop(key)
    elif problem == "bad_key":
        readings[PRIVATE] = readings.pop(key)
        for i in (0, 240):
            column[i][0]["key"] = PRIVATE
    elif problem == "mixed":
        readings[other]["tokens"] = 8
    with pytest.raises(Invalid):
        report(*bank)
