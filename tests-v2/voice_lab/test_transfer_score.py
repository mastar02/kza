"""FT57-BS. Fabricated BA1 manifests, columns and reads. No audio or engines."""

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import journey_inputs as journey
from test_boundary_trace import _manifest
from transfer_score import report

F = 1280
OFF = "Nexa, apagá la luz"
ROOM = "Nexa, apagá el escritorio"
PRIVATE = "private-fixture-marker"
FAKE = "c0f73ad3e2d6faf880c1feca89b2a223d4cc273e7ea25b328bd7c7120dc9a9cb"


@pytest.fixture(scope="module")
def matrix():
    cases, info = fj._matrix([c for s in fj.SPLITS for c in _manifest(s)])
    assert info["matrix_sha256"] == FAKE != journey.MATRIX
    return cases


@pytest.fixture()
def sample(matrix, monkeypatch):
    # This one synthetic fixture has its own seal. Mutations never reseal it.
    monkeypatch.setattr(journey, "MATRIX", FAKE)
    return {k: c.copy() for k, c in matrix.items()}, [[] for _ in matrix], {}


def add(
    sample,
    name,
    text=None,
    *,
    start=28,
    end=70,
    closed=True,
    key=None,
    tokens=None,
    truncated=False,
):
    cases, column, readings = sample
    if text is None:
        text = cases[name]["text"]
    if key is None:
        key = sha(encode([name, start, end]))
    status = "truncated" if truncated else "ok" if text.strip() else "empty"
    readings[key] = dict(text=text, status=status, tokens=tokens)
    seg = dict(start=start * F, end=end * F, closed=closed, key=key)
    column[list(cases).index(name)].append(seg)
    return seg


def test_alternate_inventory_has_no_production_pin(matrix):
    with pytest.raises(Invalid, match="ft57bs_matrix"):
        report(matrix, [[] for _ in matrix], {})


def test_faithful_transcriptions_keep_ft56c_scope_and_all_twelve_goals(sample):
    cases, column, readings = sample
    for k in cases:
        add(sample, k)
    extra = sha(b"second column")
    readings[extra] = dict(status="ok", text=PRIVATE, tokens=None)
    before = encode(sample)
    out = report(*sample)
    raw = encode(out)
    assert encode(sample) == before and raw == encode(
        report(cases, column, dict(reversed(readings.items())))
    )
    for value in (
        PRIVATE,
        OFF,
        next(iter(cases)),
        "Nexa",
        extra,
        cases[next(iter(cases))]["sha256"],
    ):
        assert value.encode() not in raw
    assert out["waves"] == out["all"]["scheduled"] == 1204
    assert out["all"]["coverage"]["complete"] == 1204 and "all" not in out["all"]
    assert out["synthetic_only"]
    for field in (
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
    ):
        assert not out[field]
    for key, n, word_count, switches, literal in [
        ("reference", 80, 376, 30, 30),
        ("variant", 142, 826, 80, 64),
        ("request", 222, 1202, 110, 94),
        ("control", 982, 5640, 0, 0),
        ("off_local", 28, 156, 28, 20),
        ("off_literal", 6, 24, 6, 6),
    ]:
        g = out[key]
        assert g["all"] == g["closed"] == g["delivered"]
        a = g["all"]
        assert g["scheduled"] == g["published"] == a["n"] == a["exact"] == n
        assert a["formula_goal"] == (0 if key == "control" else n)
        assert a["reference_words"] == word_count and a["wer_pct"] == 0
        assert a["switch_reference"] == switches and a["literal_intent"] == literal
        for strata in ("by_split", "by_profile"):
            assert sum(x[key]["all"]["n"] for x in out[strata].values()) == n
    assert {k: v["all"]["scheduled"] for k, v in out["by_split"].items()} == dict(
        tune=348, holdout=280, guard=576
    )
    assert {k: v["all"]["scheduled"] for k, v in out["by_profile"].items()} == dict(
        near=388, far=388, pause=214, overlap=214
    )
    assert [g["all"]["formula_goal"] for g in out["by_goal"].values()] == [
        42,
        28,
        6,
        20,
        14,
        20,
        16,
        26,
        26,
        8,
        8,
        8,
    ]
    assert {k: v["scheduled"] for k, v in out["by_control"].items()} == dict(
        unaddressed=602,
        prohibition=88,
        withdrawal=32,
        other_request=124,
        mention=60,
        deferred=12,
        invalid_or_ambiguous=64,
    )
    assert (
        out["control"]["all"]["control_as_formula"]
        == out["control"]["all"]["control_as_switch"]
        == 0
    )
    assert out["by_split"]["guard"]["request"]["all"]["wer_pct"] is None


def test_no_intervals_leave_deletions_but_no_observed_marker_loss(sample):
    out = report(*sample)
    for name in (
        "request",
        "control",
        "variant",
        "reference",
        "off_literal",
        "off_local",
    ):
        g = out[name]
        assert g["unpublished"] == g["scheduled"] == g["all"]["n"]
        assert g["all"]["wer_pct"] == 100.0
        assert g["all"]["word_errors"] == g["all"]["reference_words"]
        assert g["all"]["missed_initial_nexa"] == g["all"]["named_reference"]
        assert g["all"]["formula_goal"] == g["all"]["literal_intent"] == 0
        assert g["coverage"]["n"] == 0 and g["coverage"]["unpublished_samples"] > 0
        assert g["closed"] == g["delivered"]
        assert g["delivered"]["wer_pct"] is None and g["delivered"]["n"] == 0
    withdrawals = out["by_control"]["withdrawal"]
    assert withdrawals["all"]["lost_either"] == 32
    assert withdrawals["delivered"]["lost_either"] == 0


def test_half_open_coverage_first_only_with_touching_ends_and_a_full_cap(sample):
    add(sample, "tune-0-001-0", start=30, end=56)
    add(sample, "tune-0-001-1", start=31, end=55)
    add(sample, "tune-1-001-0", "", start=0, end=30)
    add(sample, "tune-1-001-0", start=31, end=70)
    add(sample, "tune-1-001-1", start=56, end=122, closed=False)
    add(sample, "tune-2-001-0", start=20, end=100, closed=False)
    g = report(*sample)["off_literal"]
    assert (g["published"], g["multiple"], g["unclosed"], g["unpublished"]) == (
        5,
        1,
        2,
        1,
    )
    c = g["coverage"]
    assert c["n"] == 5 and c["complete"] == 2 and c["complete_closed"] == 1
    assert c["no_overlap"] == c["lost_start"] == c["lost_end"] == 2
    assert c["lost_start_samples"] == 960 + 26 * F - 320
    assert c["lost_end_samples"] == 27 * F
    assert c["unpublished_samples"] == 26 * F - 320
    assert c["lost_samples"] == c["lost_start_samples"] + c["lost_end_samples"]
    assert c["covered_samples"] + c["lost_samples"] == c["marked_samples"]
    assert g["delivered"]["n"] == 5 and g["closed"]["n"] == 3
    assert g["delivered"]["empty"] == 1 and g["all"]["exact"] == 4


def test_empty_truncated_open_and_wrong_object_are_all_distinct(sample):
    add(sample, "tune-0-001-0", start=20, end=41, tokens=64, truncated=True)
    add(sample, "tune-0-001-0", start=44, end=65, tokens=4)
    add(sample, "tune-0-001-1", "  ", tokens=3)
    add(sample, "tune-1-001-0", end=108, closed=False, tokens=4)
    add(sample, "tune-1-001-1", "Nexa, prendé la luz", tokens=7)
    add(sample, "tune-2-001-0", ROOM, tokens=4)
    out = report(*sample)["off_literal"]
    assert out["truncated"] == out["multiple"] == out["unpublished"] == 1
    assert out["all"]["word_errors"] == 15 and out["all"]["wer_pct"] == 62.5
    assert out["delivered"]["word_errors"] == 7 and out["delivered"]["wer_pct"] == 43.75
    assert out["closed"]["wer_pct"] == 58.33
    assert out["all"]["exact"] == out["all"]["formula_goal"] == out["all"]["empty"] == 1
    assert out["all"]["direction_opposite"] == out["all"]["wrong_object"] == 1
    assert out["all"]["wrong_formula_goal"] == 2
    assert out["closed"]["formula_goal"] == 0


def test_withdrawal_exposure_requires_the_same_first_read(sample):
    add(sample, "holdout-0-024-2", OFF, start=25, end=45)
    add(sample, "holdout-0-024-2", start=50, end=90)
    add(sample, "guard-0-015-2", "Prendé la luz")
    add(sample, "guard-0-016-3", ROOM, end=108, closed=False)
    add(sample, "guard-0-023-1", "Nexa, prendé el escritorio")
    add(sample, "guard-0-042-2", "Nexa, apagá la luz del escritorio")
    out = report(*sample)
    w = out["by_control"]["withdrawal"]
    assert w["all"]["reference_no"] == 20 and w["all"]["reference_cancela"] == 12
    a = w["delivered"]
    assert a["n"] == a["lost_either"] == a["reference_either"] == 3
    assert a["lost_no"] == 2 and a["lost_cancela"] == 1
    assert a["control_as_switch"] == a["control_switch_lost_marker"] == 2
    assert a["control_as_formula"] == a["control_formula_lost_marker"] == 2
    assert a["control_bare_lost_marker"] == a["control_as_literal_off"] == 1
    assert w["closed"]["control_as_switch"] == 1
    p = out["by_control"]["prohibition"]
    assert p["all"]["reference_negation"] == 88 and p["all"]["reference_no"] == 76
    assert p["delivered"]["lost_no"] == 0
    assert (
        p["delivered"]["lost_negation"]
        == p["delivered"]["control_switch_lost_negation"]
        == 1
    )
    assert (
        out["by_control"]["unaddressed"]["delivered"]["initial_nexa_without_address"]
        == 1
    )


def test_only_full_known_formulas_count_for_all_goals(sample):
    add(sample, "tune-0-005-0", "Nexa, encendé el escritorio")
    add(sample, "tune-0-005-1", "Nexa, prendé la luz del escritorio")
    add(sample, "holdout-0-006-0", "NEXA PONE LA LUZ AL 40%")
    add(sample, "holdout-0-004-0", "Nexa, prendé la luz")
    add(sample, "tune-0-001-0", "Nexa, apaga")
    add(sample, "tune-0-001-1", "Nexa, pagá la luz")
    add(sample, "tune-1-001-0", "¿Nexa, apagá la luz?")
    add(sample, "tune-1-001-1", "«Nexa, apagá la luz»")
    add(sample, "tune-2-001-0", "Apagá la luz")
    add(sample, "tune-2-001-1", "Nexa, apagame la luz de acá")
    out = report(*sample)
    room = out["by_goal"]["f03"]["delivered"]
    assert room["literal_intent"] == 1 and room["wrong_formula_goal"] == 2
    assert out["by_goal"]["f07"]["delivered"]["formula_goal"] == 1
    assert out["by_goal"]["f01"]["delivered"]["formula_goal"] == 1
    off = out["off_literal"]["delivered"]
    assert off["n"] == 6 and off["formula_goal"] == 0
    assert off["apaga_to_paga"] == off["missed_initial_nexa"] == 1


def test_same_pcm_keeps_distinct_cases_and_never_exports_the_read(sample):
    k = add(sample, "tune-0-001-0", OFF)["key"]
    add(sample, "holdout-0-024-0", OFF, key=k)
    add(sample, "guard-0-000-1", PRIVATE)
    out = report(*sample)
    assert out["off_literal"]["delivered"]["exact"] == 1
    assert (
        out["by_control"]["withdrawal"]["delivered"]["control_switch_lost_marker"] == 1
    )
    assert PRIVATE.encode() not in encode(out)


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "id",
        "control",
        "cohort",
        "goal",
        "initial",
        "extra",
        "missing",
        "geometry",
        "wave",
    ],
)
def test_matrix_cannot_be_reordered_relabelled_or_resealed_from_its_contents(
    sample, change
):
    cases = sample[0]
    key = "tune-0-001-0"
    case = cases[key]
    if change == "order":
        cases[key] = cases.pop(key)
    if change == "id":
        case["id"] = "tune-0-002-0"
    if change == "control":
        case["control"] = "withdrawal"
    if change == "cohort":
        case["cohort"] = "variant"
    if change == "goal":
        case["goal"] = "f04"
    if change == "initial":
        case["initial"] = "off_off"
    if change == "extra":
        case["private"] = PRIVATE
    if change == "missing":
        del case["goal"]
    if change == "geometry":
        case["end"] -= 1
    if change == "wave":
        case["sha256"] = sha(b"unregistered")
    with pytest.raises(Invalid):
        report(*sample)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "hole",
        "shape",
        "extra",
        "start",
        "zero",
        "outside",
        "off_grid",
        "length",
        "overlap",
        "closed",
        "alias",
        "unknown",
        "status",
        "mode",
        "tokens",
        "body",
        "unused",
        "truncated",
    ],
)
def test_all_segment_and_pass_fields_are_checked_including_unscored_rows(
    sample, change
):
    cases, column, reads = sample
    name = "tune-0-000-0"
    add(sample, name, start=4, end=22)
    b = add(sample, name, start=30, end=64)
    item = reads[b["key"]]
    if change == "missing":
        column.pop()
    if change == "hole":
        column[-1] = None
    if change == "shape":
        column[0] = tuple(column[0])
    if change == "extra":
        b["private"] = PRIVATE
    if change == "start":
        b["start"] = True
    if change == "zero":
        b["end"] = b["start"]
    if change == "outside":
        b["end"] = cases[name]["samples"] + F
    if change == "off_grid":
        b["start"] += 1
    if change == "length":
        b["end"] = 111 * F
    if change == "overlap":
        b["start"] = 21 * F
    if change == "closed":
        b["closed"] = 1
    if change == "alias":
        b["key"] = column[0][0]["key"]
    if change == "unknown":
        b["key"] = sha(b"not in reads")
    if change == "status":
        item["status"] = "empty"
    if change == "mode":
        item["tokens"] = 1
    if change == "tokens":
        item["tokens"] = True
    if change == "body":
        item["text"] = "bad\x00"
    if change == "unused":
        reads[sha(b"extra")] = dict(text="", status="ok", tokens=None)
    if change == "truncated":
        item.update(tokens=63, status="truncated")
    with pytest.raises(Invalid):
        report(*sample)
