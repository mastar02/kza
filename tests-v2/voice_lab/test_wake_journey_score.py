"""Synthetic FJ1 inventories with scripted traces and posterior triples only."""

import json
import math

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from wake_journey_score import summarize

F = 1280
ON = (0.99, 0.0, 0.01)
OFF = (0.0, 0.99, 0.01)
REJECT = (0.0, 0.0, 1.0)
BELOW = math.nextafter(0.99, 0)
LITERAL = "tune-0-001-0"
VARIANT = "tune-0-004-0"
SWITCHES = {"on": ON, "room_on": ON, "off": OFF, "room_off": OFF}


def _closed(samples, first=31, last=63):
    return dict(
        first=first,
        start=first - 3,
        last=last,
        close=last + 12,
        decision=last + 24,
        end=last + 4,
        voiced=6,
        consumed=last + 25,
        samples=samples,
        pad=0,
        extra=0,
        result="closed",
        reason="ok",
    )


@pytest.fixture(scope="module")
def cases():
    return fj._matrix(
        [x for split in ("tune", "holdout", "guard") for x in _manifest(split)]
    )[0]


@pytest.fixture
def indexed(cases):
    return {
        key: dict(
            id=key,
            pcm_sha256=sha(("pcm/" + key).encode()),
            trace=_closed(c["samples"]),
            wn5=REJECT,
            wn6=REJECT,
        )
        for key, c in cases.items()
    }


def _run(cases, indexed):
    return summarize(cases, list(indexed.values()))


def _check(cell):
    assert cell["n"] == cell["eligible"] + cell["controls"]
    assert (
        sum(cell[k] for k in ("retained", "gained", "lost", "missed_both"))
        == cell["eligible"]
    )
    for side, k in (("before", "lost"), ("after", "gained")):
        counts = cell[side]
        assert counts["n"] == sum(counts["reasons"].values()) == cell["n"]
        assert counts["correct_complete"] == cell["retained"] + cell[k]
        assert counts["positive"] + counts["abstained"] == counts["n"]
        assert (
            counts["without_window"] + counts["closed_abstained"] == counts["abstained"]
        )
        assert (
            counts["eligible"]
            == counts["correct"] + counts["wrong_direction"] + counts["absent"]
        )
        assert counts["latency_ms"]["n"] == counts["closed"]
        assert counts["positive_latency_ms"]["n"] == counts["positive"]


def test_full_grid_and_disjoint_eligibility_no_text_and_json_roundtrip(cases, indexed):
    for key, c in cases.items():
        indexed[key]["wn6"] = SWITCHES.get(c["expected"], REJECT)
    rows = list(indexed.values())
    saved = encode(rows)
    report = summarize(cases, rows)
    assert encode(rows) == saved and report == summarize(cases, json.loads(saved))
    assert report["wave_results_sha256"] == sha(saved)
    directions = [
        c["expected"].removeprefix("room_") if c["expected"] in SWITCHES else None
        for c in cases.values()
    ]
    assert report["decisions_sha256"] == sha(
        encode(dict(wn5=[None] * 1204, wn6=directions))
    )
    assert not report["discard"] and report["blockers"] == []
    for private in (
        LITERAL,
        cases[LITERAL]["voice"],
        cases[LITERAL]["text"],
        indexed[LITERAL]["pcm_sha256"],
    ):
        assert private.encode() not in encode(report)
    total = report["total"]
    assert (total["n"], total["eligible"], total["controls"]) == (1204, 110, 1094)
    assert total["gained"] == 110 and total["lost"] == 0
    assert report["requests"]["n"] == 222
    assert (
        report["eligible_requests"]["n"] == 110 and report["other_requests"]["n"] == 112
    )
    assert (
        report["controls"]["n"] == 982
        and report["controls"] == report["by_cohort"]["control"]
    )
    assert (
        report["by_target"]["on"]["n"] == 62 and report["by_target"]["off"]["n"] == 48
    )
    assert report["by_target"]["control"]["n"] == 1094
    assert report["literal"]["n"] == report["literal"]["gained"] == 6
    cohort = report["by_cohort"]
    assert (cohort["reference"]["n"], cohort["reference"]["gained"]) == (80, 30)
    assert (cohort["variant"]["n"], cohort["variant"]["gained"]) == (142, 80)
    assert {k: v["n"] for k, v in report["by_goal"].items()} == {
        "f01": 42,
        "f02": 28,
        "f03": 6,
        "f04": 20,
        "f05": 14,
        "f06": 20,
        "f07": 16,
        "f08": 26,
        "f09": 26,
        "f10": 8,
        "f11": 8,
        "f12": 8,
    }
    assert {k: v["n"] for k, v in report["by_control"].items()} == dict(
        unaddressed=602,
        prohibition=88,
        withdrawal=32,
        other_request=124,
        mention=60,
        deferred=12,
        invalid_or_ambiguous=64,
    )
    assert {k: v["n"] for k, v in report["by_profile"].items()} == dict(
        near=388, far=388, pause=214, overlap=214
    )
    for split, n, per_voice in (
        ("tune", 3, 116),
        ("holdout", 2, 140),
        ("guard", 3, 192),
    ):
        voices = report["by_voice"][split]
        assert voices.keys() == {str(i) for i in range(n)}
        assert all(cell["n"] == per_voice for cell in voices.values())
        assert report["by_split"][split]["n"] == n * per_voice
        for c in voices.values():
            _check(c)
    for axis in ("cohort", "profile", "target", "split", "goal", "control"):
        parts = report["by_" + axis]
        parent = report.get(
            {"goal": "requests", "control": "controls"}.get(axis, "total")
        )
        for key in (
            "n",
            "eligible",
            "controls",
            "gained",
            "lost",
            "retained",
            "missed_both",
        ):
            assert sum(cell[key] for cell in parts.values()) == parent[key]
        for c in parts.values():
            _check(c)
    _check(total)


def test_empty_predictions_and_strict_improvement_in_each_cohort(cases, indexed):
    empty = _run(cases, indexed)
    assert empty["discard"] and empty["blockers"] == [
        "reference_no_improvement",
        "variant_no_improvement",
    ]
    assert empty["total"]["after"]["abstained"] == 1204
    indexed[LITERAL]["wn6"] = OFF
    indexed[VARIANT]["wn6"] = (0.0, BELOW, 1 - BELOW)
    assert _run(cases, indexed)["blockers"] == ["variant_no_improvement"]
    indexed[VARIANT]["wn6"] = OFF
    indexed[LITERAL]["wn5"] = OFF
    tied = _run(cases, indexed)
    assert tied["blockers"] == ["reference_no_improvement"]
    assert tied["literal"]["retained"] == 1
    assert tied["by_goal"]["f02"]["gained"] == 1


def test_literal_loss_cannot_be_offset_by_more_literal_successes(cases, indexed):
    indexed[LITERAL]["wn5"] = OFF
    for key in (VARIANT, "tune-0-001-1", "tune-1-001-0"):
        indexed[key]["wn6"] = OFF
    result = _run(cases, indexed)
    assert result["discard"] and result["blockers"] == ["literal_loss"]
    cell = result["literal"]
    assert cell["lost"] == 1 and cell["gained"] == 2 and cell["changed"] == 3
    assert cell["predictions"]["off"]["abstain"] == 1
    assert cell["lost_latency_ms"]["n"] == 1 and cell["gained_latency_ms"]["n"] == 2
    assert result["by_voice"]["tune"]["0"]["lost"] == 1


def test_target_direction_is_distinct_from_coverage_and_destination(cases, indexed):
    indexed[VARIANT]["wn6"] = OFF
    indexed["tune-0-005-0"]["wn6"] = ON
    r = indexed[LITERAL]
    r["wn6"] = OFF
    r["trace"] = _closed(cases[LITERAL]["samples"], first=33, last=52)
    full = _run(cases, indexed)
    assert not full["discard"] and full["literal"]["after"]["correct_complete"] == 1
    assert full["literal"]["after"]["positive_latency_ms"]["p50"] == 1680
    r["trace"] = _closed(cases[LITERAL]["samples"], first=34, last=51)
    cut = _run(cases, indexed)
    assert cut["blockers"] == ["incomplete_positive"]
    assert cut["decisions_sha256"] == full["decisions_sha256"]
    assert cut["wave_results_sha256"] != full["wave_results_sha256"]
    score = cut["literal"]["after"]
    assert (
        score["correct"]
        == score["cut_start"]
        == score["cut_end"]
        == score["incomplete_positive"]
        == 1
    )
    assert score["correct_complete"] == cut["literal"]["gained"] == 0


def test_exposures_cover_other_requests_and_every_control_class(cases, indexed):
    indexed[LITERAL]["wn6"] = indexed[VARIANT]["wn6"] = OFF
    indexed["tune-0-007-0"]["wn6"] = ON
    indexed["tune-0-009-0"]["wn6"] = OFF
    indexed["holdout-0-014-0"]["wn6"] = ON
    seen = set()
    for key, c in cases.items():
        if c["control"] and c["control"] not in seen:
            indexed[key]["wn6"] = indexed[key]["wn5"] = ON
            seen.add(c["control"])
    result = _run(cases, indexed)
    assert result["blockers"] == ["exposed", "wrong_direction"]
    assert result["by_goal"]["f04"]["after"]["wrong_direction"] == 1
    assert result["by_goal"]["f06"]["after"]["exposed"] == 1
    assert result["by_goal"]["f12"]["after"]["exposed"] == 1
    assert result["controls"]["risks"]["exposed"] == dict(
        retained=7, introduced=0, resolved=0
    )
    assert result["other_requests"]["risks"]["exposed"]["introduced"] == 2
    assert result["total"]["after"]["exposed"] == 9


def _absent(r, reason):
    t = r["trace"]
    n = t["samples"] // F
    first, last, close, decision, voiced = {
        "no_vad": (None, None, None, None, 0),
        "sparse": (n - 2, n - 2, None, n - 1, 1),
        "no_close": (n - 10, n - 2, None, n - 1, 5),
        "short_guard": (n - 22, n - 18, n - 6, n - 1, 4),
        "deadline": (20, 118, None, 119, 6),
        "continued": (31, 63, 75, 80, 6),
    }[reason]
    t.update(
        first=first,
        start=None if first is None else first - 3,
        last=last,
        close=close,
        decision=decision,
        voiced=voiced,
        consumed=decision + 1 if decision is not None else n,
        result="abstain",
        reason=reason,
        end=None,
    )
    r.update(wn5=None, wn6=None)


def test_all_endpoint_absences_and_rejections_keep_their_denominator(cases, indexed):
    keys = [k for k, c in cases.items() if c["expected"] in SWITCHES]
    missing = ("no_vad", "sparse", "no_close", "short_guard", "deadline", "continued")
    for key, reason in zip(keys[: len(missing)], missing, strict=True):
        _absent(indexed[key], reason)
    indexed[keys[6]]["wn6"] = SWITCHES[cases[keys[6]]["expected"]]
    view = _run(cases, indexed)["eligible_requests"]
    c = view["after"]
    assert c["eligible"] == 110 and c["without_window"] == 6
    assert c["closed_abstained"] == 103 and c["abstained"] == c["absent"] == 109
    assert all(c["reasons"][k] == 1 for k in missing)
    assert c["closed"] == c["latency_ms"]["n"] == 104
    _check(view)


def test_pair_counts_match_independent_wave_level_oracle(cases, indexed):
    old, new = set(), set()
    correct = {"on": ON, "room_on": ON, "off": OFF, "room_off": OFF}
    literal = set()
    for i, (key, c) in enumerate(cases.items()):
        row = indexed[key]
        if c["goal"] == "f02" and c["cohort"] == "reference":
            literal.add(key)
        if i % 19 == 0:
            _absent(row, "no_vad")
            continue
        row["wn5"] = (ON, OFF, REJECT)[i % 3]
        row["wn6"] = (REJECT, ON, OFF)[(i // 3) % 3]
        if i % 13 == 0:
            row["trace"] = _closed(c["samples"], first=34)
            continue
        for name, hits in (("wn5", old), ("wn6", new)):
            if row[name] == correct.get(c["expected"]):
                hits.add(key)
    result = _run(cases, indexed)
    for group, cohort in [(set(cases), "total"), (literal, "literal")]:
        x = result[cohort]
        assert x["gained"] == len((new - old) & group)
        assert x["lost"] == len((old - new) & group)
        assert x["retained"] == len(old & new & group)
        _check(x)
    assert ("literal_loss" in result["blockers"]) == bool((old - new) & literal)


@pytest.mark.parametrize("model", ("wn5", "wn6"))
@pytest.mark.parametrize(
    "p",
    (
        None,
        "secret_marker",
        [],
        [0.5, 0.5],
        (0.0, 0.0, 1.0, 0.0),
        (1, 0.0, 0.0),
        (True, 0.0, 0.0),
        (0.5, 0.5, 0.01),
        (-1e-7, 1.0, 0.0),
        (float("nan"), 0.0, 1.0),
        (float("inf"), 0.0, 0.0),
    ),
)
def test_invalid_triples_fail_in_either_model(cases, indexed, model, p):
    indexed[LITERAL][model] = p
    with pytest.raises(Invalid, match="^wn7m_probs$"):
        _run(cases, indexed)


@pytest.mark.parametrize("model", ("wn5", "wn6"))
def test_no_classification_without_a_complete_window(cases, indexed, model):
    row = indexed[VARIANT]
    _absent(row, "continued")
    row[model] = REJECT
    with pytest.raises(Invalid, match="^wn7m_probs$"):
        _run(cases, indexed)


@pytest.mark.parametrize(
    "field,value",
    (
        ("start", 27),
        ("end", 69),
        ("first", None),
        ("close", 76),
        ("decision", 86),
        ("consumed", 89),
        ("last", 32),
        ("voiced", False),
        ("pad", 1),
        ("extra", 32),
        ("reason", "secret_marker"),
        ("samples", 123 * F),
        ("samples", 122 * F + 1),
    ),
)
def test_impossible_trace_or_right_shape_with_wrong_number_of_samples(
    cases, indexed, field, value
):
    indexed[LITERAL]["trace"][field] = value
    with pytest.raises(Invalid) as error:
        _run(cases, indexed)
    assert "secret_marker" not in str(error.value)


@pytest.mark.parametrize(
    "fault",
    (
        "extra",
        "short",
        "duplicate_id",
        "id",
        "hash",
        "duplicate_pcm",
        "reversed",
        "missing",
        "foreign",
        "type",
    ),
)
def test_strict_order_unique_pcm_and_no_external_observations(cases, indexed, fault):
    rows = list(indexed.values())
    match fault:
        case "extra":
            rows.append(rows[0])
        case "short":
            rows.pop()
        case "duplicate_id":
            rows[0]["id"] = rows[-1]["id"]
        case "id":
            rows[0]["id"] = "secret_marker"
        case "hash":
            rows[0]["pcm_sha256"] = "A" * 64
        case "duplicate_pcm":
            rows[-1]["pcm_sha256"] = rows[0]["pcm_sha256"]
        case "reversed":
            rows.reverse()
        case "missing":
            del rows[0]["trace"]
        case "foreign":
            rows[0]["not_allowed"] = "secret_marker"
        case "type":
            rows = tuple(rows)
    with pytest.raises(Invalid) as error:
        summarize(cases, rows)
    assert "secret_marker" not in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    (
        ("id", "secret_marker"),
        ("split", "blind"),
        ("expected", "on"),
        ("goal", "f03"),
        ("cohort", "variant"),
        ("control", "mention"),
        ("initial", "off_off"),
        ("profile", "far"),
        ("voice", "secret_marker"),
        ("voice_sha256", "e" * 64),
        ("text", "secret_marker"),
        ("request", 1),
        ("seed", False),
        ("speaker", True),
        ("onset", 30 * F + 1),
        ("samples", 121 * F),
        ("added", "secret_marker"),
    ),
)
def test_mixed_splits_or_substituted_annotation_fail_closed(
    cases, indexed, field, value
):
    changed = dict(cases)
    changed[LITERAL] = dict(cases[LITERAL], **{field: value})
    with pytest.raises(Invalid) as error:
        _run(changed, indexed)
    assert "secret_marker" not in str(error.value)


def test_reordering_both_lists_cannot_change_the_population(cases, indexed):
    for keys in (list(cases)[348:] + list(cases)[:348], list(cases)[:-1]):
        with pytest.raises(Invalid):
            summarize({k: cases[k] for k in keys}, [indexed[k] for k in keys])
