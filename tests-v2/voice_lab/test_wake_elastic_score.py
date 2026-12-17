"""WE2 transfer. Synthetic trace and margin doubles only."""

import json

import numpy as np
import pytest

from experiment import Invalid
from test_addressed_effects import _manifest
from test_bridge_admission import event
from test_bridge_proof import clip
import wake_elastic_score as lab

S = 1280
CUTS = {"diagonal": 0.125, "elastic": 0.25}


def _scores():
    return {m: np.full(85, cut) for m, cut in CUTS.items()}


def _ordinary(row, when, primary=0.4, bank=0.0):
    row["trace"][when - 1] = [primary, bank, 35.0]
    row.update(
        peak=max(row["peak"], primary),
        secondary=max(row["secondary"], bank),
        max_wake_ms=35.0,
    )


def _active(scores, method, *ends):
    for i, end in enumerate(ends):
        scores[method][end - 12] = CUTS[method] + 1e-8 + i


@pytest.fixture(scope="module")
def population():
    cases = dict(_manifest())
    current = {k: event(c, "unpublished", "current") for k, c in cases.items()}
    scores = {k: _scores() for k in reversed(cases)}
    return cases, current, scores


def _literal(cases):
    return [k for k, c in cases.items() if c["request"] and c["pair"] == 0]


def _sample(population):
    cases, current, scores = population
    current, scores = current.copy(), scores.copy()
    literal = _literal(cases)
    for i, key in enumerate(literal):
        current[key] = row = event(cases[key], "unpublished", "current")
        scores[key] = _scores()
        if i >= 5:
            _ordinary(row, 20, 0.4 if i != 5 else 0.0, 0.55 if i <= 6 else 0.0)
        if i >= 7:
            row["detected"] = 1
        if i >= 8:
            row["selected"] = 1
        if i >= 9:
            row["clips"] = [clip()]
        if i == 9:
            row["clips"][0].update(start=10 * S, end=53 * S, leading_speech_cut=True)
        if i == 10:
            row["clips"][0].update(start=54 * S, end=70 * S)
    _active(scores[literal[0]], "diagonal", 15)
    _active(scores[literal[0]], "elastic", 14)
    _active(scores[literal[1]], "elastic", 29, 30, 96)
    _active(scores[literal[2]], "elastic", 30, 31)
    _active(scores[literal[5]], "elastic", 12)
    _active(scores[literal[6]], "elastic", 21)
    return cases, current, scores


def test_full_coverage_does_not_conflate_detections_ordinary_hits_and_publications(
    population,
):
    cases, current, scores = _sample(population)
    report = lab.summarize(cases, current, scores, CUTS)
    raw = json.dumps(report, allow_nan=False)
    assert report["waves"] == 1152
    assert report["synthetic_only"] is True
    assert not any(
        report[k]
        for k in (
            "independent_validation",
            "production_authorized_by_report",
            "physical_actions_measured",
        )
    )
    assert not any(
        x in raw
        for x in (
            "Nexa",
            "private synthetic string",
            "blind-",
            cases[next(iter(cases))]["sha256"],
        )
    )
    groups = report["groups"]
    assert [groups[k]["n"] for k in ("requests", "other_requests", "controls")] == [
        192,
        176,
        960,
    ]
    assert [groups[k]["n"] for k in ("addressed_controls", "unaddressed_controls")] == [
        384,
        576,
    ]
    for view in ("by_profile", "by_voice"):
        assert len(report[view]) == 4
        assert all(cell["off_literal"]["n"] == 4 for cell in report[view].values())
    row = groups["off_literal"]
    current = row["current"]
    assert row["n"] == 16
    assert [
        current[k]
        for k in ("crossings", "detected_waves", "selected_waves", "published_waves")
    ] == [11, 9, 8, 7]
    assert [
        current[k]
        for k in ("primary", "bank", "primary_first", "bank_first", "both_first")
    ] == [10, 2, 9, 1, 1]
    assert [
        current[k]
        for k in (
            "complete",
            "partial",
            "missed",
            "prefix_cut",
            "suffix_cut",
            "leading_speech_cut",
        )
    ] == [5, 1, 1, 2, 1, 1]
    silent = groups["off_literal_undetected_without_crossing"]
    active = groups["off_literal_undetected_with_crossing"]
    assert silent["n"] == current["undetected_without_crossing"] == 5
    assert active["n"] == current["undetected_with_crossing"] == 2
    assert silent["elastic"]["gained"] == 3
    assert silent["elastic"]["in_band"] == 2
    assert silent["elastic_vs_diagonal"]["gained_band"] == 1
    assert active["elastic"]["earlier"] == active["elastic"]["later"] == 1
    assert active["current_plus_elastic"]["earlier"] == 1
    assert active["current_plus_elastic"]["same"] == 1
    assert active["current_plus_elastic"]["gained"] == 0
    assert row["elastic"]["lost"] == 9 and row["current_plus_elastic"]["lost"] == 0
    assert report["vetoes"] == {"diagonal": [], "elastic": []}


def test_every_control_has_its_own_first_unshared_clock(population):
    cases, current, scores = _sample(population)
    # A new control, an earlier hit, a tied peak followed by an extra
    # crossing, a later one, and a shared-only hit. Repeats are not waves.
    for item, ends in zip(
        range(12, 72, 12), ((13, 14), (19, 20), (20, 25, 26), (22,), (20,)), strict=True
    ):
        k = f"blind-40-{item:03}-0"
        if item != 12:
            current[k] = event(cases[k], "unpublished", "current")
            _ordinary(current[k], 20, 0, 0.55)
        scores[k] = _scores()
        _active(scores[k], "elastic", *ends)
    report = lab.summarize(cases, current, scores, CUTS)
    g = report["groups"]
    raw = g["controls"]["elastic"]
    assert [raw[k] for k in ("crossings", "gained", "earlier", "same", "later")] == [
        5,
        1,
        1,
        2,
        1,
    ]
    assert g["controls"]["current_plus_elastic"]["same"] == 3
    assert g["negated"]["elastic_unshared"]["without_ordinary"] == 1
    assert g["cancelled"]["elastic"]["earlier"] == 1
    assert g["quoted"]["elastic_unshared"]["after_shared_first"] == 1
    assert g["confusable"]["elastic_unshared"]["with_ordinary"] == 1
    assert g["omitted"]["elastic_unshared"]["crossings"] == 0
    extra = g["controls"]["elastic_unshared"]
    assert extra["crossings"] == 4 and extra["with_ordinary"] == 3
    assert g["addressed_controls"]["elastic"]["crossings"] == 2
    assert g["unaddressed_controls"]["elastic"]["crossings"] == 3
    assert report["vetoes"] == {
        "diagonal": [],
        "elastic": ["earlier_control", "new_control"],
    }


def test_preemption_and_compensated_improvements_cannot_pass(population):
    cases, current, scores = _sample(population)
    literal = _literal(cases)
    # Dropping one useful comparison is not strictly better, even at +1 net.
    scores[literal[0]]["elastic"][:] = CUTS["elastic"]
    _active(scores[literal[3]], "elastic", 12)
    cases = cases.copy()
    cases[literal[7]] = dict(cases[literal[7]], onset=12 * S)
    _active(scores[literal[7]], "elastic", 12, 20)
    report = lab.summarize(cases, current, scores, CUTS)
    g = report["groups"]
    pair = g["off_literal_undetected_without_crossing"]["elastic_vs_diagonal"]
    assert (pair["gained_band"], pair["lost_band"]) == (2, 1)
    assert g["requests"]["current_plus_elastic"]["lost_band"] == 1
    assert report["vetoes"]["elastic"] == [
        "no_strict_elastic_gain",
        "premature",
        "request_band_lost",
    ]


def test_neither_crossed_but_undetected_nor_late_first_is_recovery(population):
    cases, current, scores = _sample(population)
    for k in _literal(cases)[:2]:
        scores[k] = _scores()
    report = lab.summarize(cases, current, scores, CUTS)
    assert report["vetoes"] == {
        "diagonal": ["no_potential_literal_off"],
        "elastic": ["no_potential_literal_off", "no_strict_elastic_gain"],
    }


@pytest.mark.parametrize(
    "end,onset,state",
    [
        (12, 12 * S, "premature"),
        (12, 12 * S + 1, "premature"),
        (12, 10 * S + 1, "early"),
        (12, 10 * S, "in_band"),
        (30, 10 * S, "in_band"),
        (30, 10 * S - 1, "late"),
        (96, 10 * S, "late"),
    ],
)
def test_inclusive_bands_strict_cut_and_last_closure(population, end, onset, state):
    cases, current, _ = population
    k = next(iter(cases))
    scores = _scores()
    _active(scores, "elastic", end)
    wave = lab._wave(dict(cases[k], onset=onset), current[k], scores, CUTS)
    assert wave["diagonal"]["crossings"] == 0
    assert wave["elastic"][state] == 1
    assert wave["elastic"]["after_speech"] == int(end == 96)


def test_binary32_cutoffs_and_distinct_primary_and_bank_first(population):
    cases, _, _ = population
    case = next(iter(cases.values()))
    row = event(case, "unpublished", "current")
    _ordinary(
        row,
        1,
        float(np.nextafter(np.float32(0.4), np.float32(0))),
        float(np.nextafter(np.float32(0.55), np.float32(0))),
    )
    _ordinary(row, 16, 0.0, 0.55)
    _ordinary(row, 17, 0.4)
    scores = _scores()
    _active(scores, "diagonal", 16, 17)
    wave = lab._wave(case, row, scores, CUTS)
    assert wave["current"]["bank_first"] == wave["diagonal"]["same"] == 1
    assert wave["diagonal_unshared"]["crossings"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(84),
        np.zeros(86),
        np.zeros((85, 1)),
        np.zeros(85, np.float32),
        np.zeros(85, int),
        np.full(85, np.nan),
        np.full(85, np.inf),
        [0.0] * 85,
    ],
)
def test_invalid_margin_series_are_never_absent_crossings(population, bad):
    cases, current, _ = population
    k = next(iter(cases))
    with pytest.raises(Invalid):
        lab._wave(cases[k], current[k], dict(_scores(), elastic=bad), CUTS)


@pytest.mark.parametrize(
    "bad",
    [
        "order",
        "missing",
        "extra",
        "id",
        "count",
        "clip",
        "arm",
        "threshold",
        "time",
        "negative",
        "boolean",
        "nonfinite",
    ],
)
def test_invalid_evidence_or_control_cannot_silently_change_a_denominator(
    population, bad
):
    cases, current, scores = _sample(population)
    cuts = CUTS.copy()
    key = _literal(cases)[0]
    if bad == "order":
        current = dict(reversed(current.items()))
    elif bad == "missing":
        scores.pop(key)
    elif bad == "extra":
        scores["secret-sentinel"] = _scores()
    elif bad == "id":
        current[key]["id"] = "secret-sentinel"
    elif bad == "count":
        cases = dict(list(cases.items())[1:])
    elif bad == "clip":
        current[key].update(selected=2, detected=2, clips=[clip(), clip()])
    elif bad == "arm":
        scores[key].pop("diagonal")
    elif bad == "threshold":
        current[key]["threshold"] = 0.5
    elif bad == "time":
        current[key]["trace"][0][-1] = float("nan")
    elif bad == "negative":
        cuts["diagonal"] = -0.1
    elif bad == "boolean":
        cuts["elastic"] = False
    elif bad == "nonfinite":
        cuts["elastic"] = float("inf")
    with pytest.raises(Invalid) as err:
        lab.summarize(cases, current, scores, cuts)
    assert "secret-sentinel" not in str(err.value)


def test_raw_margin_rounding_precedes_the_strict_cut(population):
    cases, current, _ = population
    k = next(iter(cases))
    scores = _scores()
    scores["diagonal"][0] += 4e-9
    scores["elastic"][0] += 6e-9
    row = lab._wave(cases[k], current[k], scores, CUTS)
    assert row["diagonal"]["absent"] == row["elastic"]["crossings"] == 1
    assert scores["diagonal"][0] != CUTS["diagonal"]


def test_zero_uncovered_denominator_and_detection_without_crossing(population):
    cases, current, scores = _sample(population)
    for key in _literal(cases)[:5]:
        current[key]["detected"] = 1
    report = lab.summarize(cases, current, scores, CUTS)
    groups = report["groups"]
    assert groups["off_literal"]["current"]["detected_without_crossing"] == 5
    empty = groups["off_literal_undetected_without_crossing"]
    assert empty["n"] == 0
    assert all(n == 0 for n in empty["elastic"].values())
    for method in CUTS:
        assert "no_potential_literal_off" in report["vetoes"][method]


def test_ordinary_channels_keep_separate_first_clocks_despite_joint_geometry(
    population,
):
    cases, _, _ = population
    case = next(iter(cases.values()))
    row = event(case, "unpublished", "current")
    _ordinary(row, 9, 0.4)
    _ordinary(row, 96, 0.0, 0.55)
    wave = lab._wave(case, row, _scores(), CUTS)
    assert wave["primary"]["premature"] == wave["current"]["premature"] == 1
    assert wave["bank"]["late"] == wave["bank"]["after_speech"] == 1
    assert wave["current"]["crossings"] == 1
