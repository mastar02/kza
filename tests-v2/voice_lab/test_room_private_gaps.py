"""HF225 has only technical inputs. No journal or live microphone."""

from copy import deepcopy

import pytest

import room_private_gaps as study

START = 1700000000000


def _input(lo=0, hi=0):
    return [(START + round(i * 295.46), lo <= i < hi) for i in range(480)]


def test_without_publication_no_gap_can_be_explained_by_the_model():
    s = study.score(_input(9, 104), [(START, "D"), (START + 2000, "F")])
    assert s["predicted"] == s["inside"] == s["boundary"] == 0
    assert s["outside"] == s["missing"] == s["longest"] == 95
    assert s["runs"] == s["timeout_compatible"] == 1


@pytest.mark.parametrize("n", [95, 96])
def test_observations_at_different_phase(n):
    samples = _input(167, 167 + n)
    start = samples[167][0] - 1920 - (0 if n == 96 else 140)
    observed = study.score(samples, [(start, "P")])
    assert observed["inside"] == observed["predicted"] == observed["longest"] == n
    assert (
        observed["boundary"] == observed["outside"] == observed["visible_inside"] == 0
    )
    assert observed["control_n"] == 344 and observed["control_overlap"] == 0
    assert observed["control_predicted"] >= 94
    assert observed["timeout_compatible"] == 1


@pytest.mark.parametrize("kind", ["F", "D", "P"])
def test_competitor_or_followup_ends_old_window(kind):
    marks = [(START, "P"), (START + 10000, kind)]
    expected = [(START + 1920, START + 10000)]
    if kind == "P":
        expected.append((START + 11920, START + 40000))
    assert study._spans(marks) == expected
    assert study._spans([(START, "P"), (START + 1920, "F")]) == []
    assert study._spans([(START, "P"), (START + 45000, "F")]) == [
        (START + 1920, START + 30000)
    ]


def test_ambiguity_does_not_get_forced_into_a_success():
    s = study.score(_input(), [(START, "P")])
    assert s["visible_inside"] == s["predicted"] > 0
    assert s["inside"] == s["missing"] == s["runs"] == 0


def test_half_open_boundary_and_early_and_late_residuals():
    data = _input(3, 15)
    start = data[6][0] - 1920
    s = study.score(data, [(start, "P"), (data[12][0], "F")])
    assert (s["inside"], s["boundary"], s["outside"]) == (6, 3, 3)
    assert s["visible_inside"] == 0


def test_no_time_series_or_trace_in_result():
    a = _input(0, 6)
    a[-1] = (a[-1][0], True)
    b = [(START - 2000, "P")]
    frozen = deepcopy((a, b))
    result = study.score(a, b)
    assert (a, b) == frozen
    assert result["runs"] == 2 and result["longest"] == 6
    assert len(result) == 14 and all(
        type(v) is int and 0 <= v <= 480 for v in result.values()
    )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [1],
        [(START, "")],
        [(START, 1)],
        [(START, "M")],
        [(True, "P")],
        [(0, "D")],
        [(START + 1, "F"), (START, "P")],
        [(2**63, "P")],
        [(START, "F")] * 1025,
        [(START, "F", 0)],
    ],
)
def test_closed_markers_only(bad):
    with pytest.raises(ValueError, match="room_energy_invalid"):
        study.score(_input(), bad)


@pytest.mark.parametrize(
    "bad", ["row", "type", "timestamp", "jump", "back", "count", "short", "long"]
)
def test_reject_discontinuous_or_open_stream(bad):
    data = _input()
    if bad == "row":
        data[0] = None
    elif bad == "type":
        data[0] = (START, 0)
    elif bad == "timestamp":
        data[0] = (False, True)
    elif bad == "jump":
        data[1] = (START + 1001, False)
    elif bad == "back":
        data[1] = data[0]
    elif bad == "count":
        data.pop()
    else:
        stride = 250 if bad == "short" else 400
        data = [(START + stride * i, False) for i in range(480)]
    with pytest.raises(ValueError, match="room_energy_invalid"):
        study.score(data, [])


@pytest.mark.parametrize("stride", [280, 330])
def test_run_bounds_instead_of_a_fixed_number_of_polls(stride):
    samples = [(START + i * stride, 1920 <= i * stride < 30000) for i in range(480)]
    s = study.score(samples, [(START, "P")])
    assert s["longest"] not in (95, 96)
    assert s["timeout_compatible"] == 1 and s["censored"] == 0
    assert s["outside"] == s["boundary"] == s["visible_inside"] == 0


def test_moving_control_and_partial_windows():
    samples = _input(0, 12)
    s = study.score(samples, [(START + 38080, "P")])
    assert s["control_overlap"] == s["control_missing"] == s["outside"] == 12
    assert s["censored"] == 1 and s["timeout_compatible"] == 0
    assert s["inside"] == 0


def test_short_burst_can_also_have_95_missing():
    data = [
        (START + 10 * min(i, 96) + 340 * max(i - 96, 0), 0 < i < 96) for i in range(480)
    ]
    r = study.score(data, [])
    assert r["longest"] == 95 and r["timeout_compatible"] == 0 and r["censored"] == 0


@pytest.mark.parametrize(
    "marks",
    [
        [(START, "P"), (START, "F")],
        [(START, "F"), (START, "P")],
        [(START // 1000, "D")],
        [(START - 36000, "F")],
        [(START + 170000, "P")],
    ],
)
def test_inconsistent_or_tied_times_rejected(marks):
    with pytest.raises(ValueError):
        study.score(_input(), marks)
