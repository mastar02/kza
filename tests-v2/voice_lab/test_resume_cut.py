"""CR192-C. Differential and causal checks on invented frame scores."""

from itertools import product
import math

import numpy as np
import pytest

import causal_voice as voice
from resume_cut import cuts

F = 1280
LOW, HIT = math.nextafter(0.5, 0.0), 0.5


def _votes(scores, begin):
    hits = [i for i in range(begin, len(scores)) if scores[i] >= 0.5]
    return next((a, b) for a, b in zip(hits, hits[1:]) if b - a <= 2)


def _oracle(scores):
    """Both complete FT56 runs, with decision times reconstructed from closure."""
    result = {}
    for name, keep in (("pause", 4), ("retain", 6)):
        spans = voice.intervals(scores, lead=6, quiet_frames=14, keep=keep)
        result[name] = None
        if spans:
            start, end, closed = spans[0]
            decision = end + (14 - keep) * F if closed else end
            result[name] = start, end, closed, decision

    result["resume"] = result["retain"]
    if len(spans) >= 2 and spans[0][2] and spans[1][2]:
        start, _, _, decision = result["retain"]
        first, _ = _votes(scores, 0)
        last = decision // F - 15
        _, confirmed = _votes(scores, decision // F)
        finish = spans[1][1] + 8 * F
        if last - first < 12 and confirmed - last <= 32 and finish - start <= 80 * F:
            result["resume"] = start, finish, True, finish
    return result


def test_every_prefix_matches_both_batch_recipes_with_one_pass():
    for bits in product((LOW, HIT), repeat=6):
        scores = [*bits, *([LOW] * 14), HIT, LOW, HIT, *([LOW] * 14), HIT, HIT]
        for stop in range(len(scores) + 1):
            prefix = scores[:stop]
            assert cuts(iter(prefix)) == _oracle(prefix)


@pytest.mark.parametrize("scores", [[], [HIT], [0, HIT, LOW, LOW, HIT], [0] * 180])
def test_two_fresh_votes_required(scores):
    assert cuts(scores) == dict(pause=None, retain=None, resume=None)


@pytest.mark.parametrize(("width", "eligible"), [(11, True), (12, True), (13, False)])
def test_span_includes_gaps_and_excludes_an_isolated_previous_vote(width, eligible):
    # Frame 12 is inside the lead. The opening pair is at frames 17 and 19.
    first = [0] * 12 + [HIT] + [0] * 4 + [HIT, LOW, HIT] + [LOW] * (width - 4) + [HIT]
    assert len(first) == 17 + width
    scores = first + [0] * 14 + [1, 1] + [0] * 14
    out = cuts(scores)
    assert out == _oracle(scores)
    assert out["retain"] == (11 * F, (len(first) + 6) * F, True, (len(first) + 14) * F)
    assert (out["resume"] != out["retain"]) is eligible


@pytest.mark.parametrize(
    ("gap", "step", "eligible"),
    [
        (13, 1, False),  # the first clip is still open
        (14, 1, True),  # fresh votes can start immediately after the decision
        (28, 2, True),
        (29, 2, True),
        (30, 2, False),
        (30, 1, True),
        (31, 1, False),
    ],
)
def test_second_confirmation_deadline_uses_both_votes(gap, step, eligible):
    scores = [1, 1] + [LOW] * gap + [HIT] + [LOW] * (step - 1) + [HIT] + [0] * 14
    out = cuts(scores)
    assert out == _oracle(scores)
    assert (out["resume"] != out["retain"]) is eligible
    if eligible:
        assert out["resume"] == (0, len(scores) * F, True, len(scores) * F)
    if gap == 13:
        assert out["pause"][3] == len(scores) * F


@pytest.mark.parametrize("lead", [0, 5, 17, 101])
@pytest.mark.parametrize("duration", [79, 80, 81])
def test_second_decision_must_fit_first_cap_including_actual_lead(lead, duration):
    initial = [LOW] * lead + [HIT, HIT] + [LOW] * 14
    start = max(0, lead - 6)
    stop = start + duration
    scores = initial + [HIT] * (stop - len(initial) - 14) + [LOW] * 14
    second = voice.intervals(scores, lead=6, quiet_frames=14, keep=6)[1]
    assert second[2] and second[1] + 8 * F == stop * F
    first = cuts(initial)
    for n in range(len(initial), stop):
        # Neither the pending vote nor thirteen negatives can move the result.
        assert cuts(scores[:n]) == first
    closed = cuts(scores)
    assert closed == _oracle(scores)
    expected = (
        (start * F, stop * F, True, stop * F) if duration <= 80 else first["retain"]
    )
    assert closed == first | {"resume": expected}
    assert cuts(scores + [1] * 120 + [0] * 14) == closed


@pytest.mark.parametrize(
    ("hits", "quiet", "closed"),
    [
        (59, 14, True),
        (60, 14, True),
        (61, 14, False),
        (2, 0, False),
        (2, 13, False),
        (80, 0, False),
    ],
)
def test_first_closure_eof_or_cap_without_a_second_chance(hits, quiet, closed):
    scores = [0] * 17 + [HIT] * hits + [LOW] * quiet
    out = cuts(scores)
    assert out == _oracle(scores)
    assert out["pause"][2] is closed
    decision = min(len(scores), 11 + 80) * F
    for name, extra in (("pause", 10), ("retain", 8)):
        assert out[name] == (
            11 * F,
            decision - (extra * F if closed else 0),
            closed,
            decision,
        )
    assert out["resume"] == out["retain"]
    if len(scores) >= 91:
        assert cuts(scores + [LOW] * 14 + [1, 1] + [LOW] * 14) == out


def test_stop_at_second_and_never_restart_from_a_more_favorable_pair():
    short = [1, 1] + [0] * 14
    for first, eligible in (
        (short, True),
        ([1] * 13 + [0] * 14, False),
        (short + [0] * 16, True),
        (short + [0] * 17, False),
    ):
        two = cuts(first + short)
        assert two == _oracle(first + short)
        assert cuts(first + short + short) == two
        assert (two["resume"] != two["retain"]) is eligible


def test_an_isolated_vote_after_first_closure_does_not_open_a_second_interval():
    first = [HIT, HIT] + [LOW] * 14
    single = first + [HIT] + [LOW] * 14
    assert cuts(single) == cuts(first)
    # The next pair confirms at 32, 33 or 34. The inclusive deadline is 33.
    for extra in (0, 1, 2):
        scores = single + [LOW] * extra + first
        out = cuts(scores)
        assert out == _oracle(scores)
        assert (out["resume"] != out["retain"]) is (extra <= 1)


def test_late_votes_crossing_threshold_and_python_types():
    scores = np.array([0] * 300 + [LOW, HIT, LOW, HIT] + [0] * 14, dtype=np.float64)
    result = cuts(scores)
    assert result == _oracle(scores)
    assert result["pause"] == (295 * F, 308 * F, True, 318 * F)
    for cut in result.values():
        assert type(cut) is tuple and tuple(map(type, cut)) == (int, int, bool, int)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        np.bool_(False),
        np.timedelta64(1, "s"),
        "0",
        {},
        [],
        -0.01,
        1.1,
        math.nan,
        math.inf,
        -math.inf,
    ],
)
def test_invalid_suffix_rejected_even_after_a_complete_pair_or_cap(bad):
    for prefix in ([], [1] * 80, ([1, 1] + [0] * 14) * 2):
        with pytest.raises(ValueError, match="^ft56v_score$"):
            cuts(iter([*prefix, bad]))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "",
        b"",
        bytearray(),
        {},
        np.array(True),
        np.zeros((2, 2)),
        np.zeros(4, dtype=bool),
    ],
)
def test_reject_invalid_containers(bad):
    with pytest.raises(ValueError, match="^ft56v_score$"):
        cuts(bad)
