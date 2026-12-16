"""Deterministic TD1 search checks using tiny synthetic probability tables."""

import numpy as np
import pytest

import tdt_search as t
from experiment import Invalid


def logits(*values):
    return np.array(values, dtype=np.float32)


def duration(index=1):
    return logits(*(int(i == index) * 100 for i in range(5)))


def read(step, wide=False, length=2):
    return t.decode(
        length=length, vocabulary=4, blank=3, start=(), step=step, wide=wide
    )


def test_paths_can_differ_despite_same_first_frame_and_duration_policy():
    def step(at, last, state):
        if at == 0:
            assert last == 3 and state == ()
            return logits(3, 2.9, -10, -20), duration(), (last,)
        if last == 1:
            return logits(-1, 9, -5, -5), duration(), state + (last,)
        return logits(1, 1, 1, 1), duration(), state + (last,)

    greedy, n = read(step)
    beam, m = read(step, True)
    assert greedy.tokens == (0, 0) and n == 2
    assert beam.tokens == (1, 1) and m == 4 and beam.score > greedy.score


def test_blank_resets_counter_but_not_recurrent_state_or_last_token():
    seen = []

    def step(at, last, state):
        seen.append((at, last, state))
        which = [0, 3, 1, 3][len(seen) - 1]
        return (
            logits(*(int(v == which) for v in range(4))),
            duration(0),
            state + (last,),
        )

    path, n = read(step)
    assert n == 4 and path.tokens == (0, 1)
    assert seen == [(0, 3, ()), (0, 0, (3,)), (1, 0, (3,)), (1, 1, (3, 0))]
    assert path.state == (3, 0)


def test_zero_duration_forced_after_ten_only_and_reset():
    path, n = read(lambda *a: (logits(2, 1, 1, 1), duration(0), None), length=3)
    assert path.tokens == (0,) * 30 and path.steps == ((0, 0),) * 30 and n == 30


@pytest.mark.parametrize("wide", [False, True])
def test_exhaustion_ties_lowest_index_and_overshoot(wide):
    path, n = read(
        lambda *a: (logits(2, 2, 2, -2), logits(-2, -1, -1, 5, 5), None), wide=wide
    )
    assert n == 1 and path.tokens == (0,) and path.steps == ((0, 3),)
    assert path.score == pytest.approx(
        -np.log(3 + np.exp(-4)) - np.log(2 + 2 * np.exp(-6) + np.exp(-7))
    )


def test_last_blank_is_retained_as_an_option_and_cutoffs_are_stable():
    assert t._top(logits(3, 4, 3, 3, 3), 4, True) == [1, 0, 2, 4]
    assert t._top(logits(3, 4, 3, 3, 3), 1, True) == [1, 0, 2]
    assert t._top(logits(3, 4, 3, 3, 3), 4, False) == [1]


def test_merge_preserves_only_best_state_and_three_prefixes():
    bucket = {}
    for token, score in ((3, -4), (1, -2), (1, -3), (2, -2), (0, -2), (1, -1), (3, -2)):
        t._offer(bucket, t.Hypothesis((token,), (), score, score))
    assert sorted(bucket) == [(0,), (1,), (2,)] and bucket[(1,)].state == -1


def test_later_step_never_consumes_a_sibling_state():
    def step(at, last, state):
        if at == 0:
            assert state == ()
            return logits(1, 1, 1, 1), duration(1), (last,)
        if at == 1:
            assert last in (3, 0, 1)
            assert state == (() if last == 3 else (3,))
        return logits(0, 0, -1, 1), duration(1), state + (last,)

    _, n = read(step, True, length=3)
    assert n == 7


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("position", [0, 1])
def test_each_head_rejects_nonfinite_logits(bad, position):
    scores = [logits(3, 2, 1, 1), duration()]
    scores[position][-1] = bad
    with pytest.raises(Invalid, match="td1_logits"):
        read(lambda *a: (*scores, None), True)


@pytest.mark.parametrize("n", [0, 129, -10, True, 1.0])
def test_bad_frame_count_never_enters_the_decoder(n):
    with pytest.raises(Invalid, match="td1_shape"):
        read(lambda *a: pytest.fail(), length=n)


def test_overflowing_beam_is_bounded_independently_of_zero_duration():
    hyp, calls = read(
        lambda *a: (logits(1, 2, 3, 4), duration(0), None), True, length=4
    )
    assert calls <= 4 * 10 * 3 and hyp.tokens == () and hyp.steps == ((3, 0),) * 4


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("shift", [2**100, -(2**100)])
def test_large_common_offsets_leave_both_head_probabilities_intact(shift, wide):
    def step(*_):
        return (
            logits(*(shift for _ in range(4))),
            logits(*(shift for _ in range(5))),
            None,
        )

    # Duration zero. Greedy emits ten tied pieces, while the beam prefers
    # the single blank path. Both heads are uniform on every visit.
    path, _ = read(step, wide=wide, length=1)
    assert len(path.steps) == (1 if wide else 10)
    assert path.score == pytest.approx(-len(path.steps) * np.log(20))


@pytest.mark.parametrize("head", ["tokens", "durations"])
def test_cancellation_can_change_the_winning_transcript(head):
    def step(at, last, _):
        if at == 0:
            return logits(0, 0, -100, -100), duration(), None
        if last != 0:
            return logits(2, 0, 0, 0), duration(), None
        # The branch from 0 has probability 1/4 or 1/2 at its next step.
        # A large logit offset must not turn it into certainty.
        high = 2**100
        if head == "tokens":
            return logits(high, high, high, high), duration(), None
        return logits(100, 0, 0, 0), logits(0, high, high, 0, 0), None

    path, _ = read(step, wide=True)
    assert path.tokens == (1, 0)


def test_small_nonzero_competitors_are_not_rounded_to_certainty():
    def step(*_):
        return logits(0, -40, -40, -40), logits(-40, 0, -40, -40, -40), None

    path, _ = read(step, length=1)
    expected = -np.log1p(3 * np.exp(-40)) - np.log1p(4 * np.exp(-40))
    assert path.score == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32, np.bool_, object])
def test_no_mixed_precision_or_type_coercion_between_heads(position, dtype):
    heads = [logits(1, 2, 3, 4), duration()]
    heads[position] = heads[position].astype(dtype)
    with pytest.raises(Invalid, match="^td1_logits$"):
        read(lambda *_: (*heads, None))


def test_extreme_finite_fp32_heads_are_read_only_and_subtracted_in_double():
    limit = np.finfo(np.float32).max
    tokens = logits(-limit, limit, -limit, limit)
    durations = logits(-limit, limit, -limit, -limit, -limit)
    tokens.flags.writeable = durations.flags.writeable = False
    with np.errstate(all="raise"):
        path, _ = read(lambda *_: (tokens, durations, None), length=1)
    assert path.tokens == (1,) and path.score == pytest.approx(-np.log(2))


@pytest.mark.parametrize(
    "bad",
    [dict(vocabulary=4.0), dict(blank=True), dict(wide=1), dict(wide=np.bool_(True))],
)
def test_search_configuration_never_coerces_types(bad):
    options = dict(length=1, vocabulary=4, blank=3, wide=True)
    with pytest.raises(Invalid, match="^td1_shape$"):
        t.decode(**(options | bad), start=(), step=lambda *_: pytest.fail())
