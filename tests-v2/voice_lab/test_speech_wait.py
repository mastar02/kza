"""Causal timing and invalidation for the synthetic pause experiment."""

from itertools import product
import math
import random

import numpy as np
import pytest

from causal_voice import FRAME
from speech_wait import Cut, plan, project


def _cut(first, stop, decision, count=1):
    return Cut(first * FRAME, stop * FRAME, decision * FRAME, count)


def _first():
    # Second hit at 13, last frame of the first quiet run at 22.
    return [0.0] * 12 + [0.5, 0.5] + [0.0] * 9


def test_no_fabricated_final_at_the_end_of_a_finite_recording():
    for tail in range(13):
        x = _first() + [0.0] * tail
        pair = plan(iter(x))
        assert pair.provisional == (_cut(5, 23, 31) if tail >= 8 else None)
        assert pair.final == (_cut(5, 23, 35) if tail == 12 else None)
        assert pair.reason == ("closed" if tail == 12 else "window")


def test_return_exactly_at_deadline_supersedes_the_first_cut():
    x = _first() + [0.0] * 10 + [0.9, 0.5]
    wait = plan(x)
    assert wait.reason == "incomplete" and wait.final is None
    assert plan(_first() + [0.0] * 9 + [0.8, 0.0, 0.8]).reason == "incomplete"
    assert wait.provisional == _cut(5, 23, 31)
    settled = plan(x + [0.1] * 21)
    assert settled.final == _cut(5, 44, 56, 2)
    assert settled.provisional == wait.provisional
    # A lone hit at the deadline is insufficient, even if the next frame hits.
    for suffix in ([], [0.9], [0.6] * 110):
        assert plan(_first() + [0.0] * 11 + [0.8] + suffix).final == _cut(5, 23, 35)


def test_votes_clear_and_exact_quiet_threshold_is_not_quiet():
    assert plan([0.5, 0.0, 0.0, 0.5] + [0.0] * 40).reason == "absent"
    x = [0.5, 0.0, 0.5] + [0.0] * 8 + [0.25] + [0.0] * 21
    assert plan(x).final == _cut(0, 21, 33)
    y = _first() + [0.8, 0.8] + [0.1] * 9 + [0.6, 0.6] + [0.0] * 21
    assert plan(y).final == _cut(5, 45, 57, 3)


def test_full_guard_history_and_capacity_have_distinct_limits():
    assert plan([0.8] * 84 + [0.0] * 80).reason == "capacity"
    assert plan([0.8] * 75 + [0.0] * 21).final == _cut(0, 84, 96)
    assert plan([0.8] * 76 + [0.0] * 21).reason == "capacity"
    assert plan(_first() + [0.0] * 12, history=7).final == _cut(0, 23, 35)
    # Longest legal concatenation is 87 whole 80 ms frames (7 s cap).
    for n in (87, 88):
        trace = [0.7] * 60 + [0.0] * 9 + [0.5] * (n - 78) + [0.0] * 21
        trial = plan(trace)
        assert trial.final == (_cut(0, 87, 99, 2) if n == 87 else None)
        assert trial.reason == ("closed" if n == 87 else "limit")
    assert plan([0.8] * 75 + [0.0] * 21, history=7).reason == "closed"
    assert plan([0.1] * 20 + [0.8] * 68 + [0.0] * 21, history=7).reason == "limit"


def test_one_read_is_charged_if_the_longer_gate_never_opens():
    calls = []

    def charge(a, b):
        calls.append((a, b))
        return 200_000_000

    p = project(_first() + [0.0] * 8, charge)
    assert calls == [(5 * FRAME, 23 * FRAME)]
    assert p.final is None and p.sequential_ns is p.overlap_ns is None
    assert p.work_ns == 200_000_000 and p.calls == 1
    p = project([], charge)
    assert p.final is None and p.work_ns == p.calls == 0
    assert len(calls) == 1


@pytest.mark.parametrize("copies", [1, 2, 4])
def test_identical_interval_never_releases_before_the_long_close(copies):
    duration = 200_000_000
    p = project(_first() + [0.0] * 12, lambda a, b: duration, copies=copies)
    assert p.final == _cut(5, 23, 35)
    assert p.work_ns == copies * duration and p.calls == copies
    assert p.sequential_ns == 35 * 80_000_000 + copies * duration
    assert p.overlap_ns == max(35 * 80_000_000, 31 * 80_000_000 + p.work_ns)


def test_changed_interval_waits_for_the_worker_and_uses_only_the_final_read():
    durations = {
        (5 * FRAME, 23 * FRAME): 1_500_000_000,
        (5 * FRAME, 44 * FRAME): 200_000_000,
    }
    x = _first() + [0.1] * 10 + [0.8, 0.9] + [0.0] * 21
    p = project(x, lambda a, b: durations.pop((a, b)), copies=2)
    assert not durations and p.calls == 4
    assert p.final == _cut(5, 44, 56, 2)
    assert p.work_ns == 3_400_000_000
    assert p.overlap_ns == 31 * 80_000_000 + p.work_ns
    assert p.sequential_ns == 56 * 80_000_000 + 400_000_000
    assert p.overlap_ns > p.sequential_ns


@pytest.mark.parametrize("bad", [True, 0, -1, 0.1, None, math.inf])
def test_costs_are_measured_positive_nanoseconds(bad):
    with pytest.raises(ValueError):
        project(_first() + [0.0] * 13, lambda *_: bad)


@pytest.mark.parametrize(
    "bad", [None, math.nan, math.inf, -0.01, 1.01, True, np.bool_(True)]
)
def test_corruption_after_a_valid_decision_aborts_the_measurement(bad):
    with pytest.raises(ValueError):
        project(_first() + [0.0] * 25 + [bad], lambda *_: pytest.fail("invalid suffix"))


@pytest.mark.parametrize(
    "option",
    [
        {"preview": True},
        {"preview": -1},
        {"preview": 12, "settle": 8},
        {"settle": 0},
        {"settle": 12.0},
        {"history": False},
        {"history": 1},
    ],
)
def test_only_the_preregistered_grid_is_replayable(option):
    with pytest.raises(ValueError):
        plan([], **option)


@pytest.mark.parametrize("bad", [True, 0, 3, -1, 2.0])
def test_only_declared_bursts_are_scored(bad):
    with pytest.raises(ValueError):
        project([], lambda *_: 42, copies=bad)


def test_decisions_are_invariant_to_suffixes_and_known_at_their_last_frame():
    rng = random.Random(20261224)
    highs = [0.02, 0.20, 0.25, 0.49, 0.5, 0.9]
    tested = 0
    for (preview, settle), history in product(
        ((0, 12), (4, 12), (8, 12), (8, 20), (12, 20)), (0, 7)
    ):
        options = dict(preview=preview, settle=settle, history=history)
        for _ in range(24):
            frames = [rng.choice(highs) for _ in range(rng.randrange(1, 42))]
            frames.extend([0.0] * rng.randrange(5, 26))
            frames.extend([0.6, 0.8] + [0.1] * 40)
            row = plan(iter(frames), **options)
            for field in ("provisional", "final"):
                observed = getattr(row, field)
                if observed is None:
                    continue
                tested += 1
                end = observed.decision // FRAME
                assert getattr(plan(frames[: end - 1], **options), field) is None
                for rest in ([], [1.0] * 24, [0.0] * 23):
                    assert (
                        getattr(plan(frames[:end] + rest, **options), field) == observed
                    )
    assert tested > 440
