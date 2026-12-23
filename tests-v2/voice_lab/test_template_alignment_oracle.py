"""DT751. Forward scalar relaxation and synthetic, analytically priced paths."""

from math import inf, sumprod

import numpy as np
import pytest


def _oracle(templates, steps, low, high):
    """Send each reachable prefix to its successors, indexing the next unused steps."""
    samples = steps.tolist()
    n = len(samples)
    answers = []
    for template in templates.tolist():
        cost = [
            [max(0.0, min(2.0, 1.0 - sumprod(x, y))) for y in samples] for x in template
        ]
        best = [[inf] * (n + 1) for _ in range(25)]
        for start in range(low, high + 1):
            best[0][start] = 0.0
        for i in range(24):
            for j in range(n):
                prefix = best[i][j]
                if prefix == inf:
                    continue
                here = cost[i][j]
                best[i + 1][j + 1] = min(best[i + 1][j + 1], prefix + here)
                if j + 2 <= n:
                    stretch = prefix + (here + cost[i][j + 1]) / 2
                    best[i + 1][j + 2] = min(best[i + 1][j + 2], stretch)
                if i + 2 <= 24:
                    compress = prefix + here + cost[i + 1][j]
                    best[i + 2][j + 1] = min(best[i + 2][j + 1], compress)
        answers.append([value / 24 for value in best[24][1:]])
    return np.array(answers, dtype=np.float64)


def _kernel(templates, steps, low, high):
    from template_alignment import costs

    out = costs(templates, steps, low, high)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64
    assert out.shape == (len(templates), len(steps))
    return out


# Orthonormal, centred vectors with exact dyadic coordinates.
A, B, C = np.kron(np.eye(3, 6), [0.5, -0.5, 0.5, -0.5])
_solvers = pytest.mark.parametrize(
    "solve", [_oracle, _kernel], ids=["oracle", "kernel"]
)


@_solvers
def test_all_and_only_reachable_durations(solve):
    templates = np.array([[row] * 24 for row in (A, B, -A)])
    for low, high in [(0, 0), (3, 15), (16, 16), (52, 64), (53, 64), (64, 64)]:
        # Every move charges once per consumed template step on constant inputs.
        # Exclusive ends span start+12 through start+48, with no gaps.
        expected = np.full((3, 64), inf)
        expected[:, low + 11 : high + 48] = np.arange(3)[:, None]
        np.testing.assert_array_equal(
            solve(templates, np.array([A] * 64), low, high), expected
        )


@_solvers
def test_warp_prices_and_illegal_three_step_shortcuts(solve):
    def end(template, signal):
        return solve(np.array([template]), np.array(signal), 0, 0)[0, -1]

    assert end([A, B] * 12, [A, B] * 12) == 0
    # A single path must be able to compress AA and then stretch B.
    tail = [B, C] * 10
    assert end([A, A, B, C] + tail, [A, B, B, C] + tail) == 0
    # At either duration extreme the entire path is forced.
    for x, y in [(A, B), (B, A)]:
        assert end([A] * 24, [x, y] * 24) == 0.5
        assert end([x, y] * 12, [A] * 12) == 0.5
    # A third A cannot be skipped, even at a legal total duration. The cheapest
    # mismatch in the first case shares a B, in the second it costs a whole A.
    suffix = [B, C] * 12
    assert end([A] + suffix[:23], [A] * 3 + suffix[:23]) == 0.5 / 24
    assert end([A] * 3 + suffix[:21], [A] + suffix[:21]) == 1 / 24


@_solvers
def test_rounding_outside_the_unit_dot_range_is_clipped(solve):
    # Rounded unit vector with binary64 squared norm 1.0000000000000004.
    x = np.array([0.316227766016838, -0.316227766016838] * 5 + [0.0] * 14)
    paths = solve(np.array([[x] * 24, [-x] * 24]), np.array([x] * 48), 0, 0)
    assert np.all((0 <= paths[:, 11:]) & (paths[:, 11:] <= 2))


@_solvers
def test_only_the_authorised_offset_can_match_the_unique_first_step(solve):
    pattern = [A] + ([B, C] * 12)[:23]
    templates = np.array([pattern])
    steps = np.array([C] * 7 + pattern + [B] * 9)
    for low, high in [(7, 7), (2, 7), (7, 10), (5, 9), (1, 6), (8, 10)]:
        end = solve(templates, steps, low, high)[0, 7 + 24 - 1]
        assert np.isfinite(end)
        assert (end == 0) == (low <= 7 <= high)


def _random(seed, count, length):
    raw = np.random.default_rng(seed).standard_normal((24 * count + length, 24))
    raw -= raw.mean(axis=1, keepdims=True)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    return raw[:-length].reshape(count, 24, 24), raw[-length:]


@pytest.mark.parametrize(
    "count,length,low,high",
    [
        (1, 1, 0, 1),
        (2, 11, 0, 0),
        (1, 12, 0, 0),
        (3, 25, 1, 13),
        (2, 48, 0, 0),
        (4, 49, 1, 1),
        (5, 64, 0, 64),
        (3, 64, 19, 31),
    ],
)
def test_random_costs_against_scalar_paths(count, length, low, high):
    templates, steps = _random(754 + length, count, length)
    # The separate PCM silence veto is not a transition of the alignment.
    steps[length // 2] = 0
    expected = _oracle(templates, steps, low, high)
    got = _kernel(templates, steps, low, high)
    np.testing.assert_array_equal(np.isposinf(got), np.isposinf(expected))
    # sumprod and vectorised binary64 dot products may round differently.
    np.testing.assert_allclose(got, expected, rtol=0, atol=2e-15)


def test_every_prefix_is_bit_exact_including_clipped_start_windows():
    templates, steps = _random(751, 3, 64)
    whole = _kernel(templates, steps, 8, 28).copy()
    for n in range(1, len(steps) + 1):
        prefix = _kernel(templates, steps[:n], min(8, n), min(28, n))
        assert prefix.tobytes() == whole[:, :n].tobytes(), n
