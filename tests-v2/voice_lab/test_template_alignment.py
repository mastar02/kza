"""Analytical paths and synthetic prefix controls for DT752."""

import numpy as np
import pytest

from experiment import Invalid
from template_alignment import costs


@pytest.mark.parametrize(
    "size,low,high",
    [(1, 0, 0), (12, 0, 0), (64, 0, 0), (64, 3, 11), (64, 52, 64), (64, 64, 64)],
)
def test_constant_cost_and_reachable_closures(size, low, high):
    # Each of 24 template steps contributes once. Two signal steps share
    # a contribution, while one signal step can consume two template steps.
    steps = np.zeros((size, 24))
    steps[:, 0] = 1.0
    templates = np.zeros((3, 24, 24))
    templates[:, :, 0] = [[1.0], [0.0], [-1.0]]
    actual = costs(templates, steps, low, high)
    expected = np.full((3, size), np.inf)
    expected[:, low + 11 : high + 48] = [[0.0], [1.0], [2.0]]
    assert actual.shape == (3, size) and actual.dtype == np.float64
    np.testing.assert_array_equal(actual, expected)


def test_sum_all_band_products_for_each_template():
    templates = np.zeros((2, 24, 24))
    templates[0, :, :16] = 0.25
    templates[1] = -templates[0]
    steps = np.zeros((24, 24))
    steps[:, 8:] = 0.25
    # Each unit vector pair shares eight bands, so the dot is +/- 0.5.
    np.testing.assert_array_equal(costs(templates, steps, 0, 0)[:, -1], [0.5, 1.5])


def test_mixed_slopes_and_both_start_endpoints():
    # One diagonal, then (1,2), (2,1), and the remaining diagonals. The
    # unique first step makes offset 3 the only perfect start.
    template = np.eye(24)
    template[3] = template[2]
    steps = template.copy()
    steps[2] = steps[1]
    steps = np.vstack((np.zeros((3, 24)), steps))
    for low, high in ((0, 3), (3, 3), (3, 6)):
        assert costs(template[None], steps, low, high)[0, -1] == 0
    for low, high in ((0, 2), (4, 6)):
        assert costs(template[None], steps, low, high)[0, -1] > 0


def test_forced_extreme_slopes_charge_each_mismatch_at_the_right_weight():
    template = np.eye(24)
    short = template[::2].copy()
    long = np.repeat(template, 2, axis=0)
    long[0] *= -1
    long[-1] = 0
    # At 12 steps each pair incurs 0 + 1. At 48 steps the first pair
    # costs (2+0)/2 and the last costs (0+1)/2.
    assert costs(template[None], short, 0, 0)[0, -1] == 0.5
    assert costs(template[None], long, 0, 0)[0, -1] == 1.5 / 24


def test_clip_each_local_cost_before_averaging():
    template = np.eye(24)
    long = np.repeat(template, 2, axis=0)
    beyond = 1.0 + 2 * np.finfo(np.float64).eps
    long[0] *= beyond
    long[1] = 0
    assert costs(template[None], long, 0, 0)[0, -1] == 0.5 / 24
    long[0] *= -1
    assert costs(template[None], long, 0, 0)[0, -1] == 1.5 / 24


def test_all_prefixes_are_byte_exact_across_layouts_and_permutations():
    rng = np.random.default_rng(752)
    templates = rng.normal(size=(7, 24, 24))
    templates /= np.linalg.norm(templates, axis=-1, keepdims=True)
    steps = rng.normal(size=(64, 24))
    steps /= np.linalg.norm(steps, axis=-1, keepdims=True)
    templates.flags.writeable = steps.flags.writeable = False
    full = costs(templates, steps, 0, 20)
    assert np.isfinite(full[:, 11:]).all()
    for end in range(1, 65):
        prefix = np.asfortranarray(steps[:end])
        actual = costs(templates[::-1], prefix, 0, min(end, 20))
        assert actual.tobytes() == full[::-1, :end].tobytes()


@pytest.mark.parametrize(
    "bad",
    [
        [],
        np.zeros((0, 24, 24)),
        np.zeros((1, 23, 24)),
        np.zeros((1, 24, 25)),
        np.zeros((1, 24, 24), dtype=np.float32),
        np.full((1, 24, 24), np.nan),
        np.full((1, 24, 24), -np.inf),
        np.eye(24),
    ],
)
def test_reject_templates(bad):
    with pytest.raises(Invalid, match="dt752_templates"):
        costs(bad, np.eye(24), 0, 0)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((0, 24)),
        np.zeros((65, 24)),
        np.zeros((24, 23)),
        np.zeros((24, 24, 1)),
        np.zeros((24, 24), dtype=np.float32),
        np.full((24, 24), np.inf),
        np.full((24, 24), np.nan),
    ],
)
def test_reject_steps(bad):
    with pytest.raises(Invalid, match="dt752_steps"):
        costs(np.eye(24)[None], bad, 0, 0)


@pytest.mark.parametrize(
    "low,high",
    [(-1, 0), (5, 4), (0, 25), (False, 1), (0, True), (0.0, 1), (0, np.int64(2))],
)
def test_reject_invalid_start_range(low, high):
    with pytest.raises(Invalid, match="dt752_starts"):
        costs(np.eye(24)[None], np.eye(24), low, high)
