"""WE2. Compare the vectorized path with a full scalar DP on artificial vectors."""

from dataclasses import replace
import math

import numpy as np
import pytest

from experiment import Invalid
import wake_elastic_metric as metric


def _reference(a, b, band):
    # Fixed starts and endpoints. No pruning, rolling rows or shared distances.
    table = np.full((13, 13), np.inf)
    table[0, 0] = 0.0
    for i in range(1, 13):
        for j in range(1, 13):
            if abs(i - j) <= band:
                local = math.fsum((a[i - 1] - b[j - 1]) ** 2) / 96
                table[i, j] = local + min(
                    table[i - 1, j - 1], table[i - 1, j] + 0.05, table[i, j - 1] + 0.05
                )
    return table[-1, -1] / 12


def _spikes(positions):
    x = np.zeros((len(positions), 12, 96))
    x[np.arange(len(positions)), positions] = 1.0
    return x


def test_edges_band_side_penalty_and_scale():
    zero = np.zeros((12, 96))
    for a, b, expected in [
        (_spikes([0])[0], zero, 1.0),
        (_spikes([11])[0], zero, 1.0),
        (*_spikes([3, 4]), 0.10),
        (*_spikes([3, 5]), 0.20),
        (*_spikes([3, 6]), 2.0),
    ]:

        def local(i, j):
            return metric._cost(a[i], b[j])

        assert metric._elastic(local) == pytest.approx(expected / 12)
        assert metric._diagonal(local) == pytest.approx(_reference(a, b, 0))


def test_each_method_chooses_its_own_medoid_and_ties_use_first():
    assert metric.medoids(_spikes([3, 5, 7])) == dict(diagonal=0, elastic=1)
    assert metric.medoids(_spikes([7, 4])) == dict(diagonal=0, elastic=0)
    # Large common offsets should not erase small differences.
    shifted = 1e11 + _spikes([3, 5, 7])
    assert metric.medoids(shifted) == dict(diagonal=0, elastic=1)


@pytest.mark.parametrize("shared", [0, 5, 12])
def test_scalar_distance_and_combined_scoring_equal_independent_scans(shared):
    rng = np.random.default_rng(16018)
    points = rng.normal(size=(2, 15, 96)).astype(np.float32)
    center = rng.normal(size=96)
    scale = rng.uniform(0.5, 1.5, 96)
    x = (points - center) / scale
    templates = {m: rng.normal(size=(12, 12, 96)) for m in metric.METHODS}
    templates["diagonal"][:shared] = templates["elastic"][:shared]
    scores = metric.margins(x, templates)
    for m, band in (("diagonal", 0), ("elastic", 2)):
        model = metric.Model(center, scale, templates[m], 999.0, m)
        for k, wave in enumerate(x):
            expected = []
            for pos in range(4):
                d = [
                    _reference(wave[pos : pos + 12], ref, band) for ref in templates[m]
                ]
                expected.append(round(min(d[6:]) - min(d[:6]), 8))
            array = model.scan(points[k])
            assert array.shape == (4,) and array.dtype == np.float64
            np.testing.assert_array_equal(array, expected)
            np.testing.assert_array_equal(scores[m][k], array)


@pytest.mark.parametrize("method", metric.METHODS)
def test_earlier_closures_are_independent_of_future_and_batch_boundaries(method):
    rng = np.random.default_rng(86104)
    x = rng.normal(size=(534, 96)).astype(np.float32)
    refs = rng.normal(size=(12, 12, 96))
    model = metric.Model(np.zeros(96), np.ones(96), refs, 0.0, method)
    scores = model.scan(x)
    refs[:] = -1
    x[525:] *= -2
    prefix = model.scan(x[:525])
    assert len(prefix) == 514
    np.testing.assert_array_equal(model.scan(x)[:514], scores[:514])
    np.testing.assert_array_equal(prefix, scores[:514])
    for end in (12, 523, 524, 525):
        assert model.scan(x[end - 12 : end]).item() == scores[end - 12]
    assert not model.templates.flags.writeable


def test_closed_model_and_input_contract():
    model = metric.Model(
        np.zeros(96), np.ones(96), np.zeros((12, 12, 96)), 0.0, "elastic"
    )
    for change in (
        dict(cut=True),
        dict(cut=-1.0),
        dict(cut=np.inf),
        dict(method="auto"),
        dict(templates=np.zeros((12, 11, 96))),
        dict(center=np.zeros(96, np.float32)),
        dict(scale=np.zeros(96)),
        dict(scale=np.full(96, np.nan)),
    ):
        with pytest.raises(Invalid):
            replace(model, **change)
    for bad in (
        np.zeros((12, 96)),
        np.zeros((11, 96), np.float32),
        np.zeros((1, 12, 96), np.float32),
        np.zeros((12, 95), np.float32),
        np.full((12, 96), np.inf, np.float32),
    ):
        with pytest.raises(Invalid):
            model.scan(bad)
