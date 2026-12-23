"""Synthetic checks for KS842. No encoder, waveform or training framework."""

import numpy as np
import pytest

from experiment import Invalid
import ssl_temporal_inputs as inputs


@pytest.fixture
def bank(monkeypatch):
    # Keep the real row counts, all 63 steps and the partial last chunks.
    # Only narrow the feature axis to fit the independent f64 oracle.
    monkeypatch.setattr(inputs, "_WINDOW", (63, 5))
    x = np.zeros((2916, 63, 5), dtype=np.float32)
    x.flags.writeable = False
    return x, np.arange(1, 2592, 2, dtype=np.intp)


@pytest.mark.parametrize("full", [False, True])
def test_population_statistics_use_each_selected_step_and_are_immutable(bank, full):
    empty, ids = bank
    if full:
        ids = np.arange(2916, dtype=np.intp)
    x = empty.copy()
    x[:, :, 0] = np.random.default_rng(842).standard_normal((2916, 63))
    x[:, :, 1] = 3.5
    x[:, 0, 2] = 2e-5
    x[:, :, 3] = 2**23
    x[:, -1, 3] += 1  # E[x²] - E[x]² loses this small variance.
    x[ids[-1], -1, 4] = 1000
    x.flags.writeable = False
    original = x.tobytes(), ids.tobytes()
    mean, scale = inputs.statistics(x, ids)
    reference = x[ids].astype(np.float64).reshape(-1, 5)
    np.testing.assert_allclose(mean, reference.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(
        scale, np.maximum(reference.std(axis=0), 1e-5), rtol=1e-11
    )
    assert scale[1] == scale[2] == 1e-5
    assert mean[4] == 1000 / (63 * len(ids))
    for v in (mean, scale):
        assert v.dtype == np.float64 and v.shape == (5,)
        assert not np.shares_memory(v, x)
        with pytest.raises(ValueError):
            v.flags.writeable = True
    normalized = np.clip((reference[-63:] - mean) / scale, -5, 5).astype(np.float32)
    np.testing.assert_array_equal(inputs.transform(x[ids[-1]], mean, scale), normalized)
    assert (x.tobytes(), ids.tobytes()) == original


def test_other_rows_never_enter_the_fit_or_its_finite_check(bank):
    x, ids = bank
    rows = np.ones(len(x), dtype=bool)
    rows[ids] = False
    other = x.copy()
    other[rows] = [np.nan, -np.inf, np.inf, 99, -800]
    other.flags.writeable = False
    expected = inputs.statistics(x, ids)
    for a, b in zip(expected, inputs.statistics(other, ids), strict=True):
        assert a.tobytes() == b.tobytes()
    with pytest.raises(Invalid, match="^ks842_features$"):
        inputs.statistics(other, np.arange(2916, dtype=np.intp))
    for value in (np.inf, np.nan, -np.inf):
        bad = x.copy()
        bad[ids[-1], -1, -1] = value
        bad.flags.writeable = False
        with pytest.raises(Invalid, match="^ks842_features$"):
            inputs.statistics(bad, ids)


def test_only_ordered_exact_indices_of_either_size(bank):
    x, ids = bank
    for bad in (
        None,
        ids.tolist(),
        ids[:, None],
        ids.astype(np.float64),
        ids.astype(bool),
        ids.astype(np.uintp),
        ids.view(np.dtype(np.intp, metadata={"tag": 1})),
        ids[:-1],
        np.arange(1297, dtype=np.intp),
        np.arange(2915, dtype=np.intp),
        ids[::-1],
        np.repeat(ids[:648], 2),
        ids - 2,
        ids + (2916 - ids[-1]),
    ):
        with pytest.raises(Invalid, match="^ks842_indices$"):
            inputs.statistics(x, bad)


def test_training_requires_complete_frozen_c_float32(bank):
    x, ids = bank
    for bad in (
        None,
        x.copy(),
        x[:-1],
        x[:, :-1],
        x[:, :, :-1],
        x[::-1],
        x.view(np.int32),
        x.view(np.dtype(np.float32, metadata={"tag": 1})),
        x.view(np.ma.MaskedArray),
    ):
        with pytest.raises(Invalid, match="^ks842_training$"):
            inputs.statistics(bad, ids)


def test_transform_agrees_by_row_and_reordered_batch_with_f64_normalization():
    rng = np.random.default_rng(842)
    x = rng.standard_normal((35, 63, 768), dtype=np.float32)
    mean = rng.standard_normal(768)
    scale = rng.uniform(0.1, 2, 768)
    x.flags.writeable = False
    expected = np.clip((x.astype(np.float64) - mean) / scale, -5, 5).astype(np.float32)
    result = inputs.transform(x, mean, scale)
    assert inputs.transform(x[::-1], mean, scale).tobytes() == result[::-1].tobytes()
    assert result.tobytes() == expected.tobytes()
    for i in (0, 31, 32, 34):
        single = inputs.transform(x[i], mean, scale)
        assert single.tobytes() == result[i].tobytes()
        assert single.shape == (63, 768)
    for out in (result, single):
        assert out.dtype == np.float32 and out.flags.c_contiguous
        assert out.flags.writeable and out.flags.owndata
        assert not any(np.shares_memory(out, a) for a in (x, mean, scale))


def test_transform_clips_after_division_and_never_rounds_the_mean_to_f32():
    x = np.ones((63, 768), dtype=np.float32)
    mean = np.zeros(768)
    scale = np.ones(768)
    mean[0] = 1 + 1e-8
    scale[0] = 1e-5
    inside = np.nextafter(np.float32(5), np.float32(0))
    x[0, 1:7] = [-6, -5, -inside, inside, 5, 6]
    mean[7:9] = [-np.finfo(float).max, np.finfo(float).max]
    scale[7:9] = 1e-5
    y = inputs.transform(x, mean, scale)
    np.testing.assert_array_equal(y[0, 7:9], [5, -5])
    assert y[0, 0] == np.float32((1 - mean[0]) / scale[0]) != 0
    np.testing.assert_array_equal(y[0, 1:7], [-5, -5, -inside, inside, 5, 5])
    y[:] = 0
    assert x[0, 1] == -6 and x[0, 6] == 6


def test_transform_rejects_invalid_windows_and_parameters():
    x = np.zeros((63, 768), dtype=np.float32)
    mean, scale = np.zeros(768), np.ones(768)
    for bad in (
        None,
        x[:0, None],
        x[None][:0],
        x[None, None],
        x[:-1],
        x[:, :-1],
        x.astype(float),
    ):
        with pytest.raises(Invalid, match="^ks842_window$"):
            inputs.transform(bad, mean, scale)
    for v in (
        None,
        scale[None],
        scale[:-1],
        scale.astype(np.float32),
        scale * np.inf,
        scale * np.nan,
    ):
        for args in ((v, scale), (mean, v)):
            with pytest.raises(Invalid, match="^ks842_statistics$"):
                inputs.transform(x, *args)
    for value in (0, -1, np.nextafter(1e-5, 0)):
        scale[-1] = value
        with pytest.raises(Invalid, match="^ks842_statistics$"):
            inputs.transform(x, mean, scale)
    x[-1, -1] = np.nan
    with pytest.raises(Invalid, match="^ks842_features$"):
        inputs.transform(x, mean, np.ones(768))
