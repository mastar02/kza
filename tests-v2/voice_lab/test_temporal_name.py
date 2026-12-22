"""WK233-T. Invented numeric windows only. Never read synthesis or a model."""

import json
from dataclasses import replace
from importlib import import_module

import pytest
from experiment import Invalid

np = pytest.importorskip("numpy")
lab = import_module("temporal_name")
base = lab.sc2
source = lab.source


def tracks():
    return [
        source.Track(v, i, item.role, profile, 0, 1.0)
        for v in range(3)
        for i, item in enumerate(source.inventory())
        for profile in source.PROFILES
    ]


def test_temporal_sign_context_and_steps_match_an_independent_reference():
    data = np.random.default_rng(10).normal(size=(4, 3, 20, 512)).astype(np.float32)
    data[0] = 0
    data[1, 0, 10] = np.finfo(np.float32).max
    data[2, 1, 4] = 1e-20
    original = data.copy()

    def unit(x):
        return x / max(1e-12, np.linalg.norm(x))

    expected = []
    for row in data.astype(float):
        columns = []
        for layer in row[:2]:
            u = [unit(x) for x in layer]
            columns.append(unit(np.mean(u[4:10], axis=0) - np.mean(u[2:4], axis=0)))
            delta = [(u[i] - u[i - 1]) * (1 if i < 10 else 0.5) for i in range(4, 13)]
            columns.append(unit(np.concatenate(delta)))
        expected.append(np.concatenate(columns) / 2)
    actual = lab._project(data)
    assert actual.shape == (4, 10240) and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(data, original)
    data[:, 2] = 4
    data[:, :, :2] = -5
    data[:, :, 13:] = 9
    np.testing.assert_array_equal(lab._project(data), actual)


def test_pairing_preserves_voice_template_style_and_profile_in_all_folds():
    data = tracks()
    grid = base._grid(data)
    pairs = lab._pairs(data)
    assert pairs.shape == (576, 2)
    assert len(np.unique(pairs)) == 1152
    for i, j in pairs:
        a, b = data[i], data[j]
        assert (a.role, b.role) == ("initial", "rival")
        assert a.voice == b.voice and a.profile == b.profile
        assert b.item == a.item + 1 and a.item % 2 == 0
        assert grid.template[i] == grid.template[j]
    for _, _, train, test in base._folds(grid, np.arange(len(data))):
        assert len(train) == 774 and len(test) == 129
        for rows, n in ((train, 288), (test, 48)):
            local = lab._complete(pairs, rows, len(data))
            assert len(local) == n
            assert set(rows[local[:, 0]]) == set(rows[grid.role[rows] == 0])
            assert set(rows[local[:, 1]]) == set(rows[grid.role[rows] == 1])


def test_pair_weighted_dual_equals_explicit_primal_with_incomplete_pairs():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(12, 5))
    roles = np.array([0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 4, 4])
    pairs = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    rows = np.array(
        [8, 10, 1, 4, 0, 11, 7, 9, 3, 2]
    )  # unmatched 4 and 7 stay individual
    dual, bias = lab._solve(x @ x.T, roles, pairs, rows)
    design = np.column_stack((x, np.ones(len(x))))
    y = np.where(roles[rows] == 0, 1.0, -1.0)
    masses = np.array([6, 3, 1, 1, 1], float) / 12
    w = np.sqrt(len(rows) * masses[roles[rows]] / np.bincount(roles[rows])[roles[rows]])
    scale = np.sqrt(len(rows) / 8)
    a = np.vstack(
        (
            w[:, None] * design[rows],
            scale * (design[[0, 2]] - design[[1, 3]]),
            np.sqrt(0.1) * np.eye(6)[:5],
        )
    )
    target = np.r_[w * y, 2 * scale, 2 * scale, np.zeros(5)]
    primal = np.linalg.lstsq(a, target, rcond=None)[0]
    np.testing.assert_allclose(
        np.r_[x[rows].T @ dual, bias], primal, atol=1e-12, rtol=1e-12
    )
    baseline = np.linalg.lstsq(
        np.delete(a, [10, 11], 0), np.delete(target, [10, 11]), rcond=None
    )[0]
    assert np.linalg.norm(primal - baseline) > 0.01


def test_no_fallback_to_unpaired_or_incomplete_control_population():
    role = np.array([0, 1, 0, 1, 2, 3, 4])
    pairs = np.array([[0, 1], [2, 3]])
    with pytest.raises(Invalid, match="wk233_missing_pairs"):
        lab._solve(np.eye(7), role, pairs, np.array([0, 3, 4, 5, 6]))
    for omitted in [4, 5, 6]:
        with pytest.raises(Invalid, match="wk233_missing_class"):
            lab._solve(np.eye(7), role, pairs, np.delete(np.arange(7), omitted))


def test_excluded_rows_cannot_affect_outer_weights_or_inner_cut():
    # One complete pair and one of each extra control per voice x template.
    roles = np.tile(np.arange(5), 12)
    grid = base._Grid(
        np.repeat(np.arange(3), 20), np.tile(np.repeat(np.arange(4), 5), 3), roles
    )
    pairs = np.flatnonzero(roles == 0)[:, None] + np.arange(2)
    rows = np.arange(len(roles))
    valid = np.ones(len(roles), bool)
    x = np.random.default_rng(58).normal(size=(len(roles), 6))
    v, t, train, test = next(base._folds(grid, rows))
    excluded = (grid.voice == v) | (grid.template == t)

    def solve():
        gram = x @ x.T
        inner = lab._crossfit(gram, valid, grid, pairs, train)
        assert np.isnan(inner[excluded]).all()
        assert np.isfinite(inner[train]).all()
        coef, bias = lab._solve(gram, roles, pairs, train)
        return coef, bias, lab._cut(inner, valid, grid, train), inner[train]

    expected = solve()
    x[excluded] *= -300
    valid[excluded] = False
    assert np.all(excluded[test])
    for a, b in zip(expected, solve(), strict=True):
        np.testing.assert_array_equal(a, b)


def test_cut_limits_each_voice_and_role_ignoring_invalid_and_unrequested_scores():
    # 100 rivals allow one crossing. 99 in a separate role allow none.
    role = np.r_[np.ones(100, int), np.full(99, 2), 1, 1, 0, 0]
    voice = np.r_[np.zeros(199, int), 1, 1, 1, 0]
    grid = base._Grid(voice, np.zeros(len(role), int), role)
    valid = np.ones(len(role), bool)
    valid[200] = False
    scores = np.r_[np.arange(100), np.full(99, 96.0), 97, 900, 0, 0]
    rows = np.arange(len(role))
    assert lab._cut(scores, valid, grid, rows) == 98
    scores[100] = 98.5
    assert lab._cut(scores, valid, grid, rows) == 98.5
    scores[199] = 99
    assert lab._cut(scores, valid, grid, rows) == 99
    assert lab._cut(scores, valid, grid, rows[voice == 0]) == 98.5
    scores[199] = np.nan
    with pytest.raises(Invalid, match="wk233_calibration"):
        lab._cut(scores, valid, grid, rows)


def sparse():
    data = tracks()
    grid = base._grid(data)
    # The real 1,548 metadata rows, only 60 usable windows and one scalar
    # broadcast along the hidden axis. No synthetic waveform or encoder.
    x = np.zeros((len(data), 3, 20, 1), dtype=np.float32)
    valid = np.zeros(len(data), bool)
    for _, _, _, test in base._folds(grid, np.arange(len(data))):
        for role in range(5):
            i = test[grid.role[test] == role][0]
            x[i] = 1
            x[i, :, 5 if role == 0 else 6] = -1
            valid[i] = True
    return np.broadcast_to(x, (*x.shape[:3], 512)), valid, data


def test_nested_training_separates_equal_pools_and_repeats_without_annotation_leakage():
    x, valid, data = sparse()
    valid.flags.writeable = False
    i, j = np.flatnonzero(valid)[:2]
    original = base._project(x[[i, j]], "joint")
    np.testing.assert_allclose(original[0], original[1], atol=1e-14)
    model, report = lab.fit(x, valid, data)
    assert report["model"]["parameter_bytes"] == 81936
    assert report["pairs"] == dict(total=576, valid=12)
    assert report["model"]["sha256"] == model.fingerprint()
    assert not model._weights.flags.writeable
    assert not np.shares_memory(x, model._weights)
    assert len(report["oof"]["folds"]) == 12
    for fold in report["oof"]["folds"]:
        assert (
            fold["train"],
            fold["train_valid"],
            fold["test"],
            fold["valid_pairs"],
        ) == (774, 30, 129, 6)
    cells = report["oof"]["selected"]["by_role"]
    assert cells["initial"]["n"] == 576 and cells["initial"]["no_onset"] == 564
    assert cells["initial"]["crossings"] == 12
    assert cells["controls"]["n"] == 972 and cells["controls"]["crossings"] == 0
    changed = [replace(t, onset=87, rate=0.72) for t in data]
    other, again = lab.fit(x, valid, changed)
    assert json.dumps(report, sort_keys=True, allow_nan=False) == json.dumps(
        again, sort_keys=True, allow_nan=False
    )
    assert other.fingerprint() == model.fingerprint()
    margins = model.predict(x, valid)
    assert margins.dtype == np.float64 and margins.shape == (1548,)
    assert np.all(np.isfinite(margins)) and np.all(margins[~valid] == -1.0)
    assert margins[i] > 0 and margins[j] < 0
    np.testing.assert_array_equal(margins, other.predict(x[::-1], valid[::-1])[::-1])
    assert model.predict(x[i : i + 1], valid[i : i + 1])[0] == margins[i]


def test_outer_cut_cannot_see_the_held_voice_or_template_even_individually():
    x, valid, data = sparse()
    grid = base._grid(data)
    _, original = lab.fit(x, valid, data)
    reference = original["oof"]["folds"][0]
    assert reference["voice"] == reference["template_bin"] == 0
    for exclude in (grid.voice == 0, grid.template == 0):
        # Swap the two onset shapes just in this voice or template.
        compressed = x[:, :, :, :1].copy()
        compressed[exclude, :, 5:7] = compressed[exclude, :, 5:7][:, :, ::-1]
        _, perturbed = lab.fit(np.broadcast_to(compressed, x.shape), valid, data)
        assert perturbed["oof"]["folds"][0] == reference
        assert perturbed["selection"]["cut"] != original["selection"]["cut"]


def test_training_rejects_wrong_order_and_population():
    data = tracks()
    x = np.zeros((1, 3, 20, 512), np.float32)
    valid = np.ones(1, bool)
    with pytest.raises(Invalid, match="wk233_misalignment"):
        lab.fit(x, valid, data)
    with pytest.raises(Invalid, match="sc2_grid"):
        lab.fit(x, valid, data[:-1])
    data[0], data[1] = data[1], data[0]
    with pytest.raises(Invalid, match="sc2_track"):
        lab.fit(x, valid, data)


def test_prediction_strict_ties_invalid_rows_and_precision():
    model = lab.Model(np.zeros(lab.WIDTH), 0.4 + 1e-12, 0.4)
    x = np.zeros((2, 3, 20, 512), np.float32)
    np.testing.assert_array_equal(model.predict(x, np.array([True, False])), [0, -1])
    assert not np.any(model.predict(x, np.zeros(2, bool)) > 0)
    assert replace(model, _cut=0.1).fingerprint() != model.fingerprint()


@pytest.mark.parametrize(
    "fault", ["shape", "precision", "mask", "length", "nonzero", "nan", "inf"]
)
def test_prediction_validates_even_unselected_activations(fault):
    model = lab.Model(np.zeros(lab.WIDTH), 0.0, 0.0)
    x = np.zeros((2, 3, 20, 512), np.float32)
    mask = np.array([True, False])
    error = "sc2_features"
    if fault == "shape":
        x = x[:, :, :19]
    elif fault == "precision":
        x = x.astype(np.float64)
    elif fault == "mask":
        mask = mask.astype(int)
    elif fault == "length":
        mask = mask[:1]
    else:
        x[1, 2, 19, 0] = {"nonzero": 1, "nan": np.nan, "inf": np.inf}[fault]
        error = "sc2_invalid_activation"
    with pytest.raises(Invalid, match=error):
        model.predict(x, mask)
