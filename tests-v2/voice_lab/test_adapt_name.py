"""SC2-M. Numeric and leakage checks with invented arrays only."""

import json
from dataclasses import replace
from importlib import import_module

import pytest
import wake_contrast_fit as source
from experiment import Invalid

np = pytest.importorskip("numpy")
lab = import_module("adapt_name")


def tracks():
    return [
        source.Track(v, i, item.role, p, 30 * source.FRAME, 1.0)
        for v in range(3)
        for i, item in enumerate(source.inventory())
        for p in source.PROFILES
    ]


def test_every_outer_and_inner_train_excludes_voice_and_all_template_variants():
    data = tracks()
    grid = lab._grid(data)
    all_rows = np.arange(len(data))
    np.testing.assert_array_equal(np.bincount(grid.role), [576, 576, 108, 108, 180])
    for i, t in enumerate(data):
        if t.role in ("initial", "rival"):
            assert grid.template[i] == (t.item // 4) % 4
    seen = np.zeros(len(data), dtype=int)
    for v, t, train, test in lab._folds(grid, all_rows):
        assert len(train) == 774 and len(test) == 129
        assert np.all(grid.voice[train] != v) and np.all(grid.template[train] != t)
        assert np.all(grid.voice[test] == v) and np.all(grid.template[test] == t)
        np.testing.assert_array_equal(np.bincount(grid.role[test]), [48, 48, 9, 9, 15])
        seen[test] += 1
        nested = []
        for w, u, inside, val in lab._folds(grid, train):
            assert len(inside) == 258 and len(val) == 129
            assert not set(grid.voice[inside]) & {v, w}
            assert not set(grid.template[inside]) & {t, u}
            assert set(grid.voice[val]) == {w} and set(grid.template[val]) == {u}
            assert len(set(grid.voice[inside])) == 1
            nested.extend(val)
        np.testing.assert_array_equal(sorted(nested), train)
    assert np.all(seen == 1)


@pytest.mark.parametrize(
    "bad",
    [
        dict(voice=False),
        dict(voice=1),
        dict(item=0.0),
        dict(item=2),
        dict(profile="media"),
        dict(role="rival"),
    ],
)
def test_reject_mixed_or_substituted_training_metadata(bad):
    data = tracks()
    data[0] = replace(data[0], **bad)
    with pytest.raises(Invalid, match="sc2_track"):
        lab._grid(data)


def test_no_training_data_outside_the_original_grid_or_annotation_as_feature():
    data = tracks()
    for corrupt in (data[:-1], data + [data[0]], list(reversed(data)), tuple(data)):
        with pytest.raises(Invalid):
            lab._grid(corrupt)
    original = lab._grid(data)
    changed = lab._grid([replace(t, onset=t.onset + 99, rate=1.1) for t in data])
    for field in ("voice", "role", "template"):
        np.testing.assert_array_equal(getattr(original, field), getattr(changed, field))
    with pytest.raises(Invalid, match="misalignment"):
        lab.fit(np.zeros((1, 3, 20, 512), np.float32), np.array([True]), data)


@pytest.mark.parametrize(
    "name,cols",
    [("layer_7", [0]), ("layer_12", [1]), ("layer_16", [2]), ("joint", [0, 1, 2])],
)
def test_temporal_pooling_matches_independent_reference_and_respects_bounds(name, cols):
    x = np.random.default_rng(3).normal(size=(5, 3, 20, 512)).astype(np.float32)
    x[1] = 0
    x[3, :, :, 0] = np.finfo(np.float32).max
    x[4, 0, 4] = 1e-20
    expected = []

    def unit(v):
        return v / max(1e-12, np.linalg.norm(v))

    for row in x.astype(float):
        windows = []
        for layer in cols:
            frames = np.array([unit(f) for f in row[layer]])
            windows.extend(
                unit(np.mean(frames[a:b], axis=0))
                for a, b in ((3, 7), (5, 9), (7, 11), (9, 13), (11, 15), (3, 15))
            )
        expected.append(np.concatenate(windows) / np.sqrt(len(windows)))
    projected = lab._project(x, name)
    np.testing.assert_allclose(projected, expected, atol=1e-14, rtol=1e-14)
    x[:, :, :3] = 9
    x[:, :, 15:] = -42
    np.testing.assert_array_equal(lab._project(x[::-1], name), projected[::-1])
    assert not projected[1].any()


def test_role_totals_and_missing_subclasses():
    role = np.repeat(np.arange(5), [6, 6, 1, 2, 3])
    w = lab._weights(role)
    totals = np.bincount(role, weights=w)
    np.testing.assert_allclose(totals / len(role), [0.5, 0.25, 1 / 12, 1 / 12, 1 / 12])
    remainder = role[role < 3]
    reduced = np.bincount(remainder, weights=lab._weights(remainder))
    np.testing.assert_allclose(reduced / len(remainder), [0.5, 0.375, 0.125])
    for r in ([1, 1], [0, 0], [0, 3, 4]):
        with pytest.raises(Invalid, match="missing_class"):
            lab._weights(np.array(r))


def test_weighted_dual_matches_independent_primal_least_squares():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(29, 7))
    role = np.arange(len(x)) % 5
    use = np.arange(21)
    sample = np.sqrt(lab._weights(role[use]))
    design = np.column_stack([x[use], np.ones(len(use))])
    a = np.vstack(
        [
            sample[:, None] * design,
            np.column_stack([np.eye(7) * np.sqrt(0.1), np.zeros(7)]),
        ]
    )
    b = np.r_[sample * np.where(role[use] == 0, 1.0, -1.0), np.zeros(7)]
    expected = np.linalg.lstsq(a, b, rcond=None)[0]
    alpha, bias = lab._ridge(x @ x.T, role, use)
    assert abs(np.sum(alpha)) < 1e-12
    np.testing.assert_allclose(
        np.r_[x[use].T @ alpha, bias], expected, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        lab._raw(x @ x[use].T, alpha, bias),
        x @ expected[:-1] + expected[-1],
        atol=1e-10,
        rtol=0,
    )


def mini():
    voice, template, role = (
        np.array(a)
        for a in zip(
            *[(v, t, r) for v in range(3) for t in range(4) for r in range(5)],
            strict=True,
        )
    )
    return lab._Grid(voice, template, role)


def test_change_every_excluded_feature_and_label_without_changing_a_fold():
    grid = mini()
    rows = np.arange(len(grid.role))
    v, t, train, test = next(lab._folds(grid, rows))
    outside = (grid.voice == v) | (grid.template == t)
    data = np.random.default_rng(99).normal(size=(len(rows), 8))
    valid = np.ones(len(rows), dtype=bool)

    def run():
        gram = data @ data.T
        scores = lab._crossfit(gram, valid, grid, train)
        assert np.isnan(scores[outside]).all()
        raw = np.stack((scores, -scores, 0.8 * scores, 1.2 * scores), axis=1)
        _, _, choice = lab._choose(raw, valid, grid, train)
        weights, bias = lab._ridge(gram, grid.role, train)
        return scores[train], weights, bias, choice

    a = run()
    data[outside] *= 12345
    grid.role[outside] = (grid.role[outside] + 1) % 5
    valid[test] = False
    b = run()
    for u, z in zip(a[:2], b[:2], strict=True):
        np.testing.assert_array_equal(u, z)
    assert a[2:] == b[2:]


def test_valid_negative_budget_is_per_voice_and_role_with_strict_ties():
    # Voice 0 has 100 rivals but only 99 mentions. Voice 1 adds a separate
    # control. One rival is allowed, while neither other group may cross.
    roles = np.r_[0, np.ones(100, int), np.full(99, 3), 0, 1]
    grid = lab._Grid(np.r_[np.zeros(200, int), 1, 1], np.zeros(202, int), roles)
    raw = np.zeros((len(roles), 4))
    raw[[0, 200]] = 1.0
    raw[1:4] = np.array([[0.9], [0.6], [0.6]])
    raw[101] = 0.55
    raw[201] = 0.5
    valid = np.ones(len(roles), bool)
    rows = np.arange(len(roles))

    def choose():
        return lab._choose(raw, valid, grid, rows)

    best, cuts, selected = choose()
    assert (
        best == 0
        and selected["control_crossings"] == 1
        and selected["initial_hits"] == 2
    )
    np.testing.assert_array_equal(cuts, np.full(4, 0.6))
    valid[100] = False
    assert choose()[2]["cut"] == 0.9 and choose()[2]["control_crossings"] == 0
    valid[1] = False
    raw[1] = 123
    raw[101] = 0.75
    assert choose()[2]["cut"] == 0.75
    raw[201] = 0.95
    assert choose()[2]["cut"] == 0.95
    valid[200] = False
    assert choose()[2]["worst_voice_hits"] == 0
    raw[0, 0] = np.nan
    with pytest.raises(Invalid, match="sc2_calibration"):
        choose()


def test_selection_order_and_best_recall_precede_parameter_cost():
    # Two voices, four positives plus 100 controls each.
    roles = np.tile(np.repeat([0, 1], [4, 100]), 2)
    grid = lab._Grid(np.repeat([0, 1], 104), np.zeros(208, int), roles)
    scores = np.zeros((len(roles), 4))
    for j, (a, b) in enumerate(((4, 2), (3, 3), (3, 3), (3, 3))):
        scores[:a, j] = 1
        scores[104 : 104 + b, j] = 1

    def best():
        return lab._choose(
            scores, np.ones(len(scores), bool), grid, np.arange(len(roles))
        )[0]

    assert best() == 1
    scores[4, 1] = 1
    assert best() == 2
    scores[4, 2] = 1
    assert best() == 3
    scores[106, 0] = 1
    assert best() == 0


def prediction_model():
    return lab.Model("layer_7", np.ones(lab._width("layer_7")), 0.2, 0.2)


def test_prediction_stays_per_row_finite_strict_and_batch_independent():
    n = lab.BATCH + 3
    x = np.random.default_rng(19).normal(size=(n, 3, 20, 512)).astype(np.float32)
    valid = np.ones(len(x), bool)
    valid[::7] = False
    x[~valid] = 0
    x[1] = 0
    before = x.copy()
    model = prediction_model()
    margin = model.predict(x, valid)
    assert (
        margin.shape == (n,)
        and margin.dtype == np.float64
        and np.isfinite(margin).all()
    )
    assert margin[1] == 0 and np.all(margin[~valid] == -1)
    assert np.any(margin > 0) and np.any(margin < -1)
    np.testing.assert_array_equal(margin[::-1], model.predict(x[::-1], valid[::-1]))
    for i in (0, 1, 2, 63, 64, n - 1):
        assert margin[i] == model.predict(x[i : i + 1], valid[i : i + 1])[0]
    np.testing.assert_array_equal(before, x)


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "inf",
        "missing",
        "nonzero",
        "mask_type",
        "mask_shape",
        "mask_length",
        "empty",
        "dtype",
        "layers",
        "width",
        "frames",
        "nested",
        "object",
    ],
)
def test_reject_bad_prediction_batches_even_if_outside_pool(fault):
    x = np.zeros((2, 3, 20, 512), np.float32)
    mask = np.array([True, False])
    if fault == "nan":
        x[0, 2, 19, 0] = np.nan
    elif fault == "inf":
        x[0, 1, 0, 0] = np.inf
    elif fault == "missing":
        mask = None
    elif fault == "nonzero":
        x[1, 0, 0, 0] = np.nextafter(np.float32(0), np.float32(1))
    elif fault == "mask_type":
        mask = mask.astype(np.int8)
    elif fault == "mask_shape":
        mask = mask[:, None]
    elif fault == "mask_length":
        mask = mask[:1]
    elif fault == "empty":
        x, mask = x[:0], mask[:0]
    elif fault == "dtype":
        x = x.astype(float)
    elif fault == "layers":
        x = x[:, :2]
    elif fault == "width":
        x = x[:, :, :, :511]
    elif fault == "frames":
        x = x[:, :, :19]
    elif fault == "nested":
        x = x[..., None]
    elif fault == "object":
        x = None
    with pytest.raises(Invalid):
        prediction_model().predict(x, mask)


def test_zero_valid_denominator_and_no_onset_cost_are_separate():
    grid = mini()
    valid = grid.role != 3
    valid[0] = False
    decisions = (grid.role == 0) & valid
    decisions[5] = False
    report = lab._metrics(grid, valid, decisions)
    positive = report["by_role"]["initial"]
    assert positive == dict(
        n=12,
        valid=11,
        no_onset=1,
        crossings=10,
        pct=83.3333,
        valid_pct=90.9091,
        missed_no_onset=1,
        missed_with_onset=1,
    )
    for by_voice in report["by_voice"].values():
        assert (
            by_voice["mention"]["valid_pct"] is None and by_voice["mention"]["pct"] == 0
        )
    decisions[0] = True
    with pytest.raises(Invalid, match="invalid_crossing"):
        lab._metrics(grid, valid, decisions)


def test_end_to_end_reproducible_nested_selection_and_small_readonly_model(monkeypatch):
    # Keep all 1,548 labels and 12 outer / 72 inner cells. A narrow
    # synthetic layer is enough to exercise the whole fitting procedure.
    monkeypatch.setattr(lab, "WIDTH", 4)
    records = tracks()
    x = np.zeros((len(records), 3, 20, lab.WIDTH), np.float32)
    grid = lab._grid(records)
    valid = np.arange(len(x)) % 13 != 0
    x[valid, 1, :, 1] = np.where(grid.role[valid, None] == 0, 1.0, -1.0)
    model, report = lab.fit(x, valid, records)
    second, again = lab.fit(x, valid, records)
    assert report == again and json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["model"]["name"] == "layer_12"
    assert report["model"]["coefficients"] == 4 * 6 + 2
    assert report["model"]["parameter_bytes"] == (4 * 6 + 2) * 8
    assert model.fingerprint() == second.fingerprint() == report["model"]["sha256"]
    assert len(report["oof"]["folds"]) == 12
    assert set(report["calibration"]) == set(lab.OPTIONS)
    for fold in report["oof"]["folds"]:
        assert fold["selection"]["name"] == "layer_12"
        assert fold["train"] == 774 and fold["test"] == 129
    for stats in (
        report["oof"]["selected"],
        report["calibration"]["layer_12"],
        report["training"],
    ):
        pos = stats["by_role"]["initial"]
        assert pos["n"] == 576 and pos["valid"] == pos["crossings"] < 576
        assert stats["by_role"]["controls"]["crossings"] == 0
    assert report["oof"]["by_recipe"]["layer_7"]["by_role"]["initial"]["crossings"] == 0
    mask = valid & (grid.role == 0)
    np.testing.assert_array_equal(model.predict(x, valid) > 0, mask)
    assert not model._weights.flags.writeable
    with pytest.raises(ValueError):
        model._weights.setflags(write=True)
    x.fill(0)
    assert model.fingerprint() == report["model"]["sha256"]
    assert all(
        s not in json.dumps(report) for s in ("Nexa", "held_out_peaks", "es_AR-")
    )
