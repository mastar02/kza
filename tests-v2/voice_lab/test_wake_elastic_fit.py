"""WE2. Artificial vectors only. Neither synthesis nor OWW is required."""

from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

from experiment import Invalid
import wake_elastic_fit as lab

source = lab.source


@pytest.fixture
def inventory():
    tracks = [
        source.Track(v, i, item.role, p, 30 * 1280, 1.0)
        for v in range(3)
        for i, item in enumerate(source.inventory())
        for p in source.PROFILES
    ]
    # Test-only fingerprints let the predictor double check each training split.
    vectors = np.broadcast_to(
        np.arange(1548, dtype=np.float32)[:, None, None], (1548, 76, 96)
    )
    return vectors, tracks


def test_all_anchor_frames_groups_and_earlier_tie(inventory):
    _, tracks = inventory
    for i, (lag, rate) in enumerate(((640, 1.0), (641, 1.0), (0, 1.1), (0, 0.9))):
        tracks[i] = replace(tracks[i], onset=tracks[i].onset + lag, rate=rate)
    x = np.broadcast_to(np.arange(76, dtype=np.float32)[None, :, None], (1548, 76, 96))
    anchors, groups = lab._training(x, tracks, lab.partitions._grid(tracks))
    assert anchors[:4, -1, 0].tolist() == [39, 40, 40, 38]
    assert anchors[:4, 0, 0].tolist() == [28, 29, 29, 27]
    assert groups[:12].tolist() == [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
    assert np.count_nonzero(groups < 0) == 396
    assert np.bincount(groups[groups >= 0]).tolist() == [96] * 12


def test_population_scaling_and_template_choice_ignore_other_roles_and_holdouts():
    groups = np.r_[np.arange(12), np.arange(12), np.arange(12), -1]
    anchors = np.zeros((37, 12, 96), np.float32)
    anchors[:24, :, 0] = np.arange(24)[:, None]
    anchors[24:] = 1e9
    # The last row is eligible for calibration only. Rows 24..35 are held out.
    center, scale, templates = lab._estimate(anchors, groups, np.r_[np.arange(24), 36])
    assert center[0] == 11.5 and scale[0] == pytest.approx(np.std(np.arange(24)))
    assert np.all(center[1:] == 0) and np.all(scale[1:] == 1e-6)
    for refs in templates.values():
        assert refs.dtype == center.dtype == scale.dtype == np.float64
        np.testing.assert_allclose(refs, (anchors[:12] - center) / scale)
    assert anchors[0, 0, 0] == 0 and anchors[23, 0, 0] == 23


def test_nested_calibration_is_disjoint_strict_and_uses_only_first_crossing(
    monkeypatch, inventory
):
    x, tracks = inventory
    grid = lab.partitions._grid(tracks)
    seen = Counter()
    held = {n: np.zeros(len(tracks), int) for n in (258, 774)}

    def estimate(anchors, groups, train):
        seen[len(train)] += 1
        np.testing.assert_array_equal(anchors[train, 0, 0], train)
        if len(train) == 1548:
            return (
                np.zeros(96),
                np.ones(96),
                dict.fromkeys(lab.METHODS, np.zeros((12, 12, 96))),
            )
        return train

    def predict(vectors, train):
        test = vectors[:, 0, 0].astype(int)
        held[len(train)][test] += 1
        assert not set(grid.voice[train]) & set(grid.voice[test])
        assert not set(grid.template[train]) & set(grid.template[test])
        assert len(train) == len(set(train)) and len(test) == len(set(test)) == 129
        scores = np.zeros((129, 65, 2))
        pos = grid.role[test] == 0
        if len(train) == 258:
            # Positive maxima must never contribute to either cut.
            scores[:, -1, :] = (test[:, None] + 1) * np.array([1.0, 2.0])
            scores[pos, 0, :] = 1e8
        else:
            cut = (train[grid.role[train] != 0].max() + 1) * np.array([1.0, 2.0])
            scores[:, 0, :] = cut  # equality at a premature frame is not a crossing
            scores[pos, 20, :] = cut + 1  # closure 32, exactly 160 ms after onset
            scores[pos, -1, :] = cut + 2  # a higher, late maximum must not replace it
            # Only this out-of-outer-fit value determines the final model cut.
            ambient = grid.role[test] == 4
            scores[ambient, -1, :] = test[ambient, None] + np.array([20000.0, 30000.0])
        return scores

    monkeypatch.setattr(lab, "_estimate", estimate)
    monkeypatch.setattr(lab, "_predict", predict)
    models, report = lab.fit(x, tracks)
    json.dumps(report, allow_nan=False)
    assert seen == {258: 18, 774: 12, 1548: 1}
    assert np.all(held[258] == 6) and np.all(held[774] == 1)
    oof = report["oof"]
    assert len(oof["folds"]) == 12 and oof["n"] == 1548
    assert all(s["n"] == 516 for s in oof["by_voice"].values())
    assert oof["initial_in_band_without_rival"] == dict(
        n=576, gained=0, lost=0, both=576, neither=0
    )
    for k, method in enumerate(lab.METHODS):
        for fold in oof["folds"]:
            assert (
                len(fold["inner"]) == 6 and fold["test"] == 129 and fold["train"] == 774
            )
            eligible = (
                (grid.voice != fold["voice"])
                & (grid.template != fold["template_bin"])
                & (grid.role != 0)
            )
            c = fold["calibration"][method]
            assert c["cut"] == (np.flatnonzero(eligible)[-1] + 1) * (k + 1)
            assert c["cut"] == max(
                value
                for part in fold["inner"]
                for role, value in part["peak_by_role"][method].items()
                if role != "initial"
            )
            assert c["controls"]["n"] == 486 and c["initial"]["n"] == 288
        initial = oof["by_role"]["initial"][method]
        assert initial["in_band"] == initial["crossings"] == 576
        assert initial["late"] == initial["premature"] == 0
        assert oof["by_role"]["ambient"][method]["late"] == 180
        assert (
            models[method].cut
            == report["calibration"][method]["cut"]
            == 21547 + 10000 * k
        )
        assert report["calibration"][method]["initial_above_cut"] == 0


def test_held_out_peak_cut_uses_all_control_roles_and_floor_zero():
    roles = np.arange(5)
    for rival in (1, 2, 3, 4):
        peaks = np.full((5, 2), -1.0)
        peaks[0] = 10.0
        peaks[rival, 1] = 3.0
        report = lab._calibration(roles, peaks)
        assert report["diagonal"]["cut"] == 0.0
        assert report["elastic"]["cut"] == 3.0
        assert report["elastic"]["separation"] == 7.0
    peaks[-1, 1] = np.nan
    with pytest.raises(Invalid):
        lab._calibration(roles, peaks)


def test_timing_endpoints_compensating_deltas_and_rival_exposure():
    roles = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 2, 3, 4])
    x = np.zeros((len(roles), 2), int)
    x[[0, 1, 2, 6, 7, 8]] = [
        [0, 2560],
        [2560, 2559],
        [25600, 25601],
        [1, 25600],
        [2561, 0],
        [0, 0],
    ]
    first = np.full_like(x, 30)
    first[7, 1] = first[8, 0] = 0
    first[4, 1] = first[3, 0] = 0
    report = lab._outcomes(roles, np.zeros_like(x, float), first, x)
    row = report["by_role"]["initial"]
    assert row["crossings"] == dict(gained=1, lost=1, both=4, neither=0)
    assert row["in_band"] == dict(gained=2, lost=3, both=0, neither=1)
    assert row["diagonal"]["premature"] == 1
    assert row["elastic"]["late"] == 1 and row["elastic"]["early"] == 1
    assert report["initial_in_band_without_rival"]["neither"] == 6


@pytest.mark.parametrize(
    "fault", ("order", "rate", "onset", "shape", "dtype", "nan", "duplicate", "leak")
)
def test_invalid_grid_and_fold_drift_fail_before_predictions(
    inventory, monkeypatch, fault
):
    vectors, tracks = inventory
    if fault == "order":
        tracks[-2:] = reversed(tracks[-2:])
    elif fault == "rate":
        tracks[0] = replace(tracks[0], rate=float("inf"))
    elif fault == "onset":
        tracks[-1] = replace(tracks[-1], onset=True)
    elif fault == "shape":
        vectors = vectors[:, :75]
    elif fault == "dtype":
        vectors = vectors.view(np.int32)
    elif fault == "nan":
        vectors = np.broadcast_to(np.float32("nan"), vectors.shape)
    else:
        real = lab.partitions._folds

        def invalid(grid, rows):
            folds = list(real(grid, rows))
            if fault == "duplicate":
                folds[-1] = folds[0]
            else:
                v, t, a, b = folds[-1]
                folds[-1] = (v, t, np.r_[a, b[-1]], b)
            return folds

        monkeypatch.setattr(lab.partitions, "_folds", invalid)
    monkeypatch.setattr(
        lab, "_estimate", lambda *_: pytest.fail("accepted invalid input")
    )
    with pytest.raises(Invalid):
        lab.fit(vectors, tracks)
