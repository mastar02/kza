"""WE1-S. Invented states and synthetic identifiers. No model or file access."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest
import encoded_off_score as score

CASES = tuple(score.bank.grid())
TWIN = next(i for i, c in enumerate(CASES) if c.group == "removed_quote")
REGIMES = ("leave_one_template_out", "all_fit")


def inputs():
    features = np.zeros((960, 6400), np.float32)
    rows = []
    for i, c in enumerate(CASES):
        twin = c.group == "removed_quote"
        token = c.key[:-1] if twin else c.key
        turbo = {
            "near": c.target,
            "far": True,
            "pause": not c.target,
            "overlap": False,
        }[c.profile]
        rows.append(
            dict(
                id=c.key,
                turbo=c.profile == "near" if twin else turbo,
                wave=hashlib.sha256(token.encode()).hexdigest(),
            )
        )
        features[i, 0] = 1 if c.target or twin else -1
    return features, rows


@pytest.fixture(scope="module")
def clean():
    x, rows = inputs()
    x.setflags(write=False)
    before = deepcopy(rows)
    result = score.summarize(x, rows)
    assert rows == before and not x.flags.writeable
    return result


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("split,n", [("fit", 12), ("validation", 8)])
def test_grid_denominators_and_all_four_turbo_cells(clean, regime, split, n):
    primary = clean[regime][split]["primary"]
    total = 17 * n
    assert primary["pairs"] == total
    assert primary["ranking"] == dict(positive_higher=total, ties=0, negative_higher=0)
    assert primary["methods"]["turbo"] == dict(
        target_only=total // 4,
        both=total // 4,
        control_only=total // 4,
        neither=total // 4,
        target_hits=total // 2,
        false_alarms=total // 2,
        sensitivity_pct=50,
        false_alarm_pct=50,
    )
    for name in ("margin", "strict"):
        assert primary["methods"][name]["target_only"] == total
        assert primary["methods"][name]["false_alarms"] == 0
        assert primary["methods"][name + "_and_turbo"]["target_only"] == total // 2
        assert primary["methods"][name + "_and_turbo"]["neither"] == total // 2
        changes = primary["changes"]
        assert changes[name + "_vs_turbo"] == dict(
            pairs_gained=3 * total // 4,
            pairs_lost=0,
            target_gained=total // 2,
            target_lost=0,
            contrast_added=0,
            contrast_removed=total // 2,
        )
        assert changes[name + "_and_turbo_vs_turbo"]["pairs_gained"] == total // 4
        assert (
            changes[name + "_vs_" + name + "_and_turbo"]["pairs_gained"] == total // 2
        )
    assert primary["controls"]["negations"]["pairs"] == 3 * n
    assert primary["controls"]["quotes"]["pairs"] == n
    assert primary["by_group"]["paga_voseo"]["pairs"] == n
    assert primary["by_form"]["apagame"]["pairs"] == 5 * n
    assert primary["by_form"]["apagá"]["pairs"] == 6 * n
    assert all(g["pairs"] == total // 4 for g in primary["by_profile"].values())
    extra = clean[regime][split]["extras"]
    assert extra["pairs"] == 7 * n
    assert extra["by_form"]["apagar"]["pairs"] == 6 * n
    assert extra["controls"]["quotes"]["pairs"] == n
    twins = extra["controls"]["removed_quote"]
    assert twins["ranking"] == dict(positive_higher=0, ties=n, negative_higher=0)
    for values in twins["methods"].values():
        assert values["target_only"] == values["control_only"] == 0
        assert values["false_alarms"] == values["target_hits"]


def test_memorizing_template_specific_directions_never_scores_held_out():
    x, rows = inputs()
    for i, c in enumerate(CASES):
        x[i, c.pair + 1] = x[i, 0]
        x[i, 0] = 0
    result = score.summarize(x, rows)
    for split in ("fit", "validation"):
        held = result["leave_one_template_out"][split]["primary"]
        full = result["all_fit"][split]["primary"]
        assert full["methods"]["strict"]["target_only"] == full["pairs"]
        assert held["ranking"]["ties"] == held["pairs"]
        assert held["methods"]["margin"]["neither"] == held["pairs"]


@pytest.mark.parametrize(
    "split,target",
    [
        ("fit", True),
        ("fit", False),
        ("validation", True),
        ("validation", False),
    ],
)
def test_one_held_row_cannot_change_peers_or_a_nonzero_gate(split, target):
    x, _ = inputs()
    # One contradictory negative inside training forces a positive strict gate.
    x[next(i for i, c in enumerate(CASES) if c.pair == 1 and not c.target), 0] = 1
    held = 0
    index, values, gate = score._fold(x, CASES, held)
    assert gate > 0 and len(index) == 40
    changed = next(
        i for i in index if CASES[i].split == split and CASES[i].target == target
    )
    x[changed, 0] *= -1000
    x[changed, 1:] = 500
    other, updated, after = score._fold(x, CASES, held)
    np.testing.assert_array_equal(index, other)
    assert (
        after == gate
        and updated[index == changed].item() != values[index == changed].item()
    )
    np.testing.assert_array_equal(updated[index != changed], values[index != changed])


@pytest.mark.parametrize("held", [None, 12])
def test_validation_and_extra_signals_do_not_contribute_to_training(held):
    x, _ = inputs()
    outside = np.array([c.split == "validation" or not c.primary for c in CASES])
    index, values, cut = score._fold(x, CASES, held)
    x[outside] = np.float32(1e18)
    _, changed, after = score._fold(x, CASES, held)
    assert after == cut
    np.testing.assert_array_equal(values[~outside[index]], changed[~outside[index]])


def test_turbo_never_enters_preprocessing_fit_or_threshold(clean):
    x, rows = inputs()
    for row in rows:
        row["turbo"] = False
    result = score.summarize(x, rows)
    for regime in REGIMES:
        for split in ("fit", "validation"):
            for category in ("primary", "extras"):
                src = clean[regime][split][category]
                dst = result[regime][split][category]
                assert src["ranking"] == dst["ranking"]
                for name in ("margin", "strict"):
                    assert src["methods"][name] == dst["methods"][name]
                    assert (
                        dst["methods"][name + "_and_turbo"]["neither"] == dst["pairs"]
                    )


def test_population_scale_floor_clip_then_l2_and_zero_rows():
    x = np.array([[-2.0, 4.0, -1e-9], [2.0, 4.0, 1e-9]])
    z, center, scale = score._design(x.copy())
    np.testing.assert_array_equal(center, [0, 4, 0])
    np.testing.assert_array_equal(scale, [2, 1e-6, 1e-6])
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), [1, 1])
    test = np.array([[100.0, 4.0, -2e-6], [0.0, 4.0, 0.0]])
    transformed = score._normalize(test, center, scale)
    np.testing.assert_allclose(transformed[0], np.array([5.0, 0.0, -2.0]) / np.sqrt(29))
    np.testing.assert_array_equal(transformed[1], np.zeros(3))


def test_linear_kernel_dual_matches_independent_primal_solution():
    z = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.6, 0.8]], dtype=np.float64)
    y = np.array([1.0, -1.0, -1.0, 1.0])
    result = score._project(z, y)
    assert result.dtype == np.float64
    expected = np.linalg.solve(z.T @ z + 0.20 * np.eye(2), z.T @ y)
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)


def test_strict_gates_and_intersection_are_applied_per_side():
    values = np.array([0, 0.5, np.nextafter(0.5, 1.0), -0.2])
    choices = score._choices(
        values, np.full(4, 0.5), np.array([True, True, False, False])
    )
    np.testing.assert_array_equal(choices["margin"], [[False, True], [True, False]])
    np.testing.assert_array_equal(choices["strict"], [[False, False], [True, False]])
    assert not choices["strict_and_turbo"].any()
    changes = score._changes(choices["margin"], choices["turbo"])
    assert changes == dict(
        pairs_gained=1,
        pairs_lost=0,
        target_gained=1,
        target_lost=1,
        contrast_added=0,
        contrast_removed=0,
    )


def test_maximum_training_negative_does_not_qualify_even_on_an_exact_tie():
    x, _ = inputs()
    x[1, 0] = 1
    indices, scores, cut = score._fold(x, CASES, None)
    negatives = [
        i
        for i in indices
        if CASES[i].split == "fit" and CASES[i].primary and not CASES[i].target
    ]
    assert scores[1] == cut == max(scores[negatives]) > 0
    assert not np.any(scores[negatives] > cut)


@pytest.mark.parametrize(
    "fault",
    [
        "class",
        "missing",
        "extra",
        "order",
        "id",
        "turbo_integer",
        "turbo_numpy",
        "turbo_extra",
        "wave_upper",
        "wave_short",
        "wave_type",
        "duplicate_in_fit",
        "cross_bank",
        "cross_template",
        "twin_wave",
        "twin_prediction",
        "twin_state",
        "twin_sign_bit",
    ],
)
def test_bad_receipt_rejected_without_disclosing_input(fault, capsys, monkeypatch):
    x, rows = inputs()

    def forbidden(*_):
        pytest.fail("training reached on malformed receipts")

    monkeypatch.setattr(score, "_predictions", forbidden)
    if fault == "class":
        rows = tuple(rows)
    elif fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[-1])
    elif fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "id":
        rows[-1]["id"] = "hidden input"
    elif fault == "turbo_integer":
        rows[1]["turbo"] = 0
    elif fault == "turbo_numpy":
        rows[0]["turbo"] = np.bool_(True)
    elif fault == "turbo_extra":
        rows[0]["text"] = "hidden input"
    elif fault == "wave_upper":
        rows[0]["wave"] = "A" * 64
    elif fault == "wave_short":
        rows[0]["wave"] = "f" * 63
    elif fault == "wave_type":
        rows[0]["wave"] = b"f" * 64
    elif fault == "duplicate_in_fit":
        rows[1]["wave"] = rows[0]["wave"]
    elif fault == "cross_bank":
        rows[576]["wave"] = rows[0]["wave"]
    elif fault == "cross_template":
        rows[8]["wave"] = rows[0]["wave"]
    elif fault == "twin_wave":
        rows[TWIN + 1]["wave"] = "f" * 64
    elif fault == "twin_prediction":
        rows[TWIN + 1]["turbo"] = not rows[TWIN]["turbo"]
    elif fault == "twin_state":
        x[TWIN + 1, -1] = 0.5
    elif fault == "twin_sign_bit":
        x[TWIN + 1, -1] = -0.0
    with pytest.raises(ValueError, match=r"^we1_[a-z_]+$"):
        score.summarize(x, rows)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault",
    [
        "transpose",
        "float64",
        "integer",
        "masked",
        "rows",
        "columns",
        "nan",
        "inf",
        "negative_inf",
        "list",
    ],
)
def test_reject_other_feature_layouts_before_fitting(fault):
    x, rows = inputs()
    if fault == "transpose":
        x = x.T
    elif fault == "float64":
        x = x.astype("float64")
    elif fault == "integer":
        x = x.view("int32")
    elif fault == "masked":
        x = np.ma.array(x)
    elif fault == "rows":
        x = x[1:]
    elif fault == "columns":
        x = x[:, 1:]
    elif fault == "list":
        x = [x]
    else:
        x[-1, -1] = {"nan": np.nan, "inf": np.inf, "negative_inf": -np.inf}[fault]
    with pytest.raises(ValueError, match="^we1_features$"):
        score.summarize(x, rows)


def test_any_change_to_twin_margins_rejects_even_when_decisions_match(monkeypatch):
    x, rows = inputs()
    scores = np.zeros(960, dtype=float)
    scores[TWIN : TWIN + 2] = [0.2, 0.1]
    monkeypatch.setattr(
        score, "_predictions", lambda *_: {"all_fit": (scores, np.zeros(960))}
    )
    with pytest.raises(ValueError, match="^we1_twin_prediction$"):
        score.summarize(x, rows)


def test_report_is_finite_aggregate_deterministic_and_accepts_read_only_strides(
    clean, capsys
):
    x, rows = inputs()
    matrix = np.asfortranarray(x)
    matrix.setflags(write=False)
    result = score.summarize(matrix, rows)
    np.testing.assert_array_equal(matrix, x)
    assert result == clean
    assert result["production_authorized_by_report"] is False
    payload = json.dumps(result, allow_nan=False)
    assert all(
        v not in payload
        for v in (rows[0]["id"], rows[0]["wave"], "weights", "Nexa", "id:")
    )

    def aggregate_only(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert type(key) is str
                aggregate_only(value)
        else:
            assert type(node) in (bool, int, float) or node == result["schema"]

    aggregate_only(result)
    assert capsys.readouterr() == ("", "")


def test_dense_held_out_margins_match_direct_kernel_on_registered_pair():
    hold = 12
    x, rows = inputs()
    rng = np.random.default_rng(20261216)
    rng.standard_normal(x.shape, dtype=np.float32, out=x)
    x[:, 1280:2560] = np.abs(x[:, 1280:2560])
    for i, c in enumerate(CASES):
        if c.group == "removed_quote" and not c.target:
            x[i] = x[i - 1]
    before = x.tobytes()
    cases, _ = score._inputs(x, rows)
    indices, scores, gate = score._fold(x, cases, hold)
    assert x.tobytes() == before
    train = [
        i
        for i, c in enumerate(cases)
        if c.primary and c.pair != hold and c.split == "fit"
    ]
    held = [i for i, c in enumerate(cases) if c.pair == hold]
    np.testing.assert_array_equal(indices, held)
    assert len(train) == 384 and len(held) == 40
    raw = x[train].astype(float)
    center = raw.mean(0)
    scale = np.maximum(raw.std(0), 1e-6)

    def standardize(features):
        clipped = np.clip((features - center) / scale, -5, 5)
        return clipped / np.linalg.norm(clipped, axis=1)[:, None]

    a, b = standardize(raw), standardize(x[held])
    y = np.tile([1.0, -1.0], 192)
    k = a @ a.T
    dual = np.linalg.solve(k + 0.20 * np.eye(384), y)
    np.testing.assert_allclose(scores, (b @ a.T) @ dual, atol=1e-12, rtol=1e-12)
    assert gate == pytest.approx(max(0, (k @ dual)[1::2].max()), abs=1e-12)
