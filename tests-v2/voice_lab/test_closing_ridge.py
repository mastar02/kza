"""WK300-F. Invented feature vectors and identities, no waveform or evaluation bank."""

from dataclasses import FrozenInstanceError, replace
from itertools import product

import numpy as np
import pytest

import closing_ridge as ridge
from experiment import Invalid
from hybrid_run import encode

bank = ridge.bank
_HELD = (1, 9, 17)
_CAL = (5, 13, 21)
_YES = dict(on="on", off="off", on_polite="on", off_polite="off")


def _example(v, g, r, p):
    # A reject also has a direction. It must not become an affirmative.
    text = f"canary-{v}-{g}-{r}"
    line = bank.Sentence(g, _YES.get(r, "reject"), r, text, _YES.get(r, "on"))
    return bank.Example(line, v, p)


def _x(value):
    x = np.zeros(384)
    x[0] = value
    x[1] = 3
    x.flags.writeable = False
    return x


@pytest.fixture(scope="module")
def rows():
    points = (_x(0), _x(1))
    return tuple(
        (_example(v, g, r, p), points[r in _YES])
        for v, g, r, p in product(range(3), range(24), bank.ROLES, ("near", "far"))
    )


@pytest.fixture(autouse=True)
def fake_grid(rows, monkeypatch):
    # Only the published Example contract is needed to exercise the estimator.
    examples = tuple(e for e, _ in rows)
    monkeypatch.setattr(bank, "grid", lambda: (examples, {}))


def _changed(rows, change):
    return tuple((e, change(e, x)) for e, x in rows)


def _one(rows, position, vector):
    v, g, role, p = position
    return _changed(
        rows,
        lambda e, x: vector
        if (e.voice, e.group, e.role, e.profile) == (v, g, role, p)
        else x,
    )


def test_weighted_mean_free_intercept_and_population_scale(rows):
    model, stats = ridge.fit(rows)
    # X is 1 for four affirmative roles, 0 for eight rejects. Population
    # variance 2/9 becomes weighted variance 9/8 after standardization.
    # At equal total class weights, the free intercept centers X at 1/2.
    value = (9 / 8) / (9 / 8 + 0.1)
    for x, y in ((0, -value), (0.5, 0), (1, value)):
        result = ridge.score(model, _x(x))
        assert type(result) is float and result == pytest.approx(y, abs=1e-12)
    assert model.threshold == stats["threshold"] == 0
    assert stats["train"]["used"] == 1296
    for split, cells in (("train", 108), ("calibration", 18), ("held", 18)):
        summary = stats[split]
        assert summary["cells"] == summary["complete_cells"] == cells
        assert summary["incomplete_cells"] == 0
        assert summary["n"] == summary["scored"] == cells * 12
        assert summary["positive"]["n"] == summary["passed"] == cells * 4
        assert summary["reject"]["n"] == cells * 8
        assert summary["reject"]["above_zero"] == summary["reject"]["passed"] == 0
        assert tuple(summary["roles"]) == bank.ROLES
        for role, counts in summary["roles"].items():
            assert counts["n"] == counts["scored"] == cells
            assert counts["passed"] == (cells if role in _YES else 0)
    assert stats["calibration_has_positive"] and stats["held_has_positive"]
    assert not stats["veto_held_control"]


def test_full_width_rank_one_fit_uses_the_last_coordinate(rows):
    # Each standardized column encodes the same contrast at a different scale.
    # Ridge keeps the system solvable even though the unpenalized fit is singular.
    contrast = np.arange(1.0, 385.0)
    zeros = np.zeros_like(contrast)
    model, _ = ridge.fit(
        _changed(rows, lambda e, x: contrast if e.role in _YES else zeros)
    )
    variance = 384 * 9 / 8
    expected = variance / (variance + 0.1)
    assert ridge.score(model, contrast) == pytest.approx(expected, abs=1e-11)
    last = zeros.copy()
    last[-1] = contrast[-1]
    assert ridge.score(model, last) == pytest.approx(
        expected * (2 / 384 - 1), abs=1e-11
    )


def test_reverse_is_bit_exact_and_model_has_no_mutable_array(rows):
    model, a = ridge.fit(rows)
    other, b = ridge.fit(rows[::-1])
    assert a["model_sha256"] == model.sha256 == other.sha256
    assert model._parameters == other._parameters
    assert encode(a) == encode(b)
    assert b"canary-" not in encode(a) and rows[0][0].key.encode() not in encode(a)
    assert a["synthetic_only"] and not a["production_authorized_by_report"]
    assert not a["independent_validation"]
    with pytest.raises(FrozenInstanceError):
        model.threshold = -1
    with pytest.raises(ValueError):
        np.frombuffer(model._parameters, dtype="<f8").flags.writeable = True
    assert "parameters" not in repr(model)
    with pytest.raises(Invalid, match="^wk300_model$"):
        replace(model, threshold=float("nan"))


def test_complete_cell_only_never_borrow_the_other_profile(rows):
    def masked(e, x):
        if (e.voice, e.group, e.profile) == (0, 2, "far"):
            return None if e.role == "quote" else _x(-200)
        return x

    mixed = _changed(rows, masked)
    empty_cell = _changed(
        rows, lambda e, x: None if (e.voice, e.group, e.profile) == (0, 2, "far") else x
    )
    model, a = ridge.fit(mixed)
    other, b = ridge.fit(empty_cell)
    assert model.sha256 == other.sha256
    assert a["entries_sha256"] != b["entries_sha256"]
    assert a["scores_sha256"] == b["scores_sha256"]
    train = a["train"]
    assert train["used"] == train["scored"] == 107 * 12
    assert train["missing"] == train["incomplete_cells"] == 1
    assert train["excluded"] == 11
    assert train["roles"]["quote"]["missing"] == 1
    assert train["roles"]["on"]["excluded"] == 1


def test_calibration_is_only_for_threshold_and_holdout_cannot_fit(rows):
    original, plain = ridge.fit(rows)
    shifted = _changed(
        rows, lambda e, x: _x(0.75) if e.group in _CAL and e.role == "past" else x
    )
    trained, a = ridge.fit(shifted)
    assert original._parameters == trained._parameters
    assert original.sha256 != trained.sha256
    assert trained.threshold == ridge.score(trained, _x(0.75)) > 0
    assert a["calibration"]["reject"]["above_zero"] == 18
    assert a["calibration"]["reject"]["passed"] == 0
    assert a["calibration"]["positive"]["passed"] == 72
    assert not a["veto_held_control"]
    under, below = ridge.fit(_one(shifted, (0, 1, "payment", "near"), _x(0.6)))
    assert under.sha256 == trained.sha256
    assert below["held"]["reject"]["above_zero"] == 1
    assert below["held"]["reject"]["passed"] == 0 and not below["veto_held_control"]
    changed = _changed(
        shifted, lambda e, x: _x(2) if e.group in _HELD and e.role == "payment" else x
    )
    other, b = ridge.fit(changed)
    assert other.sha256 == trained.sha256 and b["calibration"] == a["calibration"]
    assert plain["train"] == b["train"]
    assert b["held"]["roles"]["payment"]["passed"] == 18
    assert b["scores_sha256"] != a["scores_sha256"] and b["veto_held_control"]


def test_single_incomplete_validation_cell_strict_ties_and_veto(rows):
    cases = _one(rows, (2, 21, "negative", "near"), _x(1))
    cases = _one(cases, (2, 21, "on", "near"), None)
    cases = _one(cases, (0, 17, "on_polite", "far"), None)
    cases = _one(cases, (0, 17, "continuation", "far"), _x(1.01))
    model, r = ridge.fit(cases)
    assert ridge.score(model, _x(1)) == model.threshold
    assert not r["calibration_has_positive"] and not r["held_has_positive"]
    for name in ("calibration", "held"):
        panel = r[name]
        assert panel["incomplete_cells"] == panel["missing"] == 1
        assert panel["positive"]["above_zero"] == 71
        assert panel["positive"]["passed"] == panel["excluded"] == 0
        assert panel["scored"] == 215
    assert r["held"]["reject"]["passed"] == 1 and r["veto_held_control"]


def test_low_variance_uses_unit_scale_and_inputs_are_not_retained(rows):
    low = _x(1e-10).copy()
    entries = _changed(rows, lambda e, x: low if e.role in _YES else x)
    model, _ = ridge.fit(entries)
    before = ridge.score(model, low)
    # Tiny first coordinate remains unscaled. Estimate the slope independently
    # of floating point cancellation in the fitted near-zero intercept.
    slope = ridge.score(model, _x(1)) - ridge.score(model, _x(0))
    assert slope == pytest.approx(5e-10, rel=1e-8, abs=1e-18)
    low[0] = 1e10
    assert ridge.score(model, _x(1e-10)) == before


@pytest.mark.parametrize("role", ("on", "negative"))
def test_absent_vectors_never_count_as_hits(rows, role):
    _, r = ridge.fit(
        _changed(rows, lambda e, x: None if e.group in _HELD and e.role == role else x)
    )
    assert r["held"]["roles"][role] == dict(
        n=18,
        missing=18,
        excluded=0,
        scored=0,
        above_zero=0,
        passed=0,
    )


@pytest.mark.parametrize(
    "fault",
    (
        "missing",
        "duplicate",
        "permuted",
        "swap",
        "relabel",
        "bool",
        "other",
        "container",
        "pair",
    ),
)
def test_exact_grid_or_exact_reverse(rows, fault):
    items = list(rows)
    e, x = items[0]
    error = "wk300_order"
    if fault == "missing":
        items.pop()
        error = "wk300_size"
    elif fault == "duplicate":
        items[1] = items[0]
    elif fault == "permuted":
        items[8:10] = items[9:7:-1]
    elif fault == "swap":
        items = items[1:] + items[:1]
    elif fault == "relabel":
        items[0] = (replace(e, line=replace(e.line, label="reject")), x)
    elif fault == "bool":
        items[0] = (replace(e, voice=False), x)
        error = "wk300_identity"
    elif fault == "other":
        items[0] = (object(), x)
        error = "wk300_identity"
    elif fault == "container":
        error = "wk300_size"
    else:
        items[0] = list(items[0])
        error = "wk300_pair"
    with pytest.raises(Invalid, match=f"^{error}$"):
        ridge.fit(items if fault == "container" else tuple(items))


@pytest.mark.parametrize(
    "bad",
    (
        np.zeros(383),
        np.zeros((384, 1)),
        np.zeros(768)[::2],
        np.zeros(384, dtype="<f4"),
        np.full(384, np.nan),
        np.full(384, np.inf),
        np.zeros(384, dtype=np.dtype("<f8", metadata={"x": 1})),
        [0.0] * 384,
    ),
)
def test_bad_vector_in_a_held_position_is_not_an_abstention(rows, bad):
    e, _ = rows[24]
    assert e.group in _HELD
    with pytest.raises(Invalid, match="^wk300_vector$"):
        ridge.fit((*rows[:24], (e, bad), *rows[25:]))


def test_minimal_complete_training_cell_and_single_calibration_reject(rows):
    def select(e, x):
        if (e.voice, e.group, e.profile) == (2, 23, "far"):
            return x
        if (e.voice, e.group, e.profile, e.role) == (1, 13, "near", "rival"):
            return _x(0.75)
        return None

    model, r = ridge.fit(_changed(rows, select))
    assert r["train"]["used"] == 12
    assert r["train"]["complete_cells"] == r["calibration"]["scored"] == 1
    assert model.threshold == ridge.score(model, _x(0.75)) > 0
    assert r["held"]["missing"] == 216 and r["held"]["scored"] == 0
    assert not r["held_has_positive"] and not r["calibration_has_positive"]


def test_unavailable_score_and_numerical_failure_do_not_emit_values(rows):
    model, _ = ridge.fit(rows)
    for missing in (None, _x(np.nan), np.zeros(384, dtype=np.float32)):
        with pytest.raises(Invalid, match="^wk300_vector$"):
            ridge.score(model, missing)
    huge = _x(np.finfo(np.float64).max)
    with pytest.raises(Invalid, match="^wk300_score$"):
        ridge.score(model, huge)
    with pytest.raises(Invalid, match="^wk300_fit$"):
        ridge.fit(_one(rows, (0, 0, "on", "near"), huge))


def test_cannot_use_incomplete_cells_or_default_a_missing_threshold(rows):
    with pytest.raises(Invalid, match="^wk300_no_training$"):
        ridge.fit(_changed(rows, lambda e, x: None if e.role == "past" else x))
    with pytest.raises(Invalid, match="^wk300_no_calibration$"):
        ridge.fit(
            _changed(
                rows,
                lambda e, x: None if e.group in _CAL and e.label == "reject" else x,
            )
        )
