"""WK233-T. One contrastive temporal head on the sealed synthetic SC2 prefixes."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import adapt_name as sc2
import numpy as np
import wake_contrast_fit as source
from experiment import require

NAME = "temporal_pair"
LAYERS = (7, 12)
WIDTH = 10 * sc2.WIDTH * len(LAYERS)


def recipe():
    return dict(
        name=NAME,
        inventory_sha256=source.recipe()["inventory_sha256"],
        layers=list(LAYERS),
        context=[2, 4],
        onset=[4, 10],
        delta_steps=[4, 13],
        delta_weights=[1] * 6 + [0.5] * 3,
        norm_floor=sc2.EPS,
        width=WIDTH,
        ridge=sc2.RIDGE,
        positive_mass=0.5,
        control_weights=dict(zip(sc2.ROLES[1:], sc2.NEGATIVE, strict=True)),
        pair_target=2,
        pair_weight="N/(4*M)",
        raw_decimals=sc2.DECIMALS,
        per_voice_role_cap_pct=1,
        invalid_margin=-1.0,
        strict_margin=0.0,
    )


def _project(block):
    """One norm per trajectory keeps the relative size and sign of each step."""
    n = len(block)
    design = np.empty((n, len(LAYERS), 10 * sc2.WIDTH), dtype=np.float64)
    for j, layer in enumerate(LAYERS):
        u = block[:, sc2.LAYERS.index(layer), 2:13].astype(np.float64, order="C")
        sc2._unit(u)
        onset = u[:, 2:8].mean(axis=1) - u[:, :2].mean(axis=1)
        sc2._unit(onset)
        changes = np.diff(u[:, 1:], axis=1).reshape(n, -1)
        changes[:, 6 * sc2.WIDTH :] *= 0.5
        sc2._unit(changes)
        design[:, j, : sc2.WIDTH] = onset
        design[:, j, sc2.WIDTH :] = changes
    design *= 0.5
    return design.reshape(n, WIDTH)


def _pairs(tracks):
    items = source.inventory()
    initial, rival = (
        {
            (t.voice, items[t.item].pair, t.profile): i
            for i, t in enumerate(tracks)
            if t.role == role
        }
        for role in ("initial", "rival")
    )
    require(len(initial) == 576 and initial.keys() == rival.keys(), "wk233_pairs")
    return np.array([(i, rival[k]) for k, i in initial.items()], dtype=np.intp)


def _complete(pairs, rows, size):
    """Only pairs entirely present in the current fit contribute a contrast."""
    local = np.full(size, -1, dtype=np.intp)
    local[rows] = np.arange(len(rows))
    mapped = local[pairs]
    return mapped[np.all(mapped >= 0, axis=1)]


def _solve(gram, role, pairs, rows):
    """Solve (K + ridge W^-1) dual + bias = y with a free intercept.

    Each complete pair adds lambda * [[1,-1],[-1,1]] to its diagonal
    weight block. Its target difference is already y_initial - y_rival.
    The blocks are disjoint, so no extra design or Gram rows are needed.
    """
    labels = role[rows]
    require(len(np.unique(labels)) == len(sc2.ROLES), "wk233_missing_class")
    weights = sc2._weights(labels)
    i, j = _complete(pairs, rows, len(role)).T
    require(len(i) > 0, "wk233_missing_pairs")
    lam = len(rows) / (4 * len(i))
    a, b = weights[i], weights[j]
    determinant = a * b + lam * (a + b)
    inverse = 1.0 / weights
    inverse[i] = (b + lam) / determinant
    inverse[j] = (a + lam) / determinant
    system = gram[np.ix_(rows, rows)]
    system[np.diag_indices(len(rows))] += sc2.RIDGE * inverse
    correction = sc2.RIDGE * lam / determinant
    system[i, j] += correction
    system[j, i] += correction
    y = np.where(labels == 0, 1.0, -1.0)
    target, constant = np.linalg.solve(system, np.column_stack((y, np.ones_like(y)))).T
    bias = float(target.sum() / constant.sum())
    dual = target - bias * constant
    require(math.isfinite(bias) and np.isfinite(dual).all(), "wk233_solution")
    return dual, bias


def _crossfit(gram, valid, grid, pairs, rows):
    # Keep unrequested rows unscored. In particular no outer test score may
    # enter the calibration of that same fold.
    raw = np.full(len(valid), np.nan)
    for _, _, train, test in sc2._folds(grid, rows):
        use = train[valid[train]]
        dual, bias = _solve(gram, grid.role, pairs, use)
        require(np.isnan(raw[test]).all(), "wk233_repeat")
        raw[test] = sc2._raw(gram[np.ix_(test, use)], dual, bias)
    require(np.isfinite(raw[rows]).all(), "wk233_incomplete")
    return raw


def _cut(raw, valid, grid, rows):
    """SC2's per-voice and per-control cap with a single fixed recipe."""
    use = rows[valid[rows]]
    require(np.isfinite(raw[use]).all(), "wk233_calibration")
    limits = []
    for voice in np.unique(grid.voice[rows]):
        for role in range(1, len(sc2.ROLES)):
            subset = use[(grid.voice[use] == voice) & (grid.role[use] == role)]
            if len(subset):
                limits.append(np.sort(raw[subset])[-1 - len(subset) // 100])
    require(limits and np.any(grid.role[use] == 0), "wk233_empty")
    return float(max(limits))


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class Model:
    name = NAME
    _weights: np.ndarray
    _bias: float
    _cut: float

    def predict(self, features, valid):
        sc2._check(features, valid)
        margins = np.full(len(valid), -1.0, dtype=np.float64)
        rows = np.flatnonzero(valid)
        for i in range(0, len(rows), sc2.BATCH):
            take = rows[i : i + sc2.BATCH]
            x = _project(features[take])
            margins[take] = sc2._raw(x, self._weights, self._bias) - self._cut
        require(np.isfinite(margins).all(), "wk233_margin")
        return margins

    def fingerprint(self):
        h = hashlib.sha256(
            json.dumps(recipe(), sort_keys=True, separators=(",", ":")).encode()
        )
        h.update(self._weights.astype("<f8", copy=False).tobytes())
        h.update(np.array([self._bias, self._cut], dtype="<f8").tobytes())
        return h.hexdigest()


def fit(features, valid, tracks):
    """Fit from SC2 training only. The launcher authenticates the row-to-PCM binding."""
    grid = sc2._grid(tracks)
    sc2._check(features, valid)
    require(len(features) == len(tracks), "wk233_misalignment")
    rows = np.arange(len(tracks))
    use = rows[valid]
    pairs = _pairs(tracks)

    # No learned normalization or pairing enters the reusable Gram matrix.
    design = np.empty((len(use), WIDTH), dtype=np.float64)
    for i in range(0, len(use), sc2.BATCH):
        design[i : i + sc2.BATCH] = _project(features[use[i : i + sc2.BATCH]])
    gram = np.zeros((len(rows), len(rows)), dtype=np.float64)
    gram[np.ix_(use, use)] = design @ design.T
    raw = _crossfit(gram, valid, grid, pairs, rows)
    nested = np.zeros_like(valid)
    folds = []
    for v, t, train, test in sc2._folds(grid, rows):
        inner = _crossfit(gram, valid, grid, pairs, train)
        cut = _cut(inner, valid, grid, train)
        nested[test] = valid[test] & (raw[test] > cut)
        usable = train[valid[train]]
        folds.append(
            dict(
                voice=v,
                template_bin=t,
                cut=cut,
                train=len(train),
                train_valid=len(usable),
                test=len(test),
                valid_pairs=len(_complete(pairs, usable, len(rows))),
            )
        )

    cut = _cut(raw, valid, grid, rows)
    dual, bias = _solve(gram, grid.role, pairs, use)
    weights = np.einsum("ij,i->j", design, dual)
    require(np.isfinite(weights).all(), "wk233_weights")
    model = Model(np.frombuffer(weights.tobytes(), dtype=np.float64), bias, cut)
    del design, gram
    calibrated = sc2._metrics(grid, valid, valid & (raw > cut))
    return model, dict(
        schema="nexa-temporal-name-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        recipe=recipe(),
        pairs=dict(total=len(pairs), valid=len(_complete(pairs, use, len(rows)))),
        oof=dict(selected=sc2._metrics(grid, valid, nested), folds=folds),
        calibration=dict(cut=cut, **calibrated),
        selection=dict(name=NAME, cut=cut),
        training=sc2._metrics(grid, valid, model.predict(features, valid) > 0),
        model=dict(
            name=NAME,
            sha256=model.fingerprint(),
            coefficients=WIDTH + 2,
            parameter_bytes=(WIDTH + 2) * 8,
        ),
    )
