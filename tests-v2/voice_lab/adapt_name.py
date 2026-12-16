"""SC2-M. Frozen acoustic features only, with nested voice and template holdouts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
import wake_contrast_fit as source
from experiment import require

LAYERS = (7, 12, 16)
OPTIONS = {"layer_7": (7,), "layer_12": (12,), "layer_16": (16,), "joint": LAYERS}
BINS = ((3, 7), (5, 9), (7, 11), (9, 13), (11, 15), (3, 15))
ROLES = ("initial", "rival", "isolated", "mention", "ambient")
NEGATIVE = (3, 1, 1, 1)
WIDTH = 512
RIDGE = 0.1
EPS = 1e-12
DECIMALS = 10
BATCH = 64


def recipe():
    return dict(
        inventory_sha256=source.recipe()["inventory_sha256"],
        layers=list(LAYERS),
        steps=20,
        anchor=5,
        width=WIDTH,
        frame_ms=80,
        pools=[list(b) for b in BINS],
        norm_floor=EPS,
        options={k: list(v) for k, v in OPTIONS.items()},
        ridge=RIDGE,
        initial_weight=0.5,
        relative_control_weights=dict(zip(ROLES[1:], NEGATIVE, strict=True)),
        template_bins=4,
        voice_bins=3,
        per_voice_role_cap_pct=1,
        selection=[
            "initial_hits",
            "worst_voice_hits",
            "fewest_false",
            "smallest",
            "order",
        ],
        raw_decimals=DECIMALS,
        strict_margin=0.0,
        invalid_margin=-1.0,
    )


@dataclass(frozen=True, slots=True)
class _Grid:
    voice: np.ndarray
    template: np.ndarray
    role: np.ndarray


def _grid(tracks):
    items = source.inventory()
    require(type(tracks) is list and len(tracks) == 1548, "sc2_grid")
    role_index = dict.fromkeys(ROLES, 0)
    templates = []
    for item in items:
        # Both punctuation styles and both competing names stay together.
        index = (
            item.pair // 2
            if item.role in ("initial", "rival")
            else role_index[item.role]
        )
        templates.append(index % 4)
        role_index[item.role] += 1
    expected = (
        (v, i, item.role, p)
        for v in range(3)
        for i, item in enumerate(items)
        for p in source.PROFILES
    )
    for t, spec in zip(tracks, expected, strict=True):
        require(
            type(t) is source.Track
            and type(t.voice) is type(t.item) is int
            and type(t.role) is type(t.profile) is str
            and (t.voice, t.item, t.role, t.profile) == spec,
            "sc2_track",
        )
    return _Grid(
        np.array([t.voice for t in tracks]),
        np.array([templates[t.item] for t in tracks]),
        np.array([ROLES.index(t.role) for t in tracks]),
    )


def _folds(grid, rows):
    voices, groups = grid.voice[rows], grid.template[rows]
    for v in np.unique(voices):
        for t in np.unique(groups):
            train = rows[(voices != v) & (groups != t)]
            test = rows[(voices == v) & (groups == t)]
            require(len(train) and len(test), "sc2_empty_fold")
            yield int(v), int(t), train, test


def _check(features, valid):
    require(
        type(features) is np.ndarray
        and features.dtype == np.float32
        and features.ndim == 4
        and len(features) > 0
        and features.shape[1:] == (3, 20, WIDTH)
        and type(valid) is np.ndarray
        and valid.dtype == np.bool_
        and valid.shape == (len(features),),
        "sc2_features",
    )
    for i in range(0, len(features), BATCH):
        x = features[i : i + BATCH]
        mask = valid[i : i + BATCH]
        require(np.isfinite(x).all() and not np.any(x[~mask]), "sc2_invalid_activation")


def _unit(x):
    norm = np.sqrt(np.einsum("...i,...i->...", x, x))
    x /= np.maximum(norm, EPS)[..., None]


def _width(name):
    return len(OPTIONS[name]) * len(BINS) * WIDTH


def _project(features, name):
    """No cross-row statistics. The caller may reuse any Gram submatrix."""
    layers = OPTIONS[name]
    n = len(features)
    design = np.empty((n, len(layers), len(BINS), WIDTH), dtype=np.float64)
    for i in range(0, n, BATCH):
        block = design[i : i + BATCH]
        for j, layer in enumerate(layers):
            x = features[i : i + BATCH, LAYERS.index(layer)].astype(
                np.float64, order="C", copy=True
            )
            _unit(x)
            for t, (a, b) in enumerate(BINS):
                block[:, j, t] = np.mean(x[:, a:b], axis=1)
        _unit(block)
    design /= math.sqrt(len(layers) * len(BINS))
    return design.reshape(n, -1)


def _weights(role):
    totals = np.bincount(role, minlength=len(ROLES))
    require(totals[0] and totals[1], "sc2_missing_class")
    mass = np.array([0, *NEGATIVE], dtype=np.float64)
    mass[totals == 0] = 0
    mass /= mass.sum()
    mass[0] = 1
    return (len(role) / 2) * mass[role] / totals[role]


def _ridge(gram, role, rows):
    # The two right-hand sides impose sum(dual) == 0 for a free intercept.
    w = _weights(role[rows])
    system = gram[np.ix_(rows, rows)]
    system[np.diag_indices_from(system)] += RIDGE / w
    y = np.where(role[rows] == 0, 1.0, -1.0)
    a, b = np.linalg.solve(system, np.column_stack((y, np.ones_like(y)))).T
    bias = float(a.sum() / b.sum())
    dual = a - bias * b
    require(math.isfinite(bias) and np.isfinite(dual).all(), "sc2_solution")
    return dual, bias


def _raw(x, weights, bias):
    # A single reduction per row keeps predictions independent of batch size.
    raw = np.round(np.einsum("ij,j->i", x, weights) + bias, DECIMALS)
    require(np.isfinite(raw).all(), "sc2_score")
    return raw


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class Model:
    name: str
    _weights: np.ndarray
    _bias: float
    _cut: float

    def predict(self, features, valid):
        _check(features, valid)
        result = np.full(len(features), -1.0, dtype=np.float64)
        for i in range(0, len(features), BATCH):
            mask = valid[i : i + BATCH]
            if np.any(mask):
                block = features[i : i + BATCH]
                result[i : i + BATCH][mask] = (
                    _raw(_project(block[mask], self.name), self._weights, self._bias)
                    - self._cut
                )
        require(np.isfinite(result).all(), "sc2_margin")
        return result

    def fingerprint(self):
        h = hashlib.sha256(
            json.dumps(
                [recipe(), self.name], sort_keys=True, separators=(",", ":")
            ).encode()
        )
        h.update(self._weights.astype("<f8", copy=False).tobytes())
        h.update(np.array([self._bias, self._cut], dtype="<f8").tobytes())
        return h.hexdigest()


def _estimate(features, valid, grid, name, cut):
    rows = np.flatnonzero(valid)
    design = _project(features, name)
    dual, bias = _ridge(design @ design.T, grid.role, rows)
    full = np.zeros(len(features))
    full[rows] = dual
    weights = np.einsum("ij,i->j", design, full)
    require(np.isfinite(weights).all(), "sc2_weights")
    # Keep only the primal coefficients. Do not retain a view of any examples.
    return Model(name, np.frombuffer(weights.tobytes(), dtype=np.float64), bias, cut)


def _crossfit(gram, valid, grid, rows):
    """Return out-of-fold scores only for the supplied subset."""
    scores = np.full(len(valid), np.nan)
    for _, _, train, test in _folds(grid, rows):
        use = train[valid[train]]
        dual, bias = _ridge(gram, grid.role, use)
        require(np.isnan(scores[test]).all(), "sc2_repeated_fold")
        scores[test] = _raw(gram[np.ix_(test, use)], dual, bias)
    require(np.isfinite(scores[rows]).all(), "sc2_incomplete_folds")
    return scores


def _choose(raw, valid, grid, rows):
    """Choose using cross-fitted scores of the eligible calibration rows only."""
    scores = raw[rows]
    require(np.isfinite(scores).all(), "sc2_calibration")
    voice, role, mask = grid.voice[rows], grid.role[rows], valid[rows]
    limits = []
    speakers = np.unique(voice)
    for v in speakers:
        for r in range(1, len(ROLES)):
            negative = scores[(voice == v) & (role == r) & mask]
            if len(negative):
                limits.append(np.sort(negative, axis=0)[-1 - len(negative) // 100])
    require(limits and np.any(mask & (role == 0)), "sc2_empty_calibration")
    cuts = np.max(limits, axis=0)
    passed = mask[:, None] & (scores > cuts)
    hits = np.stack(
        [np.sum(passed[(voice == v) & (role == 0)], axis=0) for v in speakers]
    )
    positive, worst = hits.sum(axis=0), hits.min(axis=0)
    false = np.sum(passed[role != 0], axis=0)
    best = min(
        range(len(OPTIONS)),
        key=lambda i: (-positive[i], -worst[i], false[i], _width(tuple(OPTIONS)[i]), i),
    )
    return (
        best,
        cuts,
        dict(
            name=tuple(OPTIONS)[best],
            cut=float(cuts[best]),
            initial_hits=int(positive[best]),
            worst_voice_hits=int(worst[best]),
            control_crossings=int(false[best]),
        ),
    )


def _metrics(grid, valid, passed):
    require(
        passed.shape == valid.shape and not np.any(passed & ~valid),
        "sc2_invalid_crossing",
    )

    def cell(mask):
        n, usable, hits = (int(m.sum()) for m in (mask, mask & valid, mask & passed))
        return dict(
            n=n,
            valid=usable,
            no_onset=n - usable,
            crossings=hits,
            pct=round(100 * hits / n, 4) if n else None,
            valid_pct=round(100 * hits / usable, 4) if usable else None,
        )

    def by_role(mask):
        cells = {role: cell(mask & (grid.role == i)) for i, role in enumerate(ROLES)}
        cells["controls"] = cell(mask & (grid.role != 0))
        pos = cells["initial"]
        pos["missed_no_onset"] = pos["no_onset"]
        pos["missed_with_onset"] = pos["valid"] - pos["crossings"]
        return cells

    return dict(
        by_role=by_role(np.ones_like(valid)),
        by_voice={str(v): by_role(grid.voice == v) for v in range(3)},
    )


def _scores(features, valid, grid, all_rows, folds):
    # The design and Gram matrix have no learned parameters. Only the
    # training submatrix is used to solve each system and only valid rows fit.
    raw = np.empty((len(valid), len(OPTIONS)))
    inner = [np.empty_like(raw) for _ in folds]
    for i, name in enumerate(OPTIONS):
        x = _project(features, name)
        gram = x @ x.T
        del x
        raw[:, i] = _crossfit(gram, valid, grid, all_rows)
        for target, (_, _, train, _) in zip(inner, folds, strict=True):
            target[:, i] = _crossfit(gram, valid, grid, train)
    return raw, inner


def fit(features, valid, tracks):
    """Train the fixed SC2-M family. No external observations enter selection."""
    grid = _grid(tracks)
    _check(features, valid)
    require(len(features) == len(tracks), "sc2_misalignment")
    rows = np.arange(len(tracks))
    folds = list(_folds(grid, rows))
    raw, inner = _scores(features, valid, grid, rows, folds)
    fixed = np.zeros_like(raw, dtype=bool)
    selected = np.zeros_like(valid)
    choices = []
    for (v, t, train, test), scores in zip(folds, inner, strict=True):
        best, cuts, decision = _choose(scores, valid, grid, train)
        fixed[test] = valid[test, None] & (raw[test] > cuts)
        selected[test] = fixed[test, best]
        choices.append(
            dict(
                voice=v,
                template_bin=t,
                train=len(train),
                train_valid=int(valid[train].sum()),
                test=len(test),
                selection=decision,
            )
        )
    best, cuts, selection = _choose(raw, valid, grid, rows)
    model = _estimate(features, valid, grid, selection["name"], float(cuts[best]))
    return model, dict(
        schema="nexa-adapt-name-v1",
        recipe=recipe(),
        oof=dict(
            selected=_metrics(grid, valid, selected),
            folds=choices,
            by_recipe={
                name: _metrics(grid, valid, fixed[:, i])
                for i, name in enumerate(OPTIONS)
            },
        ),
        calibration={
            name: dict(
                cut=float(cuts[i]),
                **_metrics(grid, valid, valid & (raw[:, i] > cuts[i])),
            )
            for i, name in enumerate(OPTIONS)
        },
        selection=selection,
        training=_metrics(grid, valid, model.predict(features, valid) > 0),
        model=dict(
            name=model.name,
            sha256=model.fingerprint(),
            coefficients=_width(model.name) + 2,
            parameter_bytes=(_width(model.name) + 2) * 8,
        ),
    )
