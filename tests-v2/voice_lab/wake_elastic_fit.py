"""WE2. Nested speaker/template calibration on the fixed synthetic inventory."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

import adapt_name as partitions
import wake_contrast_fit as source
from experiment import require
from wake_elastic_metric import (
    BATCH,
    FLOOR,
    METHODS,
    TEMPLATES,
    Model,
    margins,
    medoids,
)

STEPS, WIDTH, WINDOW = source.STEPS, source.WIDTH, source.WINDOW
COUNT = 1548
ENDS = STEPS - WINDOW + 1
LO, HI = 2560, 25600  # inclusive, at 16 kHz


def _start(track):
    target = track.onset + 12800 * track.rate
    require(math.isfinite(target), "we2_anchor")
    # Iterate in increasing order, so an exact half-frame tie closes earlier.
    end = min(range(WINDOW, STEPS + 1), key=lambda n: abs(n * source.FRAME - target))
    return end - WINDOW


def _training(vectors, tracks, grid):
    require(
        type(vectors) is np.ndarray
        and vectors.dtype == np.float32
        and vectors.shape == (COUNT, STEPS, WIDTH),
        "we2_vectors",
    )
    items = source.inventory()
    groups = np.full(COUNT, -1)
    starts = np.zeros(COUNT, dtype=np.intp)
    for k, track in enumerate(tracks):
        require(
            type(track.onset) is int
            and 0 <= track.onset < STEPS * source.FRAME
            and type(track.rate) is float
            and math.isfinite(track.rate)
            and track.rate > 0,
            "we2_track",
        )
        if track.role in ("initial", "rival"):
            profile = source.PROFILES.index(track.profile)
            style = items[track.item].pair % 2
            groups[k] = 6 * grid.role[k] + 2 * profile + style
            starts[k] = _start(track)
    # windows also requires finite values over the complete inventory.
    return source.windows(vectors)[np.arange(COUNT), starts], groups


def _estimate(anchors, groups, train):
    eligible = train[groups[train] >= 0]
    data = np.ascontiguousarray(anchors[eligible], dtype=np.float64)
    center = data.mean(axis=(0, 1))
    scale = np.maximum(FLOOR, data.std(axis=(0, 1)))
    data -= center
    data /= scale
    templates = {m: np.empty((TEMPLATES, WINDOW, WIDTH)) for m in METHODS}
    for group in range(TEMPLATES):
        samples = data[groups[eligible] == group]
        require(len(samples) * TEMPLATES == len(eligible), "we2_stratum")
        for method, k in medoids(samples).items():
            templates[method][group] = samples[k]
    return center, scale, templates


def _predict(vectors, fit):
    center, scale, templates = fit
    scores = np.empty((len(vectors), ENDS, len(METHODS)))
    for first in range(0, len(vectors), BATCH):
        subset = slice(first, first + BATCH)
        x = (vectors[subset] - center) / scale
        raw = margins(x, templates)
        for j, method in enumerate(METHODS):
            scores[subset, :, j] = raw[method]
    return scores


def _folds(grid, rows, count):
    """Every eligible wave has exactly one held-out prediction at this level."""
    seen = np.zeros(COUNT, dtype=bool)
    voices, groups = grid.voice[rows], grid.template[rows]
    folds = list(partitions._folds(grid, rows))
    require(len(folds) == count, "we2_folds")
    for v, t, train, test in folds:
        require(
            np.array_equal(train, rows[(voices != v) & (groups != t)])
            and np.array_equal(test, rows[(voices == v) & (groups == t)])
            and len(test) == 129
            and not np.any(seen[test]),
            "we2_holdout",
        )
        seen[test] = True
    require(np.all(seen[rows]), "we2_coverage")
    return folds


def _spread(values):
    return dict(
        n=len(values),
        minimum=float(values.min()),
        median=float(np.median(values)),
        maximum=float(values.max()),
    )


def _calibration(roles, peaks):
    require(np.isfinite(peaks).all(), "we2_peaks")
    result = {}
    for j, method in enumerate(METHODS):
        positive = peaks[roles == 0, j]
        negative = peaks[roles != 0, j]
        ceiling = float(negative.max())
        cut = max(0.0, ceiling)
        result[method] = dict(
            cut=cut,
            initial=_spread(positive),
            controls=_spread(negative),
            separation=float(positive.min() - ceiling),
            initial_above_cut=int(np.sum(positive > cut)),
        )
    return result


def _paired(hits):
    """The direction is always diagonal to elastic."""
    a, b = hits.T
    return dict(
        gained=int(np.sum(b & ~a)),
        lost=int(np.sum(a & ~b)),
        both=int(np.sum(a & b)),
        neither=int(np.sum(~a & ~b)),
    )


def _outcomes(roles, peaks, first, elapsed):
    crossed = first > 0
    band = crossed & (elapsed >= LO) & (elapsed <= HI)
    by_role = {}
    for role, name in enumerate(partitions.ROLES):
        subset = roles == role
        row = dict(
            n=int(subset.sum()),
            crossings=_paired(crossed[subset]),
            in_band=_paired(band[subset]),
        )
        for j, method in enumerate(METHODS):
            hit, dt = crossed[subset, j], elapsed[subset, j]
            row[method] = dict(
                peaks=_spread(peaks[subset, j]),
                crossings=int(hit.sum()),
                missing=int((~hit).sum()),
                premature=int(np.sum(hit & (dt <= 0))),
                early=int(np.sum(hit & (dt > 0) & (dt < LO))),
                in_band=int(band[subset, j].sum()),
                late=int(np.sum(hit & (dt > HI))),
            )
        by_role[name] = row
    # _grid and _folds retain both members of every pair in original order.
    positive, rivals = (np.flatnonzero(roles == r) for r in (0, 1))
    require(np.array_equal(positive + len(source.PROFILES), rivals), "we2_pairs")
    clean = band[positive] & ~crossed[rivals]
    return dict(
        n=len(roles),
        by_role=by_role,
        initial_in_band_without_rival=dict(n=len(positive), **_paired(clean)),
    )


def fit(vectors, tracks):
    """The global cut uses outer held-out peaks, never the full-model fit."""
    grid = partitions._grid(tracks)
    anchors, groups = _training(vectors, tracks, grid)
    onsets = np.array([t.onset for t in tracks])

    # Several inner splits have identical training indices. Only share their
    # fitted parameters, never a score, a decision or an inferred threshold.
    @lru_cache(maxsize=32)
    def trained(key):
        return _estimate(anchors, groups, np.frombuffer(key, dtype=np.intp))

    def predict(train, test):
        return _predict(vectors[test], trained(train.tobytes()))

    rows = np.arange(COUNT, dtype=np.intp)
    peaks = np.full((COUNT, len(METHODS)), np.nan)
    first = np.zeros_like(peaks, dtype=np.int64)
    elapsed = np.zeros_like(first)

    def describe(indices):
        return _outcomes(
            grid.role[indices], peaks[indices], first[indices], elapsed[indices]
        )

    outer = []
    for v, t, train, test in _folds(grid, rows, 12):
        inner = []
        held = np.full_like(peaks, np.nan)
        for voice, template, fit_rows, validation in _folds(grid, train, 6):
            held[validation] = predict(fit_rows, validation).max(axis=1)
            inner.append(
                dict(
                    voice=voice,
                    template_bin=template,
                    train=len(fit_rows),
                    test=len(validation),
                    peak_by_role={
                        method: {
                            role: float(
                                held[validation[grid.role[validation] == k], j].max()
                            )
                            for k, role in enumerate(partitions.ROLES)
                        }
                        for j, method in enumerate(METHODS)
                    },
                )
            )
        calibration = _calibration(grid.role[train], held[train])
        cuts = np.array([calibration[m]["cut"] for m in METHODS])
        scores = predict(train, test)
        peaks[test] = scores.max(axis=1)
        above = scores > cuts
        first[test] = np.where(above.any(axis=1), above.argmax(axis=1) + WINDOW, 0)
        elapsed[test] = first[test] * source.FRAME - onsets[test, None]
        outer.append(
            dict(
                voice=v,
                template_bin=t,
                train=len(train),
                test=len(test),
                inner=inner,
                calibration=calibration,
                **describe(test),
            )
        )

    calibration = _calibration(grid.role, peaks)
    center, scale, templates = trained(rows.tobytes())
    models = {
        m: Model(center, scale, templates[m], calibration[m]["cut"], m) for m in METHODS
    }
    return models, dict(
        schema="nexa-wake-elastic-fit-v1",
        oof=dict(
            **describe(rows),
            folds=outer,
            by_voice={str(v): describe(rows[grid.voice == v]) for v in range(3)},
        ),
        calibration=calibration,
    )
