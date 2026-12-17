"""WE2. Fixed-endpoint distances and label-free scans of causal OWW vectors."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from experiment import require
from wake_contrast_fit import WIDTH, WINDOW

METHODS = ("diagonal", "elastic")
PER_ROLE = 6
TEMPLATES = 2 * PER_ROLE
BAND = 2
SIDE = 0.05
FLOOR = 1e-6
DECIMALS = 8
BATCH = 32
SCAN_WINDOWS = 512


def _cost(a, b):
    # Direct differences avoid subtracting large, almost equal squared norms.
    diff = a - b
    return np.einsum("...d,...d->...", diff, diff) / WIDTH


def _diagonal(local):
    return sum(local(i, i) for i in range(WINDOW)) / WINDOW


def _elastic(local):
    """Two rows. Each cell handles the entire batch, including both endpoints."""
    prev = [np.inf] * (WINDOW + 1)
    prev[0] = 0.0
    for i in range(WINDOW):
        row = [np.inf] * (WINDOW + 1)
        for j in range(max(0, i - BAND), min(WINDOW, i + BAND + 1)):
            side = np.minimum(prev[j + 1], row[j]) + SIDE
            row[j + 1] = local(i, j) + np.minimum(prev[j], side)
        prev = row
    return prev[-1] / WINDOW


def medoids(group):
    """Indices within an original-order group. Compute each unordered pair once."""
    n = len(group)
    require(n > 0, "we2_group")
    a, b = np.triu_indices(n, 1)
    diagonals = [_cost(group[a, i], group[b, i]) for i in range(WINDOW)]

    def local(i, j):
        return diagonals[i] if i == j else _cost(group[a, i], group[b, j])

    result = {}
    matrix = np.zeros((n, n))
    for method, distance in zip(METHODS, (_diagonal, _elastic), strict=True):
        matrix[a, b] = matrix[b, a] = distance(local)
        # A tied sum must not depend on the position of the zero diagonal.
        result[method] = min(range(n), key=lambda k: math.fsum(matrix[k]))
    return result


def _costs(points, templates):
    # A source frame contributes to as many as twelve overlapping windows.
    # Compute every frame/position cost once, with <= 3 MiB of differences.
    size = len(templates)
    steps = templates.transpose(1, 0, 2).reshape(WINDOW * size, WIDTH)
    flat = points.reshape(-1, WIDTH)
    result = np.empty((len(flat), len(steps)))
    chunk = 4096 // len(steps)
    for start in range(0, len(flat), chunk):
        part = slice(start, start + chunk)
        result[part] = _cost(flat[part, None, :], steps)
    return result.reshape(*points.shape[:2], WINDOW, size)


def margins(points, templates):
    """Batch of normalized waves. A window never traverses the batch dimension."""
    width = points.shape[1] - WINDOW + 1
    extra = None
    if len(templates) == 2:
        # Shared medoids are common. Keep the elastic positions contiguous.
        base, diagonal = templates["elastic"], templates["diagonal"]
        changed = np.any(base != diagonal, axis=(1, 2))
        refs = np.concatenate((base, diagonal[changed]))
        extra = np.arange(TEMPLATES)
        extra[changed] = np.arange(TEMPLATES, len(refs))
    else:
        refs = next(iter(templates.values()))
    costs = _costs(points, refs)

    def local(i, j):
        return costs[:, i : i + width, j, :TEMPLATES]

    def fixed(i, j):
        if extra is None:
            return local(i, j)
        return np.take(costs[:, i : i + width, j], extra, axis=-1)

    result = {}
    for method in templates:
        d = _diagonal(fixed) if method == "diagonal" else _elastic(local)
        raw = d[..., PER_ROLE:].min(axis=-1) - d[..., :PER_ROLE].min(axis=-1)
        require(np.isfinite(raw).all(), "we2_distance")
        result[method] = np.round(raw, DECIMALS)
    return result


@dataclass(frozen=True, slots=True)
class Model:
    center: np.ndarray
    scale: np.ndarray
    templates: np.ndarray
    cut: float
    method: str

    def __post_init__(self):
        for name, shape in (
            ("center", (WIDTH,)),
            ("scale", (WIDTH,)),
            ("templates", (TEMPLATES, WINDOW, WIDTH)),
        ):
            value = getattr(self, name)
            require(
                type(value) is np.ndarray
                and value.dtype == np.float64
                and value.shape == shape
                and np.isfinite(value).all(),
                "we2_parameter",
            )
            # Own only the parameters, never a view into the fitting examples.
            object.__setattr__(
                self, name, np.frombuffer(value.tobytes(), np.float64).reshape(shape)
            )
        require(
            type(self.method) is str
            and self.method in METHODS
            and type(self.cut) is float
            and math.isfinite(self.cut)
            and self.cut >= 0
            and np.all(self.scale >= FLOOR),
            "we2_model",
        )

    def scan(self, vectors):
        """One margin per possible closure starting at frame 12, before the cut."""
        require(
            type(vectors) is np.ndarray
            and vectors.dtype == np.float32
            and vectors.ndim == 2
            and vectors.shape[1] == WIDTH
            and len(vectors) >= WINDOW,
            "we2_signal",
        )
        scores = np.empty(len(vectors) - WINDOW + 1)
        for start in range(0, len(scores), SCAN_WINDOWS):
            stop = min(len(scores), start + SCAN_WINDOWS)
            block = vectors[start : stop + WINDOW - 1]
            require(np.isfinite(block).all(), "we2_nonfinite")
            x = (block - self.center) / self.scale
            scores[start:stop] = margins(x[None], {self.method: self.templates})[
                self.method
            ][0]
        return scores
