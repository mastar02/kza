"""DT753. First-token templates for synthetic WN3-A training only."""

from collections import defaultdict

import numpy as np

from experiment import require
import mel_causal as mel
import segmental_name as name

_STEPS = 24
_STEP = name._STEP
_ROLES = ("on", "off", "rival", "bare", "quote")


def _check(bands):
    require(
        type(bands) is np.ndarray
        and bands.dtype in (np.float32, np.float64)
        and bands.ndim == 2
        and bands.shape[1] == mel.BANDS
        and len(bands) > 0
        and np.isfinite(bands).all(),
        "dt753_bands",
    )


def normalize(bands):
    """Center and L2-normalize each step independently, including quiet steps."""
    _check(bands)
    x = bands.astype(np.float64, order="C")
    # Keep squared norms finite even for extreme float64 inputs.
    peak = np.max(np.abs(x), axis=1, keepdims=True)
    scale = np.where(peak > np.sqrt(np.finfo(float).max / (8 * mel.BANDS)), peak, 1.0)
    x /= scale
    x -= x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6 / scale)


def prototype(bands, start, end, samples):
    """Use complete unpadded steps whose centers lie in [start, end)."""
    _check(bands)
    require(
        all(type(v) is int for v in (start, end, samples))
        and 0 <= start < end <= samples
        and samples // _STEP <= len(bands),
        "dt753_span",
    )
    steps = samples // _STEP
    centers = np.arange(steps) * _STEP + _STEP // 2
    part = bands[:steps][(start <= centers) & (centers < end)].astype(np.float64)
    require(len(part) > 0, "dt753_empty")
    # Interpolate the original bands, before centering or scaling the rows.
    position = np.linspace(0, len(part) - 1, _STEPS)
    left = position.astype(np.intp)
    right = np.minimum(left + 1, len(part) - 1)
    fraction = (position - left)[:, None]
    return normalize((1 - fraction) * part[left] + fraction * part[right])


def _cells(training):
    require(type(training) is list and len(training) == 2916, "dt753_population")
    rows = [e for e in name._catalog() if e.line.group in name._GROUPS]
    require(len(rows) == len(training), "dt753_population")
    cells = defaultdict(list)
    for i, (row, e) in enumerate(zip(training, rows, strict=True)):
        require(
            type(row) is tuple
            and len(row) == 3
            and type(row[0]) is type(e)
            and type(row[0].line) is type(e.line)
            and type(row[0].voice) is type(row[0].line.group) is int
            and row[0] == e,
            "dt753_order",
        )
        if e.line.role in _ROLES:
            family = name._GROUPS.index(e.line.group) % 3
            cells[e.voice, family, e.profile, e.line.role].append(i)
    require(
        len(cells) == 90 and all(len(c) == 18 for c in cells.values()), "dt753_cells"
    )
    return cells.values()


def _extract(row):
    e, raw, parts = row
    require(
        type(raw) is bytes
        and len(raw) > 0
        and len(raw) % 2 == 0
        and type(parts) is list
        and parts,
        "dt753_row",
    )
    name._bound(parts[0], name.dec.labels(e)[0], 0, len(raw) // 2)
    _, start, end = parts[0]
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
    padded = np.pad(pcm, (0, -pcm.size % mel.FRAME))
    bands = mel.features(padded).reshape(-1, mel.BANDS)
    return prototype(bands, start, end, pcm.size)


def select(training):
    """Return original indices and templates from authenticated _checked rows."""
    selected = {}
    for indices in _cells(training):
        paths = np.stack([_extract(training[i]) for i in indices])
        distances = np.square(paths - paths.mean(axis=0)).sum(axis=(1, 2))
        # Each cell is already in ascending training order.
        for j in np.argsort(distances, kind="stable")[:2]:
            selected[indices[j]] = paths[j]
    indices = tuple(sorted(selected))
    return indices, np.stack([selected[i] for i in indices])
