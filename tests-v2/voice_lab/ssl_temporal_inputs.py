"""KS842. Fold-local standardization for frozen synthetic mHuBERT windows."""

import numpy as np

from experiment import require

_ROWS = 2916
_FOLD = 1296
_WINDOW = (63, 768)
_FLOOR = 1e-5
# One dense f64 workspace for 32 windows is under 12 MiB.
_CHUNK = 32


def _array(x, dtype):
    return type(x) is np.ndarray and x.dtype == dtype and x.dtype.metadata is None


def _parts(n):
    for start in range(0, n, _CHUNK):
        yield slice(start, start + _CHUNK)


def _indices(ids):
    require(
        _array(ids, np.intp)
        and ids.ndim == 1
        and len(ids) in (_FOLD, _ROWS)
        and 0 <= ids[0]
        and ids[-1] < _ROWS
        and np.all(ids[1:] > ids[:-1]),
        "ks842_indices",
    )


def statistics(x, ids):
    """Fit all 63 steps of exactly the selected training rows, in their order."""
    require(
        _array(x, np.float32)
        and x.shape == (_ROWS, *_WINDOW)
        and x.flags.c_contiguous
        and not x.flags.writeable,
        "ks842_training",
    )
    _indices(ids)
    count = len(ids) * _WINDOW[0]
    mean = np.zeros(_WINDOW[1], dtype=np.float64)
    for part in _parts(len(ids)):
        selected = x[ids[part]]
        require(np.isfinite(selected).all(), "ks842_features")
        mean += selected.sum(axis=(0, 1), dtype=np.float64)
    mean /= count

    # A second pass avoids the cancellation in E[x²] - E[x]².
    scale = np.zeros_like(mean)
    for part in _parts(len(ids)):
        centered = x[ids[part]] - mean
        np.square(centered, out=centered)
        scale += centered.sum(axis=(0, 1))
    np.maximum(np.sqrt(scale / count), _FLOOR, out=scale)
    return np.frombuffer(mean.tobytes(), np.float64), np.frombuffer(
        scale.tobytes(), np.float64
    )


def transform(x, mean, scale):
    """Apply fixed statistics independently, returning owned, writable f32 for Torch."""
    require(
        _array(x, np.float32)
        and x.ndim in (2, 3)
        and x.shape[-2:] == _WINDOW
        and len(x) > 0,
        "ks842_window",
    )
    require(
        all(
            _array(v, np.float64) and v.shape == (_WINDOW[1],) and np.isfinite(v).all()
            for v in (mean, scale)
        )
        and np.all(scale >= _FLOOR),
        "ks842_statistics",
    )
    result = np.empty(x.shape, dtype=np.float32)
    rows = x[None] if x.ndim == 2 else x
    output = result[None] if x.ndim == 2 else result
    for part in _parts(len(rows)):
        require(np.isfinite(rows[part]).all(), "ks842_features")
        values = rows[part] - mean
        # For finite external f64 parameters even a ratio beyond the f64
        # range has a defined clipped endpoint. Fitted f32 ranges cannot overflow.
        with np.errstate(over="ignore"):
            values /= scale
        np.clip(values, -5.0, 5.0, out=values)
        output[part] = values
    return result
