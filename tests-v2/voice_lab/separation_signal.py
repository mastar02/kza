"""SS98-S. One offline projection, no names, timestamps or recognition scores."""

import numpy as np

from experiment import require
from fresh_bank import to_wave
from signal_views import pcm_units


def _dot(a, b):
    # Fixed array order; avoid a platform-dependent threaded BLAS reduction.
    return float(np.sum(a * b, dtype=np.float64))


def project(original, streams):
    """Return a mono S16 WAV and closed diagnostics. A tie preserves the input."""
    require(
        type(original) is np.ndarray
        and original.ndim == 1
        and original.flags.c_contiguous
        and 1280 <= original.size <= 250 * 1280
        and original.size % 1280 == 0
        and type(streams) is np.ndarray
        and streams.dtype == np.dtype("<f4")
        and streams.dtype.metadata is None
        and streams.shape in ((1, original.size), (2, original.size))
        and np.isfinite(streams).all(),
        "ss98_pair",
    )
    units = pcm_units(original).astype("<i2")
    require(not np.any(original.view("<u4") == 0x80000000), "ss98_zero")
    x = original.astype("<f8")
    power = _dot(x, x)
    ranked = []
    for i, row in enumerate(streams):
        y = row.astype("<f8")
        energy = _dot(y, y)
        inner = _dot(x, y)
        score = abs(inner) / (power * energy) ** 0.5 if power and energy else 0.0
        ranked.append((min(1.0, score), i, energy, inner))
    ranked.sort(key=lambda t: -t[0])
    best, index, energy, inner = ranked[0]
    runner = ranked[1][0] if len(ranked) == 2 else None
    info = dict(
        choice=None,
        best_hex=best.hex(),
        next_hex=None if runner is None else runner.hex(),
        best_ppm=round(best * 1_000_000),
        next_ppm=None if runner is None else round(runner * 1_000_000),
        limited=False,
        flipped=False,
    )
    if not power:
        status = "silent"
    elif not any(r[2] for r in ranked):
        status = "empty"
    elif best < 0.65:
        status = "weak"
    elif runner is not None and best - runner < 0.05:
        status = "tie"
    else:
        status = "selected"
        source = streams[index].astype("<f8") * (inner / energy)
        peak = float(np.max(np.abs(source)))
        require(np.isfinite(peak) and peak > 0, "ss98_projection")
        if peak > 0.95:
            source *= 0.95 / peak
        units = np.rint(source * 32768).astype("<i2")
        info.update(choice=index, limited=peak > 0.95, flipped=inner < 0)
    return to_wave(units.tobytes()), dict(info, status=status)
