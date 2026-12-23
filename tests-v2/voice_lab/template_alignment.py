"""DT752. Prefix costs for normalized synthetic trajectories, without a decision."""

import numpy as np

from experiment import require

_LENGTH = 24
_BANDS = 24


def costs(templates, steps, low, high):
    """Return D(24, j)/24 at column j-1 for every template and closure.

    Starts are counts of signal steps skipped, inclusive at both ends.
    Unreachable closures remain at positive infinity.
    """
    require(
        type(templates) is np.ndarray
        and templates.dtype == np.float64
        and templates.ndim == 3
        and templates.shape[0] > 0
        and templates.shape[1:] == (_LENGTH, _BANDS)
        and np.isfinite(templates).all(),
        "dt752_templates",
    )
    require(
        type(steps) is np.ndarray
        and steps.dtype == np.float64
        and steps.ndim == 2
        and 1 <= len(steps) <= 64
        and steps.shape[1] == _BANDS
        and np.isfinite(steps).all(),
        "dt752_steps",
    )
    require(
        type(low) is int and type(high) is int and 0 <= low <= high <= len(steps),
        "dt752_starts",
    )

    templates = np.ascontiguousarray(templates)
    steps = np.ascontiguousarray(steps)
    # Keep the template index innermost so shifting j needs only row slices.
    older = np.full((len(steps) + 1, len(templates)), np.inf)
    previous = older.copy()
    previous[low : high + 1] = 0.0
    last = np.zeros_like(previous[1:])
    for i in range(1, _LENGTH + 1):
        # Reduce only the 24 contiguous bands, without a BLAS batch plan.
        local = np.einsum(
            "tb,pb->tp", steps, templates[:, i - 1], optimize=False, order="C"
        )
        np.subtract(1.0, local, out=local)
        np.clip(local, 0.0, 2.0, out=local)

        # Consume D(i-2) before reusing that row. The initial -1 row is
        # unreachable, so its placeholder previous cost never enters a path.
        last += older[:-1]
        last += local
        older[0] = np.inf
        np.minimum(previous[:-1] + local, last, out=older[1:])
        stretched = previous[:-2] + (local[:-1] + local[1:]) * 0.5
        np.minimum(older[2:], stretched, out=older[2:])
        older, previous = previous, older
        last = local

    return np.divide(previous[1:].T, _LENGTH, order="C")
