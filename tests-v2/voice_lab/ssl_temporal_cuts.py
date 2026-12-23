"""KS843. Synthetic KS840 margins and out-of-fold calibration.

The caller authenticates the WN3 waves and binds predictions and head pins
to their folds. The internal target never suppresses transfer evaluation.
"""

import math
import re

import numpy as np

from experiment import require
from hybrid_run import sha
import ssl_probe as probe


def margin(logits):
    """Score a single global row as logit 0 minus logsumexp of logits 1..8."""
    require(
        type(logits) is np.ndarray
        and logits.dtype == np.float32
        and logits.dtype.metadata is None
        and logits.shape == (9,)
        and np.isfinite(logits).all(),
        "ks843_logits",
    )
    # Subtract in binary64 before adding the log correction. Even ties at
    # the float32 maximum retain their multiplicity. Remove just one pivot.
    others = logits[1:].tolist()
    pivot = max(others)
    others.remove(pivot)
    correction = math.log1p(math.fsum(math.exp(x - pivot) for x in others))
    return (float(logits[0]) - pivot) - correction


def summarize(training, oof, fold_pins, final_pin):
    """Return the KS819 fitted receipt in canonical WN3 training order."""
    require(
        type(oof) is np.ndarray
        and oof.dtype == np.float64
        and oof.dtype.metadata is None
        and oof.shape == (2916,),
        "ks843_oof",
    )
    require(
        type(fold_pins) is list
        and len(fold_pins) == 9
        and all(
            type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in (*fold_pins, final_pin)
        ),
        "ks843_pins",
    )
    roles, _, records, seal = probe._partition(training)
    reference = probe.reference
    expected = [e for e in reference._catalog() if e.line.group not in reference.HOLD]
    require([e for e, _, _ in training] == expected, "ks843_order")
    controls = np.isin(roles, reference._NEGATIVE)
    cut, loose = probe._cuts(oof, controls)
    by_role = {}
    for role in reference._ROLES:
        values = oof[roles == role]
        by_role[role] = dict(
            n=len(values),
            strict=int((values > cut).sum()),
            loose=int((values > loose).sum()),
        )
    return dict(
        n=len(training),
        width=768,
        positives=int((~controls).sum()),
        controls=int(controls.sum()),
        cut=cut,
        loose=loose,
        folds=[
            dict(**record, model_sha256=pin)
            for record, pin in zip(records, fold_pins, strict=True)
        ],
        by_role=by_role,
        partitions_sha256=seal,
        oof_sha256=sha(oof.astype("<f8", copy=False).tobytes()),
        model_sha256=final_pin,
    )


def passes(fitted):
    """Check the internal target only, after receipt validation by the caller."""
    by = fitted.get("by_role") if type(fitted) is dict else None
    require(
        type(by) is dict
        and by.keys() == set(probe.reference._ROLES)
        and all(
            type(row) is dict
            and type(row.get("strict")) is int
            and 0 <= row["strict"] <= 324
            for row in by.values()
        ),
        "ks843_roles",
    )
    controls = probe.reference._NEGATIVE
    return (
        not any(by[r]["strict"] for r in controls)
        and sum(by[r]["strict"] for r in by if r not in controls) > 570
    )
