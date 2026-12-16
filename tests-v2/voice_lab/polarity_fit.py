"""Frozen VP1 multinomial probe. Fit and scale on generated examples only."""

import hashlib
import re
import warnings
from collections import Counter
from itertools import product

from experiment import require
from nbest import fingerprint

LABELS = ("off", "on", "reject")
THRESHOLD = 0.90
TRAIN = 2160


def design(labels, voices, phrases):
    require(
        len(labels) == len(voices) == len(phrases) == TRAIN
        and all(y in LABELS for y in labels)
        and all(type(v) is int and 0 <= v < 3 for v in voices)
        and all(re.fullmatch(r"d(?:0[0-9]|1[01])-f0[0-9]", p) for p in phrases),
        "vp_training_shape",
    )
    cells = Counter(zip(labels, voices, phrases, strict=True))
    require(
        all(
            cells[y, v, f"d{d:02}-f{f:02}"] == 2
            for y, v, d, f in product(LABELS, range(3), range(12), range(10))
        ),
        "vp_unbalanced",
    )
    return [int(p[1:3]) % 3 for p in phrases]


def scale(x, other):
    import numpy as np

    require(
        x.ndim == 2
        and len(x)
        and x.shape[1] > 0
        and other.ndim == 2
        and len(other)
        and other.shape[1] == x.shape[1]
        and np.isfinite(x).all()
        and np.isfinite(other).all(),
        "vp_scale",
    )
    z = x.astype(np.float64)
    mu = z.mean(axis=0)
    std = np.maximum(z.std(axis=0), 1e-6)
    return (
        np.clip((z - mu) / std, -6.0, 6.0),
        np.clip((other.astype(np.float64) - mu) / std, -6.0, 6.0),
        mu,
        std,
    )


def apply(x, labels, other):
    """One fit. No auxiliary labels or identifiers in the feature matrix."""
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    a, b, mu, std = scale(x, other)
    require(len(labels) == len(a) and set(labels) == set(LABELS), "vp_training_labels")
    model = LogisticRegression(
        alpha=100.0,
        l1_ratio=0.0,
        fit_intercept=True,
        solver="lbfgs",
        max_iter=500,
        tol=1e-6,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(a, labels)
    require(tuple(model.classes_) == LABELS, "vp_class_order")
    values = model.predict_proba(b)
    require(
        values.shape == (len(other), len(LABELS))
        and np.isfinite(values).all()
        and (values >= 0).all()
        and (values <= 1).all()
        and np.max(np.abs(values.sum(axis=1) - 1)) < 1e-7,
        "vp_invalid_prediction",
    )
    digest = hashlib.sha256()
    for v in (mu, std, model.coef_, model.intercept_):
        digest.update(np.asarray(v, dtype="<f8").tobytes())
    return values, dict(
        sha256=digest.hexdigest(),
        iterations=int(model.n_iter_.max()),
        count=len(labels),
    )


def matrix(labels, estimates):
    grid = {y: dict.fromkeys(LABELS, 0) for y in LABELS}
    for y, scores in zip(labels, estimates, strict=True):
        decision = next(
            (k for k, p in zip(LABELS, scores, strict=True) if p >= THRESHOLD), "reject"
        )
        grid[y][decision] += 1
    return grid


def probe(features, keys, training, references):
    """Each test row maps to a verified unique PCM. No test input reaches fit."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    labels, voices, phrases = (list(v) for v in zip(*training, strict=True))
    destinations = design(labels, voices, phrases)
    require(
        keys[:TRAIN] == list(range(TRAIN))
        and len(keys) == TRAIN + sum(len(rows) for rows, _ in references.values())
        and all(type(k) is int and TRAIN <= k < len(features) for k in keys[TRAIN:])
        and list(dict.fromkeys(keys)) == list(range(len(features))),
        "vp_split_or_order",
    )
    x = features[:TRAIN]
    y = np.asarray(labels)
    cv = {}
    with threadpool_limits(limits=1):
        for key, groups in (("voice", voices), ("destination", destinations)):
            for i in range(3):
                held = np.asarray(groups) == i
                require(held.sum() == TRAIN // 3, "vp_fold")
                scores, meta = apply(x[~held], y[~held], x[held])
                cv[f"{key}_{i}"] = meta | {"matrix": matrix(y[held], scores)}
        scores, fit = apply(x, y, features[TRAIN:])

    predictions = {}
    lookup = iter(keys[TRAIN:])
    for split, (rows, _) in references.items():
        predictions[split] = [
            dict(
                id=row["id"],
                clip=row["clip"],
                pcm_f32le_sha256=row["pcm_f32le_sha256"],
                p=dict(zip(LABELS, scores[next(lookup) - TRAIN].tolist(), strict=True)),
            )
            for row in rows
        ]
    return predictions, dict(
        folds=cv, final=fit, prediction_sha256=fingerprint(predictions)
    )
