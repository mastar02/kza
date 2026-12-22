"""WK300-F. Fixed whole-phrase contrast on the verified synthetic WN5 grid.

The caller authenticates the replicas, first closures, feature extraction and
the one-thread numerical environment. Missing vectors never become zero
features. No waveform, transcript, direction or room enters the regression.
"""

from dataclasses import dataclass
import struct

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_complete_bank_text as bank

_WIDTH = 384
_HELD = (1, 9, 17)
_CALIBRATION = (5, 13, 21)
_SPLITS = ("train", "calibration", "held")


@dataclass(frozen=True, slots=True, repr=False)
class Model:
    """Immutable little-endian f64 means, scales, slopes and free intercept."""

    _parameters: bytes
    threshold: float

    def __post_init__(self):
        require(
            type(self._parameters) is bytes
            and len(self._parameters) == 8 * (3 * _WIDTH + 1)
            and type(self.threshold) is float
            and np.isfinite(self.threshold)
            and self.threshold >= 0,
            "wk300_model",
        )
        params = np.frombuffer(self._parameters, dtype="<f8")
        require(
            np.isfinite(params).all() and (params[_WIDTH : 2 * _WIDTH] >= 1e-8).all(),
            "wk300_model",
        )

    @property
    def sha256(self) -> str:
        return sha(self._parameters + struct.pack("<d", self.threshold))


def _vector(x):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float64
        and x.dtype.metadata is None
        and x.shape == (_WIDTH,)
        and x.flags.c_contiguous
        and np.isfinite(x).all(),
        "wk300_vector",
    )


def _canonical(entries):
    require(type(entries) is tuple and len(entries) == bank.ROWS, "wk300_size")
    examples, _ = bank.grid()
    for pair in entries:
        require(type(pair) is tuple and len(pair) == 2, "wk300_pair")
        e, x = pair
        # dataclass equality alone treats True and 1 as the same identity.
        require(
            type(e) is bank.Example
            and type(e.line) is bank.Sentence
            and type(e.voice) is type(e.group) is int
            and all(
                type(s) is str
                for s in (e.profile, e.role, e.label, e.direction, e.line.text)
            ),
            "wk300_identity",
        )
        if x is not None:
            _vector(x)
    observed = tuple(e for e, _ in entries)
    if observed == examples[::-1]:
        return entries[::-1]
    require(observed == examples, "wk300_order")
    return entries


def _split(e):
    if e.group in _HELD:
        return "held"
    return "calibration" if e.group in _CALIBRATION else "train"


def _cell(e):
    return e.voice, e.group, e.profile


def _solve(rows):
    require(rows, "wk300_no_training")
    x = np.stack([v for _, v in rows])
    y = np.array([1.0 if e.label != "reject" else -1.0 for e, _ in rows])
    # Population moments are over complete training cells, before weighting.
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    weights = np.where(y > 0, 2.0, 1.0)
    # Weighted mean squared error: normalize by sum of weights, not row count.
    weighted = design.T * (weights / weights.sum())
    penalty = 0.1 * np.eye(_WIDTH + 1)
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(weighted @ design + penalty, weighted @ y)
    params = np.concatenate((mean, scale, beta))
    require(np.isfinite(params).all(), "wk300_fit")
    return params.astype("<f8", copy=False).tobytes()


def _raw(parameters, x):
    # Use the same reduction here and at inference, including threshold ties.
    params = np.frombuffer(parameters, dtype="<f8")
    mu, scale, slopes = params[:-1].reshape(3, _WIDTH)
    value = float(np.sum((x - mu) / scale * slopes) + params[-1])
    require(np.isfinite(value), "wk300_score")
    return value


def score(model, vector) -> float:
    """Score one available closure. A positive requires > model.threshold."""
    require(type(model) is Model, "wk300_model")
    _vector(vector)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _raw(model._parameters, vector)
    except FloatingPointError:
        raise Invalid("wk300_score") from None


def _counts(rows, threshold):
    n = len(rows)
    missing = sum(x is None for _, x, _ in rows)
    scores = [s for _, _, s in rows if s is not None]
    return dict(
        n=n,
        missing=missing,
        excluded=n - missing - len(scores),
        scored=len(scores),
        above_zero=sum(s > 0 for s in scores),
        passed=sum(s > threshold for s in scores),
    )


def _summary(rows, threshold):
    cells = {_cell(e) for e, _, _ in rows}
    missing = {_cell(e) for e, x, _ in rows if x is None}
    return dict(
        **_counts(rows, threshold),
        cells=len(cells),
        complete_cells=len(cells - missing),
        incomplete_cells=len(missing),
        positive=_counts([r for r in rows if r[0].label != "reject"], threshold),
        reject=_counts([r for r in rows if r[0].label == "reject"], threshold),
        roles={
            role: _counts([r for r in rows if r[0].role == role], threshold)
            for role in bank.ROLES
        },
    )


def fit(entries):
    """Fit only complete training cells, then calibrate on observed rejects.

    All split and role counts satisfy n = missing + excluded + scored.
    Excluded means a present vector in an incomplete training cell. In
    calibration and held every available vector contributes. above_zero
    counts raw scores > 0, passed applies the strict calibrated threshold.
    Both digests use canonical WN5 order. No per-example values are returned.
    """
    rows = _canonical(entries)
    training = [(e, x) for e, x in rows if _split(e) == "train"]
    incomplete = {_cell(e) for e, x in training if x is None}
    train = [(e, x) for e, x in training if _cell(e) not in incomplete]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            params = _solve(train)
            scored = [
                (
                    e,
                    x,
                    None
                    if x is None or (_split(e) == "train" and _cell(e) in incomplete)
                    else _raw(params, x),
                )
                for e, x in rows
            ]
    except (FloatingPointError, np.linalg.LinAlgError):
        raise Invalid("wk300_fit") from None
    splits = {name: [r for r in scored if _split(r[0]) == name] for name in _SPLITS}
    negatives = [
        s for e, _, s in splits["calibration"] if e.label == "reject" and s is not None
    ]
    require(negatives, "wk300_no_calibration")
    threshold = max(0.0, max(negatives))
    model = Model(params, threshold)
    summary = {name: _summary(part, threshold) for name, part in splits.items()}
    summary["train"]["used"] = len(train)
    return model, dict(
        **summary,
        model_sha256=model.sha256,
        entries_sha256=sha(
            encode([(e.key, None if x is None else sha(x)) for e, x in rows])
        ),
        scores_sha256=sha(encode([(e.key, s) for e, _, s in scored])),
        threshold=threshold,
        calibration_has_positive=summary["calibration"]["positive"]["passed"] > 0,
        held_has_positive=summary["held"]["positive"]["passed"] > 0,
        veto_held_control=summary["held"]["reject"]["passed"] > 0,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )
