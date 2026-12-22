"""WK276-D. One synthetic first-attack decision, without label or model I/O."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import mel_causal as mel
import segmental_name as wk262

HOLD = wk262.HOLD
_PLAN = "6e7aa3eddf942dcf62c730c5a4925c21651423a7abf9e2a046e077eed3003709"
_STEP, _SCALES = 320, (16, 24, 32)
_LENGTH, _WIDTH = _SCALES[-1], 8 * 12 * len(_SCALES) + 1
_MASS = (0.5, 0.25, 0.125, 0.125)
_BIAS, _L2 = 0.25, 0.001
_CLASS = {
    "on": 0,
    "off": 0,
    "rival": 1,
    "bare": 2,
    "quote": 3,
    "negative": 0,
    "payment": 0,
    "retract_on": 0,
    "retract_off": 0,
}


def _dependencies():
    require(
        type(mel.FRAME) is type(mel.BANDS) is int
        and mel.FRAME == 4 * _STEP
        and mel.BANDS == 24
        and wk262._NEGATIVE == ("rival", "bare", "quote")
        and wk262._ROLES == tuple(_CLASS),
        "wk276_dependencies",
    )


_dependencies()


def _attack(frames):
    """First of two consecutive energetic steps. Never rearm."""
    previous = False
    for index, frame in enumerate(frames):
        steps = frame.reshape(4, _STEP)
        energy = np.einsum("ij,ij->i", steps, steps, dtype=np.float64, optimize=False)
        for offset, hit in enumerate(energy >= _STEP * 0.003**2):
            if hit and previous:
                return 4 * index + offset - 1
            previous = hit
    return None


def _descriptor(bands):
    x = np.empty(_WIDTH, dtype=np.float64)
    blocks = x[:-1].reshape(len(_SCALES), 8, 12)
    for block, size in zip(blocks, _SCALES, strict=True):
        block[:] = (
            bands[:size].reshape(8, -1, 12, 2).mean(axis=(1, 3), dtype=np.float64)
        )
        block -= block.mean(axis=0)
        block /= max(1e-8, np.sqrt(np.sum(block * block)))
    blocks /= np.sqrt(len(_SCALES))
    x[-1] = _BIAS
    return x


def _observe(pcm):
    frames = mel._frames(pcm)
    start = _attack(frames)
    if start is None or start + _LENGTH > len(frames) * 4:
        return None
    tick = (start + _LENGTH + 3) // 4
    # Only run LM1 through this closure. Discard any extra steps of its final block.
    bands = mel._extract(frames[:tick]).reshape(-1, mel.BANDS)
    return start, tick, _descriptor(bands[start : start + _LENGTH])


def _predict(x, weights):
    # Identical contraction for a batch during cross-fitting and a single signal.
    return np.einsum("...j,j->...", x, weights, optimize=False)


@dataclass(frozen=True, eq=False, slots=True)
class Model:
    _params: np.ndarray
    cut: float

    def __post_init__(self):
        p = self._params
        require(
            type(p) is np.ndarray
            and p.shape == (_WIDTH,)
            and p.dtype == np.float64
            and np.isfinite(p).all()
            and type(self.cut) is float
            and 0 <= self.cut < np.inf,
            "wk276_model",
        )
        object.__setattr__(
            self, "_params", np.frombuffer(p.tobytes(), dtype=np.float64)
        )

    def fingerprint(self):
        header = encode(dict(protocol_sha256=_PLAN, frontend=mel._frontend_recipe()))
        return sha(header + np.append(self._params, self.cut).astype("<f8").tobytes())

    def scores(self, pcm):
        observed = _observe(pcm)
        out = np.full(pcm.size // mel.FRAME, -1.0)
        if observed is not None:
            _, tick, x = observed
            out[tick - 1] = _predict(x, self._params) - self.cut
            require(np.isfinite(out[tick - 1]), "wk276_margin")
        return out

    def scan(self, pcm):
        out = self.scores(pcm)
        hits = np.flatnonzero(out > 0)
        return out, int(hits[0]) + 1 if hits.size else None

    def first(self, pcm):
        return self.scan(pcm)[1]


def _covered(start, first):
    _, left, right = first
    overlap = min(right, (start + _LENGTH) * _STEP) - max(left, start * _STEP)
    return 4 * overlap >= 3 * (right - left)


def _design(training, classes):
    # Anchors affect only support for the gradient. Blind scoring always uses
    # the complete inventory, including mistimed attacks and absent windows.
    x = np.zeros((len(training), _WIDTH), dtype=np.float64)
    observed = np.zeros(len(training), dtype=bool)
    support = observed.copy()
    for i, (_, raw, parts) in enumerate(training):
        pcm = np.frombuffer(raw, "<i2").astype(np.float32) / np.float32(32768)
        shot = _observe(np.pad(pcm, (0, -pcm.size % mel.FRAME)))
        if shot is not None:
            start, _, x[i] = shot
            observed[i] = True
            support[i] = classes[i] != 0 or _covered(start, parts[0])
    return x, observed, support


def _solve(x, classes):
    counts = np.bincount(classes, minlength=len(_MASS))
    require((counts > 0).all(), "wk276_support")
    mass = (np.array(_MASS) / counts)[classes]
    signed = np.where(classes[:, None] == 0, x, -x)
    previous = weights = np.zeros(_WIDTH)
    step = 1 / (1 + _BIAS**2 + _L2)
    for k in range(1, 129):
        point = weights + (k - 1) / (k + 2) * (weights - previous)
        residual = mass * np.maximum(0, 1 - _predict(signed, point))
        gradient = _L2 * point - np.einsum("ij,i->j", signed, residual, optimize=False)
        previous, weights = weights, point - step * gradient
    require(np.isfinite(weights).all(), "wk276_weights")
    return weights


def _ranking(raw, roles, eligible):
    """Rank only controls with a window. An observed margin can itself equal −1."""
    # Include the full boundary tie. Do not use ranks to choose a second cut.
    ordered = np.sort(raw[eligible])[::-1]
    if not ordered.size:
        return []
    top = []
    for k in (1, 10, 50):
        limit = float(ordered[min(k, len(ordered)) - 1])
        selected = eligible & (raw >= limit)
        top.append(
            dict(
                rank=k,
                margin=limit,
                n=int(selected.sum()),
                by_role={
                    r: int(np.sum(selected & (roles == r))) for r in wk262._NEGATIVE
                },
            )
        )
    return top


def _calibrate(training):
    voices = np.array([e.voice for e, _, _ in training])
    families = np.array([wk262._GROUPS.index(e.line.group) % 3 for e, _, _ in training])
    roles = np.array([e.line.role for e, _, _ in training])
    classes = np.array([_CLASS[r] for r in roles], dtype=np.intp)
    controls = classes != 0
    rows = np.arange(len(training))
    x, observed, support = _design(training, classes)

    def learn(train):
        use = train[support[train]]
        return _solve(x[use], classes[use])

    def crossfit(subset):
        raw = np.full(len(rows), np.nan)
        for train, test in wk262._folds(voices, families, subset):
            require(np.isnan(raw[test]).all(), "wk276_repeated")
            raw[test] = np.where(observed[test], _predict(x[test], learn(train)), -1.0)
        require(np.isfinite(raw[subset]).all(), "wk276_coverage")
        return raw

    def threshold(raw, subset):
        negative = subset[controls[subset]]
        require(negative.size, "wk276_controls")
        return max(0.0, float(raw[negative].max()))

    def counts(hits):
        def count(mask):
            return dict(n=int(mask.sum()), crossings=int(hits[mask].sum()))

        return dict(
            initial=count(~controls),
            controls=count(controls),
            requests=count(np.isin(roles, ("on", "off"))),
            by_role={r: count(roles == r) for r in wk262._ROLES},
        )

    raw = crossfit(rows)
    nested = np.zeros(len(rows), dtype=bool)
    folds = []
    for train, test in wk262._folds(voices, families, rows):
        inner_cut = threshold(crossfit(train), train)
        nested[test] = raw[test] > inner_cut
        folds.append(dict(train=len(train), test=len(test), cut=inner_cut))
    cut = threshold(raw, rows)
    return Model(learn(rows), cut), dict(
        support=dict(
            used=int(support.sum()),
            no_window=int((~observed).sum()),
            initial_under_three_quarters=int((observed & ~support).sum()),
        ),
        oof=dict(
            folds=folds,
            nested=counts(nested),
            curve=[dict(cut=c, **counts(raw > c)) for c in (0.0, cut)],
            controls_observed=int((controls & observed).sum()),
            controls_no_window=int((controls & ~observed).sum()),
            upper_controls=_ranking(raw, roles, controls & observed),
        ),
        calibration=dict(cut=cut, **counts(raw > cut)),
    )


def fit(bank, spans):
    """One fixed shadow model. The caller authenticates WN3-A before entry."""
    _dependencies()
    require(HOLD is wk262.HOLD, "wk276_hold")
    training = wk262._checked(bank, spans)
    require(
        Counter(e.line.role for e, _, _ in training) == dict.fromkeys(_CLASS, 324),
        "wk276_roles",
    )
    model, report = _calibrate(training)
    return model, dict(
        schema="nexa-synthetic-early-token-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        protocol_sha256=_PLAN,
        train=2916,
        held=324,
        model=dict(
            sha256=model.fingerprint(), parameter_bytes=model._params.nbytes + 8
        ),
        **report,
    )
