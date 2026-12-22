"""WK262-S. Competing segment paths on synthetic PCM. No model or corpus I/O."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import mel_causal as mel
from polarity_corpus import HIGH, LOW, MARGIN
from wake_alignment_store import _bound
import wake_sequence_decode as dec
from wake_sequence_model import HOLD

_PLAN = "39a6dcde4b5cb2c48b2d7d0c69ddec909d10a32243a3cec4c3c7f954dae9f198"
_STEP, _DURATION, _STAGES = 320, 12, 4
_CLASSES, _WIDTH = 10, 48
_ROLES = dec.wla.ROLES + dec.pairs.ROLES
_NEGATIVE = ("rival", "bare", "quote")
_GROUPS = tuple(g for g in range(60) if g not in HOLD)
_CURVE = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
assert mel.FRAME == 4 * _STEP and 2 * mel.BANDS == _WIDTH


def _catalog():
    # Verify WLA2 key order followed by WN2 generation order using only
    # training templates. Do not call the reserve exclusion inventories.
    def grid(lines):
        return tuple(
            dec.wla.Example(line, voice, profile)
            for voice in range(3)
            for line in lines
            for profile in dec.wla.PROFILES
        )

    lines = tuple(
        line
        for g, target in enumerate(dec.wla.DESTINATIONS)
        for line in dec.wla._group(g, target)
    )
    initial = sorted(grid(lines), key=lambda e: e.key)
    return (*initial, *grid(tuple(dec.pairs._scripts(initial))))


def _checked(bank, spans):
    require(
        type(HOLD) is tuple
        and type(_GROUPS) is tuple
        and all(type(g) is int for g in (*HOLD, *_GROUPS))
        and HOLD == (0, 7, 14, 21, 28, 35)
        and _GROUPS == tuple(g for g in range(60) if g not in HOLD),
        "wk262_hold",
    )
    require(
        type(bank) is tuple and type(spans) is list and len(bank) == len(spans) == 3240,
        "wk262_inventory",
    )
    training, seen = [], set()
    for row, parts, expected in zip(bank, spans, _catalog(), strict=True):
        require(type(row) is tuple and len(row) == 2, "wk262_row")
        e, raw = row
        tokens = dec.labels(e)
        require(e == expected, "wk262_order")
        require(
            type(raw) is bytes
            and 2 * LOW <= len(raw) <= 2 * HIGH
            and len(raw) % 2 == 0
            and any(raw),
            "wk262_pcm",
        )
        hashes = dec.pairs._hashes(raw)
        require(seen.isdisjoint(hashes), "wk262_duplicate")
        seen.update(hashes)
        require(type(parts) is list and len(parts) == len(tokens), "wk262_alignment")
        previous = MARGIN
        for part, token in zip(parts, tokens, strict=True):
            previous = _bound(part, token, previous, len(raw) // 2 - MARGIN)
        if e.line.group not in HOLD:
            training.append((e, raw, parts))
    require(len(training) == 2916, "wk262_split")
    return training


def _targets(parts, steps):
    # B=0, O=1. Only the very first token can own the four N or R states.
    centers = np.arange(steps) * _STEP + _STEP // 2
    labels = np.zeros(steps, dtype=np.intp)
    for i, (token, start, end) in enumerate(parts):
        inside = (start <= centers) & (centers < end)
        symbol = dec.TOKENS[token]
        if i == 0 and symbol in ("name", "rival"):
            offset = 2 if symbol == "name" else 6
            labels[inside] = offset + (centers[inside] - start) * _STAGES // (
                end - start
            )
        else:
            labels[inside] = 1
    return labels


def _extract(pcm):
    bands = mel.features(pcm).reshape(-1, mel.BANDS)
    return bands, np.any(pcm.reshape(-1, _STEP), axis=1)


def _vectors(bands):
    x = bands.astype(np.float64)
    return np.concatenate((x, np.diff(x, axis=0, prepend=0.0)), axis=1)


def _moments(x, y):
    # Sufficient statistics per wave. No global centering before splitting.
    stats = np.zeros((_CLASSES + 1, _WIDTH + 1), dtype=np.float64)
    stats[:-1, -1] = np.bincount(y, minlength=_CLASSES)
    np.add.at(stats[:, :-1], y, x)
    stats[-1, :-1] = (x * x).sum(axis=0)
    return stats


def _estimate(stats):
    n = stats[:-1, -1:]
    require((n > 0).all(), "wk262_support")
    sums = stats[:-1, :-1]
    means = sums / n
    variance = (stats[-1, :-1] - (means * sums).sum(axis=0)) / n.sum()
    weights = means / np.maximum(variance, 1e-6)
    bias = -0.5 * (means * weights).sum(axis=1, keepdims=True)
    params = np.concatenate((weights, bias), axis=1)
    require(np.isfinite(params).all(), "wk262_estimate")
    return params


def _path(stages):
    """Best complete four-stage path for each exclusive step end, including zero."""
    prev = np.zeros(len(stages) + 1)  # an arbitrary B prefix, of relative cost 0
    for stage in stages.T:
        cumulative = np.concatenate(([0.0], np.cumsum(stage)))
        # For end t, try starts s in [t-12,t). Earlier stages must end at s.
        starts = np.pad(
            (prev - cumulative)[:-1], (_DURATION - 1, 0), constant_values=-np.inf
        )
        windows = np.lib.stride_tricks.sliding_window_view(starts, _DURATION)
        prev = np.concatenate(([-np.inf], cumulative[1:] + windows.max(axis=1)))
    return prev


def _margins(relative):
    name = _path(relative[:, 2:6])
    rival = _path(relative[:, 6:10])
    other = np.concatenate(([0.0], np.cumsum(relative[:, 1])))
    # Competitor can follow B or a finished rival by zero or more O steps.
    competing = other + np.maximum.accumulate(np.maximum(0, rival) - other)
    return (name - competing)[1:]


def _raw(params, bands, audible):
    x = _vectors(bands)
    # Keep dot products independent of prefix length and of BLAS blocking.
    scores = np.einsum("tf,kf->tk", x, params[:, :-1], optimize=False) + params[:, -1]
    margins = _margins(scores - scores[:, :1])
    require(np.isfinite(margins[_STAGES - 1 :]).all(), "wk262_margin")
    margins[~audible] = -np.inf
    return margins.reshape(-1, 4).max(axis=1)


@dataclass(frozen=True, eq=False, slots=True)
class Model:
    _params: np.ndarray
    cut: float

    def __post_init__(self):
        p = self._params
        require(
            type(p) is np.ndarray
            and p.shape == (_CLASSES, _WIDTH + 1)
            and p.dtype == np.float64
            and np.isfinite(p).all()
            and type(self.cut) is float
            and 0 <= self.cut < np.inf,
            "wk262_model",
        )
        frozen = np.frombuffer(p.tobytes(), dtype=np.float64).reshape(p.shape)
        object.__setattr__(self, "_params", frozen)

    def fingerprint(self):
        header = encode(dict(protocol_sha256=_PLAN, frontend=mel._frontend_recipe()))
        return sha(
            header
            + self._params.astype("<f8", copy=False).tobytes()
            + np.array([self.cut], dtype="<f8").tobytes()
        )

    def scores(self, pcm):
        """One diagnostic margin per 1280 samples. No padding by this API."""
        raw = _raw(self._params, *_extract(pcm))
        return np.where(raw == -np.inf, -1.0, raw - self.cut)

    def scan(self, pcm):
        scores = self.scores(pcm)
        hits = np.flatnonzero(scores > 0)
        return scores, int(hits[0]) + 1 if hits.size else None

    def first(self, pcm):
        return self.scan(pcm)[1]


def _folds(voice, family, rows):
    for v in np.unique(voice[rows]):
        for group in np.unique(family[rows]):
            same_voice = voice[rows] == v
            same_family = family[rows] == group
            train = rows[~same_voice & ~same_family]
            test = rows[same_voice & same_family]
            require(train.size and test.size, "wk262_fold")
            yield train, test


def _calibrate(training):
    voice, family, role, waves, moments = [], [], [], [], []
    for e, raw, parts in training:
        voice.append(e.voice)
        family.append(_GROUPS.index(e.line.group) % 3)
        role.append(e.line.role)
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
        bands, audible = _extract(np.pad(pcm, (0, -pcm.size % mel.FRAME)))
        steps = pcm.size // _STEP
        moments.append(_moments(_vectors(bands[:steps]), _targets(parts, steps)))
        waves.append((bands, audible))
    stats = np.stack(moments)
    voices, families, roles = map(np.asarray, (voice, family, role))
    controls = np.isin(roles, _NEGATIVE)
    rows = np.arange(len(training))

    def crossfit(subset):
        peaks = np.full(len(rows), np.nan)
        for train, test in _folds(voices, families, subset):
            require(np.isnan(peaks[test]).all(), "wk262_repeated")
            params = _estimate(stats[train].sum(axis=0))
            peaks[test] = [_raw(params, *waves[i]).max() for i in test]
        require(np.isfinite(peaks[subset]).all(), "wk262_coverage")
        return peaks

    def threshold(peaks, subset):
        negative = subset[controls[subset]]
        require(negative.size, "wk262_controls")
        return max(0.0, float(peaks[negative].max()))

    def counts(hits):
        def count(mask):
            return dict(n=int(mask.sum()), crossings=int(hits[mask].sum()))

        return dict(
            initial=count(~controls),
            controls=count(controls),
            requests=count(np.isin(roles, ("on", "off"))),
            by_role={r: count(roles == r) for r in _ROLES},
        )

    oof = crossfit(rows)
    external = np.zeros(len(rows), dtype=bool)
    folds = []
    for train, test in _folds(voices, families, rows):
        inner_cut = threshold(crossfit(train), train)
        external[test] = oof[test] > inner_cut
        folds.append(dict(train=len(train), test=len(test), cut=inner_cut))
    cut = threshold(oof, rows)
    model = Model(_estimate(stats.sum(axis=0)), cut)
    return model, dict(
        oof=dict(
            folds=folds,
            nested=counts(external),
            curve=[dict(cut=c, **counts(oof > c)) for c in _CURVE],
        ),
        calibration=dict(cut=cut, **counts(oof > cut)),
    )


def fit(bank, spans):
    """Train from authenticated WN3-A inputs. The reserve is never scored here."""
    model, results = _calibrate(_checked(bank, spans))
    return model, dict(
        schema="nexa-synthetic-segmental-name-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        protocol_sha256=_PLAN,
        train=2916,
        held=324,
        model=dict(
            sha256=model.fingerprint(), parameter_bytes=model._params.nbytes + 8
        ),
        **results,
    )
