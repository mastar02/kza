"""DT751. First causal template margin, never a home authorization."""

from dataclasses import dataclass
from collections import Counter

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import mel_causal as mel
import segmental_name as reference
import template_alignment as align
import template_bank as bank
import wake_address_front as front

PLAN = "fff4f7b329d3fefe21eb516f850321b27b75524b91770d4ce2d18ea8356052c3"
_POSITIVE = ("on", "off")
_CONTROL = ("rival", "bare", "quote")
_FAMILIES = {group: i % 3 for i, group in enumerate(reference._GROUPS)}


def _immutable(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _check_pcm(raw, *, unit):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= 2560 * front.MAX_FRAMES
        and len(raw) % unit == 0,
        "dt751_signal",
    )


def _inputs(raw):
    _check_pcm(raw, unit=2560)
    return np.frombuffer(raw, dtype="<i2")


def _margins(costs, positive, audible):
    require(
        type(costs) is np.ndarray
        and costs.dtype == np.float64
        and costs.shape == (len(positive), len(audible))
        and not np.isnan(costs).any()
        and (costs >= 0).all()
        and np.all(np.isfinite(costs) == np.isfinite(costs[0])),
        "dt751_costs",
    )
    yes = costs[positive].min(axis=0)
    no = costs[~positive].min(axis=0)
    scores = np.minimum(0.5, no) - yes
    scores[~audible] = -1.0
    return np.maximum(-1.0, scores.reshape(-1, 4).max(axis=1))


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class Gallery:
    templates: np.ndarray
    positive: np.ndarray

    def __post_init__(self):
        x, y = self.templates, self.positive
        require(
            type(x) is np.ndarray
            and x.ndim == 3
            and x.shape[1:] == (24, 24)
            and x.dtype == np.float64
            and np.isfinite(x).all()
            and np.max(np.linalg.norm(x, axis=2), initial=0.0) <= 1 + 1e-12
            and type(y) is np.ndarray
            and y.dtype == np.bool_
            and y.shape == (len(x),)
            and (len(x), int(y.sum())) in ((80, 32), (180, 72)),
            "dt751_gallery",
        )
        object.__setattr__(self, "templates", _immutable(x))
        object.__setattr__(self, "positive", _immutable(y))

    def digest(self):
        return sha(
            self.templates.astype("<f8", copy=False).tobytes() + self.positive.tobytes()
        )

    def score(self, raw, vad):
        """Return the first VAD frame (zero-based) and all 80 ms margins.

        The dynamic program evaluates all legal ends at once. No decision
        can use a step past its own frame, even in a longer batch.
        """
        samples = _inputs(raw)
        n = samples.size // 1280
        out = np.full(n, -1.0)
        first = front._first(vad, samples)
        if first is None:
            return None, out
        require(type(first) is int and 0 <= first < n, "dt751_vad")
        left, end = max(0, first - 3), min(n, first + 13)
        high = 4 * (min(first + 2, end) - left)
        part = samples[: 1280 * end]
        bands = mel.features(part.astype(np.float32) / np.float32(32768))
        steps = bank.normalize(bands.reshape(-1, 24)[4 * left :])
        live = np.any(part.reshape(-1, 320)[4 * left :], axis=1)
        costs = align.costs(self.templates, steps, 0, high)
        scores = _margins(costs, self.positive, live)
        out[first:end] = scores[first - left :]
        return first, out


def crossing(curve, cut):
    require(
        type(cut) is float
        and 0 <= cut <= 0.5
        and type(curve) is np.ndarray
        and curve.ndim == 1
        and curve.dtype == np.float64
        and curve.size
        and np.all((curve >= -1) & (curve <= 0.5)),
        "dt751_crossing",
    )
    hit = np.flatnonzero(curve > cut)
    return int(hit[0]) + 1 if hit.size else None


def _partition(training, indices):
    require(
        type(indices) is tuple
        and len(indices) == 180
        and all(type(i) is int and 0 <= i < len(training) for i in indices)
        and indices == tuple(sorted(set(indices))),
        "dt751_selection",
    )
    voice, family, role = [], [], []
    for e, _raw, _parts in training:
        voice.append(e.voice)
        family.append(_FAMILIES[e.line.group])
        role.append(e.line.role)
    cells = Counter(
        (voice[i], family[i], training[i][0].profile, role[i]) for i in indices
    )
    require(
        cells
        == {
            (v, f, p, r): 2
            for v in range(3)
            for f in range(3)
            for p in reference.dec.wla.PROFILES
            for r in _POSITIVE + _CONTROL
        },
        "dt751_strata",
    )
    return tuple(map(np.asarray, (voice, family, role)))


def _calibrate(peaks, roles):
    controls = np.isin(roles, _CONTROL)
    require(
        peaks.shape == roles.shape == (2916,)
        and np.isfinite(peaks).all()
        and peaks.min() >= -1
        and peaks.max() <= 0.5
        and Counter(roles.tolist()) == dict.fromkeys(reference._ROLES, 324)
        and controls.sum() == 972,
        "dt751_calibration",
    )
    cut = max(0.0, float(np.sort(peaks[controls])[-10]))
    require(np.count_nonzero(peaks[controls] > cut) <= 9, "dt751_cut")
    return cut


def fit(training, vad):
    # Calibration visits every role. Padding may finish a frame, never a sample.
    require(type(training) is list and len(training) == 2916, "dt753_population")
    for row in training:
        require(type(row) is tuple and len(row) == 3, "dt753_order")
        _check_pcm(row[1], unit=2)
    indices, templates = bank.select(training)
    voices, families, roles = _partition(training, indices)
    idx = np.asarray(indices)
    gallery = Gallery(templates, np.isin(roles[idx], _POSITIVE))
    rows = np.arange(len(training))
    peaks = np.full(rows.size, np.nan)
    missing = np.zeros(rows.size, dtype=bool)
    folds = []
    for train, test in reference._folds(voices, families, rows):
        use = np.isin(idx, train)
        require(
            (len(train), len(test)) == (1296, 324)
            and np.isnan(peaks[test]).all()
            and not (set(voices[train]) & set(voices[test]))
            and not (set(families[train]) & set(families[test])),
            "dt751_split",
        )
        small = Gallery(gallery.templates[use], gallery.positive[use])
        require(len(small.positive) == 80, "dt751_fold_size")
        for i in test:
            raw = training[i][1]
            onset, curve = small.score(raw + bytes(-len(raw) % 2560), vad)
            peaks[i] = curve.max()
            missing[i] = onset is None
        folds.append(
            dict(
                voice=int(voices[test[0]]),
                family=int(families[test[0]]),
                template_sha256=small.digest(),
                indices_sha256=sha(encode(idx[use].tolist())),
            )
        )
    cut = _calibrate(peaks, roles)
    report = {}
    for role in reference._ROLES:
        subset = roles == role
        report[role] = dict(
            n=int(subset.sum()),
            no_vad=int(missing[subset].sum()),
            proposed=int((peaks[subset] > cut).sum()),
        )
    return (
        gallery,
        cut,
        dict(
            cut=cut,
            folds=folds,
            by_role=report,
            peaks_sha256=sha(peaks.astype("<f8", copy=False).tobytes()),
            indices_sha256=sha(encode(indices)),
            template_sha256=gallery.digest(),
        ),
    )
