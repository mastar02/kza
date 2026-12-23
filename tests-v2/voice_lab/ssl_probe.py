"""KS819. Weighted ridge on frozen synthetic features, for call detection only.

The caller supplies the authenticated training rows and their aligned vectors.
Only role determines the label. Neither the waveform nor the phrase enters
the fit. Both thresholds use strict > and the loose one is diagnostic only.
Fold digests bind the f64LE mean and slopes. The final digest also binds both
cuts. The out-of-fold digest follows the caller's training order.
"""

from dataclasses import dataclass
from itertools import product
import struct

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import segmental_name as reference

_N = 2916
_WIDTHS = (768, 1024)


def _vectors(x, prefix, widths):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.dtype.metadata is None
        and x.shape[:-1] == (*prefix, 6)
        and x.shape[-1] in widths
        and np.isfinite(x).all(),
        "ks819_vectors",
    )


def _normalize(x, mean=None):
    # Always own the workspace. Evaluation rows never contribute to centering.
    z = np.array(x, dtype=np.float64, order="C", copy=True).reshape(len(x), -1)
    if mean is None:
        mean = z.mean(axis=0)
    z -= mean
    norm = np.sqrt(np.einsum("ij,ij->i", z, z))
    require(np.all(np.isfinite(norm) & (norm > 0)), "ks819_norm")
    z /= norm[:, None]
    return mean, z


def _solve(x, y):
    mean, z = _normalize(x)
    gram = z @ z.T
    gram.flat[:: len(y) + 1] += 0.25 / np.where(y < 0, 2.0, 1.0)
    try:
        dual = np.linalg.solve(gram, y)
    except np.linalg.LinAlgError:
        raise Invalid("ks819_solve") from None
    require(np.isfinite(dual).all(), "ks819_solve")
    coef = z.T @ dual
    require(np.isfinite(coef).all(), "ks819_solve")
    return np.stack((mean, coef)).astype("<f8", copy=False).tobytes()


def _scores(params, x):
    mean, coef = np.frombuffer(params, dtype="<f8").reshape(2, -1)
    _, z = _normalize(x, mean)
    # Same per-row reduction in calibration and in a single score, including ties.
    z *= coef
    result = z.sum(axis=1)
    require(np.isfinite(result).all(), "ks819_score")
    return result


@dataclass(frozen=True, slots=True, repr=False)
class _Probe:
    _params: bytes
    cut: float
    loose: float

    def digest(self):
        return sha(self._params + struct.pack("<dd", self.cut, self.loose))

    def score(self, vector):
        width = len(self._params) // (2 * 6 * 8)
        _vectors(vector, (), (width,))
        return float(_scores(self._params, vector[None])[0])


def _partition(training):
    require(type(training) is list and len(training) == _N, "ks819_population")
    cells = []
    for row in training:
        require(type(row) is tuple and len(row) == 3, "ks819_row")
        e = row[0]
        require(
            type(e) is reference.dec.wla.Example
            and type(e.line) is reference.dec.wla.Sentence
            and type(e.voice) is type(e.line.group) is int
            and type(e.line.role) is type(e.profile) is str,
            "ks819_row",
        )
        cells.append((e.voice, e.line.group, e.profile, e.line.role))
    groups = reference._GROUPS
    expected = set(product(range(3), groups, ("near", "far"), reference._ROLES))
    require(len(expected) == _N and set(cells) == expected, "ks819_strata")
    voice = np.asarray([v for v, _, _, _ in cells])
    family = np.asarray([groups.index(g) % 3 for _, g, _, _ in cells])
    roles = np.asarray([r for _, _, _, r in cells])
    rows = np.arange(_N)
    splits = list(reference._folds(voice, family, rows))
    require(len(splits) == 9, "ks819_folds")
    records = []
    for (v, f), (train, test) in zip(product(range(3), repeat=2), splits, strict=True):
        require(
            train.dtype == test.dtype == np.intp
            and (len(train), len(test)) == (1296, 324)
            and np.array_equal(train, rows[(voice != v) & (family != f)])
            and np.array_equal(test, rows[(voice == v) & (family == f)]),
            "ks819_split",
        )
        records.append(
            dict(
                voice=v,
                family=f,
                train=len(train),
                test=len(test),
                indices_sha256=sha(encode([train.tolist(), test.tolist()])),
            )
        )
    return roles, splits, records, sha(encode([cells, records]))


def _cuts(oof, controls):
    require(
        oof.shape == controls.shape == (_N,)
        and np.isfinite(oof).all()
        and controls.sum() == 972,
        "ks819_coverage",
    )
    negatives = np.sort(oof[controls])
    return max(0.0, float(negatives[-1])), max(0.0, float(negatives[-10]))


def fit(training, x):
    """Calibrate on nine disjoint test folds, then refit on all training rows."""
    roles, splits, records, seal = _partition(training)
    _vectors(x, (_N,), _WIDTHS)
    controls = np.isin(roles, reference._NEGATIVE)
    y = np.where(controls, -1.0, 1.0)
    oof = np.full(_N, np.nan)
    folds = []
    for (train, test), record in zip(splits, records, strict=True):
        params = _solve(x[train], y[train])
        oof[test] = _scores(params, x[test])
        folds.append(dict(**record, model_sha256=sha(params)))
    cut, loose = _cuts(oof, controls)
    probe = _Probe(_solve(x, y), cut, loose)
    by_role = {}
    for role in reference._ROLES:
        values = oof[roles == role]
        by_role[role] = dict(
            n=len(values),
            strict=int((values > cut).sum()),
            loose=int((values > loose).sum()),
        )
    return probe, dict(
        n=len(training),
        width=x.shape[2],
        positives=int((~controls).sum()),
        controls=int(controls.sum()),
        cut=cut,
        loose=loose,
        folds=folds,
        by_role=by_role,
        partitions_sha256=seal,
        oof_sha256=sha(oof.astype("<f8", copy=False).tobytes()),
        model_sha256=probe.digest(),
    )
