"""VP3. Train-only, group-held-out calibration of temporal distances."""

from dataclasses import dataclass
import hashlib

import numpy as np

from experiment import require
import polarity_fit as vp1

RANKS = (0, 2, 8)
LABELS = vp1.LABELS


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8")).hexdigest()


def descriptors(distances, labels):
    """Distances to k=1,3,9 for each class. Neither ties nor order choose a speaker."""
    require(
        distances.ndim == 2
        and distances.shape[1] == len(labels)
        and np.isfinite(distances).all()
        and (distances >= 0).all(),
        "vp3_distances",
    )
    selected = []
    for label in LABELS:
        block = distances[:, labels == label]
        require(block.shape[1] > max(RANKS), "vp3_few_prototypes")
        selected.append(np.partition(block, RANKS, axis=1)[:, RANKS])
    logs = np.log(np.stack(selected, axis=1) + 1e-6)
    center = logs.mean(axis=1, keepdims=True)
    return np.column_stack((center[:, 0], (logs - center).reshape(len(logs), -1)))


def _log_probs(x, coef):
    logits = np.column_stack((x @ coef.T, np.zeros(len(x))))
    logits -= logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def _newton(features, labels):
    # The last class has logit zero. A tiny block Hessian (26 x 26)
    # makes it possible to solve each convex problem directly in NumPy.
    x = np.column_stack((features, np.ones(len(features))))
    target = (labels[:, None] == np.asarray(LABELS)).astype(np.float64)
    penalty = np.diag([10.0] * features.shape[1] + [0.0])
    coef = np.zeros((2, x.shape[1]))

    def loss(b, logp):
        return -np.sum(logp * target) + 5 * np.sum(b[:, :-1] ** 2)

    for iteration in range(101):
        logp = _log_probs(x, coef)
        p = np.exp(logp[:, :2])
        gradient = (p - target[:, :2]).T @ x + coef @ penalty
        if np.max(np.abs(gradient)) <= 1e-6:
            return coef, iteration
        require(iteration < 100, "vp3_convergence")
        blocks = [
            [
                x.T @ (x * (p[:, i] * ((i == j) - p[:, j]))[:, None])
                + (penalty if i == j else 0)
                for j in range(2)
            ]
            for i in range(2)
        ]
        delta = np.linalg.solve(np.block(blocks), gradient.flatten()).reshape(
            coef.shape
        )
        previous = loss(coef, logp)
        slope = np.sum(delta * gradient)
        step = 1.0
        for _ in range(40):
            candidate = coef - step * delta
            if (
                loss(candidate, _log_probs(x, candidate))
                <= previous - 1e-4 * step * slope
            ):
                coef = candidate
                break
            step *= 0.5
        else:
            require(False, "vp3_search")
    raise RuntimeError("calibration did not converge")


@dataclass
class Calibrator:
    labels: np.ndarray
    mu: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    steps: int

    def predict(self, distances):
        desc = descriptors(distances, self.labels)
        z = np.clip((desc - self.mu) / self.std, -6, 6)
        x = np.column_stack((z, np.ones(len(z))))
        probs = np.exp(_log_probs(x, self.coef))
        require(
            np.isfinite(probs).all() and np.max(np.abs(probs.sum(1) - 1)) < 1e-10,
            "vp3_prediction",
        )
        return probs

    def evidence(self):
        return dict(
            train=len(self.labels),
            out_of_fold=2 * len(self.labels),
            iterations=self.steps,
            fit_sha256=digest(np.concatenate((self.mu, self.std, self.coef.ravel()))),
        )


def partitions(active, groups):
    """Nested splits within the active training set only."""
    for family, values in groups.items():
        local = values[active]
        for group in np.unique(local):
            held = local == group
            yield f"{family}_{group}", active[~held], active[held]


def calibrate(distances, labels, active, groups):
    rows, indices = [], []
    for _, train, held in partitions(active, groups):
        rows.append(descriptors(distances[np.ix_(held, train)], labels[train]))
        indices.extend(held)
    require(
        np.array_equal(np.sort(indices), np.sort(np.tile(active, 2)))
        and set(labels[active]) == set(LABELS),
        "vp3_calibration",
    )
    raw = np.vstack(rows)
    features, _, mu, std = vp1.scale(raw, raw[:1])
    coef, steps = _newton(features, labels[indices])
    return Calibrator(labels[active], mu, std, coef, steps)


def decisions(values):
    emitted = np.max(values[:, :2], axis=1) >= vp1.THRESHOLD
    rejected = values[:, 2] >= np.max(values[:, :2], axis=1)
    return dict(
        n=len(values),
        emitted=int(emitted.sum()),
        reject_winner=int(rejected.sum()),
        low_confidence=int((~emitted & ~rejected).sum()),
    )


def train(distances, metadata):
    labels, voices, templates = zip(*metadata, strict=True)
    groups = dict(
        voice=np.array(voices),
        destination=np.array(vp1.design(labels, voices, templates)),
    )
    labels = np.array(labels)
    active = np.arange(len(labels))
    require(
        distances.shape == (vp1.TRAIN, vp1.TRAIN)
        and np.array_equal(distances, distances.T)
        and np.all(np.diag(distances) == 0),
        "vp3_training_matrix",
    )
    cv = {}
    for name, members, held in partitions(active, groups):
        require(len(held) == vp1.TRAIN // 3, "vp3_fold")
        model = calibrate(distances, labels, members, groups)
        probs = model.predict(distances[np.ix_(held, members)])
        cv[name] = dict(
            **model.evidence(),
            matrix=vp1.matrix(labels[held], probs),
            decisions=decisions(probs),
            scores_sha256=digest(probs),
        )
    model = calibrate(distances, labels, active, groups)
    return model, dict(
        folds=cv, final=model.evidence(), training_distances_sha256=digest(distances)
    )
