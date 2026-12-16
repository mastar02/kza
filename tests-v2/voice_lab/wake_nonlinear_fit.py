"""A causal head trained on complete synthetic sequences and matched names."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import wake_contrast_fit as fit
import wake_contrast_v2 as v2
from corpus import FRAME, HZ
from experiment import require

if TYPE_CHECKING:
    from numpy import ndarray

HIDDEN = 24
CONTEXT = 16
BINS = fit.STEPS - fit.WINDOW + 1
PAIRS = 16
OTHERS = 11
BATCH = 2 * PAIRS + OTHERS
TAU = 0.25
TAIL_WEIGHT = 0.25
PAIR_WEIGHT = 0.30
MARGIN = 1.0
DECAY = 1e-4
MIN_SCALE = 1e-6
CLIP = 6.0
DROPOUT = 0.15
EPOCHS = 32
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def recipe():
    return {
        **fit.recipe(),
        "calibration": v2.recipe()["calibration"],
        "control_padding_frames": [v2.LEAD, v2.TAIL],
        "model": {
            "layers": [fit.WIDTH, HIDDEN, fit.WINDOW * HIDDEN, CONTEXT, 1],
            "activations": ["tanh", "tanh", "sigmoid"],
            "channel_scale_floor": MIN_SCALE,
            "clip": CLIP,
            "dtype": "float64",
            "export": "float32",
        },
        "training": {
            "rng": "PCG64",
            "initialization": "glorot_uniform",
            "optimizer": "adam",
            "betas": [BETA1, BETA2],
            "epsilon": EPS,
            "epochs": EPOCHS,
            "steps": [learning_rate(i) for i in range(EPOCHS)],
            "inverted_locked_paired_dropout": DROPOUT,
            "pairs": PAIRS,
            "other_controls": OTHERS,
            "positive": "log_mean_exp_valid",
            "negative": "log_sum_exp_all",
            "temperature": TAU,
            "early_late_cost": TAIL_WEIGHT,
            "matched_cost": PAIR_WEIGHT,
            "matched_margin": MARGIN,
            "l2_half_squared": DECAY,
        },
    }


@dataclass(frozen=True)
class Head:
    center: ndarray
    scale: ndarray
    params: tuple[ndarray, ...]


def fingerprint(*arrays):
    import numpy as np

    result = hashlib.sha256()
    for array in arrays:
        result.update(np.ascontiguousarray(array, dtype="<f8"))
    return result.hexdigest()


def normalized(x, center, scale):
    import numpy as np

    z = np.array(x, dtype=np.float64, copy=True)
    z -= center
    z /= scale
    np.clip(z, -CLIP, CLIP, out=z)
    return z


def initialize(rng):
    import numpy as np

    params = []
    for inputs, outputs in (
        (fit.WIDTH, HIDDEN),
        (fit.WINDOW * HIDDEN, CONTEXT),
        (CONTEXT, 1),
    ):
        limit = math.sqrt(6 / (inputs + outputs))
        params.extend(
            (rng.uniform(-limit, limit, (inputs, outputs)), np.zeros(outputs))
        )
    return tuple(params)


def forward(z, params):
    """Reuse the pointwise projection without reading beyond a window's end."""
    import numpy as np

    w, b, v, c, out, bias = params
    n, steps, width = z.shape
    h = np.tanh(z.reshape(-1, width) @ w + b).reshape(n, steps, HIDDEN)
    sliding = np.lib.stride_tricks.sliding_window_view(h, fit.WINDOW, axis=1)
    contexts = np.ascontiguousarray(sliding.swapaxes(2, 3)).reshape(
        -1, fit.WINDOW * HIDDEN
    )
    y = np.tanh(contexts @ v + c)
    return (y @ out + bias).reshape(n, -1), (h, contexts, y)


def predict(vectors, head):
    import numpy as np

    parts = []
    for i in range(0, len(vectors), BATCH):
        x = normalized(vectors[i : i + BATCH], head.center, head.scale)
        parts.append(forward(x, head.params)[0])
    logits = np.concatenate(parts)
    require(np.isfinite(logits).all(), "nonfinite_score")
    return logits


def groups(tracks):
    """Partition a fold into complete pairs plus all remaining controls."""
    import numpy as np

    items = fit.inventory()
    pos, rival, other = {}, {}, []
    for i, row in enumerate(tracks):
        item = items[row.item]
        require(item.role == row.role, "training_label")
        if item.role in ("initial", "rival"):
            key = row.voice, item.pair, row.profile
            group = pos if item.role == "initial" else rival
            require(key not in group, "duplicate_pair")
            group[key] = i
        else:
            other.append(i)
    require(
        pos
        and pos.keys() == rival.keys()
        and len(pos) % PAIRS == 0
        and len(other) == len(pos) // PAIRS * OTHERS,
        "incomplete_pairs",
    )
    return np.array([(i, rival[k]) for k, i in pos.items()]), np.array(other)


def support(positives):
    """Onset bounds apply only to positive training examples, never inference."""
    import numpy as np

    valid = np.zeros((len(positives), BINS), dtype=bool)
    outside = np.zeros_like(valid)
    ends = np.arange(fit.WINDOW, fit.STEPS + 1)
    for i, row in enumerate(positives):
        require(row.role == "initial" and 0 < row.rate < 2, "invalid_anchor")
        valid[i, [k for k, yes, _ in fit.examples(row) if yes]] = True
        elapsed = (ends * FRAME - row.onset) / HZ
        outside[i] = (elapsed <= 0.16) | (elapsed >= 1.75 * row.rate)
    require(not (valid & outside).any() and outside.any(axis=1).all(), "bad_support")
    return valid, outside


def pooling(x, mask=None, lower=False):
    """Smooth upper or lower bound on the maximum, plus its exact derivative."""
    import numpy as np

    if mask is not None:
        require(mask.shape == x.shape and mask.any(axis=1).all(), "empty_support")
        x = np.where(mask, x, -np.inf)
    anchor = x.max(axis=1, keepdims=True)
    mass = np.exp((x - anchor) / TAU)
    total = mass.sum(axis=1, keepdims=True)
    score = anchor[:, 0] + TAU * np.log(total[:, 0])
    if lower:
        count = x.shape[1] if mask is None else mask.sum(axis=1)
        score -= TAU * np.log(count)
    return score, mass / total


def objective(scores, valid, outside):
    """One contribution per signal, independent of its number of easy frames."""
    import numpy as np

    def soft(x):
        return np.logaddexp(0, x)

    def sigmoid(x):
        return np.exp(-soft(-x))

    count = len(valid)
    require(
        0 < count <= len(scores) // 2 and np.isfinite(scores).all(), "invalid_batch"
    )
    pos, dp = pooling(scores[:count], valid, lower=True)
    tails, df = pooling(scores[:count], outside)
    neg, dn = pooling(scores[count:])
    diff = MARGIN + neg[:count] - pos
    loss = (
        soft(-pos) + TAIL_WEIGHT * soft(tails) + PAIR_WEIGHT * soft(diff)
    ).mean() + soft(neg).mean()
    rank = PAIR_WEIGHT * sigmoid(diff) / count
    grad = np.empty_like(scores)
    grad[:count] = (
        -dp * (sigmoid(-pos) / count + rank)[:, None]
        + df * (TAIL_WEIGHT * sigmoid(tails) / count)[:, None]
    )
    negative = sigmoid(neg) / len(neg)
    negative[:count] += rank
    grad[count:] = dn * negative[:, None]
    return float(loss), grad


def differentiate(z, valid, outside, params):
    import numpy as np

    w, _, v, _, out, _ = params
    scores, (h, contexts, y) = forward(z, params)
    loss, gradient = objective(scores, valid, outside)
    g = gradient.reshape(-1, 1)
    dy = (g @ out.T) * (1 - y * y)
    patches = (dy @ v.T).reshape(len(z), scores.shape[1], fit.WINDOW, HIDDEN)
    dh = np.zeros_like(h)
    for j in range(fit.WINDOW):
        dh[:, j : j + scores.shape[1]] += patches[:, :, j]
    dh = (dh * (1 - h * h)).reshape(-1, HIDDEN)
    grads = (
        z.reshape(-1, fit.WIDTH).T @ dh + DECAY * w,
        dh.sum(axis=0),
        contexts.T @ dy + DECAY * v,
        dy.sum(axis=0),
        y.T @ g + DECAY * out,
        g.sum(axis=0),
    )
    return loss + 0.5 * DECAY * sum(float((p * p).sum()) for p in params[::2]), grads


def learning_rate(epoch):
    return 0.0002 + 0.0009 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1)))


def batch_mask(rng):
    import numpy as np

    keep = rng.random((PAIRS + OTHERS, 1, fit.WIDTH)) >= DROPOUT
    return np.concatenate((keep[:PAIRS], keep)) / (1 - DROPOUT)


def estimate(vectors, tracks):
    """Reset the scaler, optimizer, random streams and hard examples on each fold."""
    import numpy as np

    require(len(vectors) == len(tracks), "misaligned_tracks")
    fit.windows(vectors)  # Validate dimensions and finite input without copying.
    pairs, other = groups(tracks)
    valid, outside = support([tracks[i] for i in pairs[:, 0]])
    center = vectors.mean(axis=(0, 1), dtype=np.float64)
    scale = np.maximum(vectors.std(axis=(0, 1), dtype=np.float64), MIN_SCALE)
    z = normalized(vectors, center, scale)
    rng = np.random.Generator(np.random.PCG64(fit.SEED))
    params = initialize(rng)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    updates, losses = 0, []
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(pairs)).reshape(-1, PAIRS)
        free = rng.permutation(other).reshape(-1, OTHERS)
        total = 0.0
        for ids, extra in zip(perm, free, strict=True):
            pos, rivals = pairs[ids].T
            batch = z[np.concatenate((pos, rivals, extra))]
            batch *= batch_mask(rng)
            loss, gradients = differentiate(batch, valid[ids], outside[ids], params)
            require(math.isfinite(loss), "nonfinite_loss")
            total += loss
            updates += 1
            for p, m, v, g in zip(params, first, second, gradients, strict=True):
                m *= BETA1
                m += (1 - BETA1) * g
                v *= BETA2
                v += (1 - BETA2) * g * g
                p -= (
                    learning_rate(epoch)
                    * (m / (1 - BETA1**updates))
                    / (np.sqrt(v / (1 - BETA2**updates)) + EPS)
                )
        losses.append(total / len(perm))
    require(all(np.isfinite(p).all() for p in params), "nonfinite_head")
    return Head(center, scale, params), {
        "training_tracks": len(tracks),
        "voices": sorted({row.voice for row in tracks}),
        "matched_pairs": len(pairs),
        "other_controls": len(other),
        "updates": updates,
        "epoch_losses": losses,
        "normalization_sha256": fingerprint(center, scale),
        "weights_sha256": fingerprint(*params),
    }


def calibrate(vectors, tracks):
    import numpy as np

    v2.check_tracks(tracks)
    require(len(vectors) == len(tracks), "misaligned_tracks")
    peaks = np.full(len(tracks), np.nan)
    models = {}
    for train, test in fit.folds(tracks):
        voice = tracks[test[0]].voice
        require(
            sorted(train + test) == list(range(len(tracks)))
            and all(tracks[i].voice != voice for i in train)
            and all(tracks[i].voice == voice for i in test)
            and voice not in models,
            "speaker_leakage",
        )
        head, models[voice] = estimate(vectors[train], [tracks[i] for i in train])
        peaks[test] = predict(vectors[test], head).max(axis=1)
        print("voz excluida", voice, "señales", len(test), flush=True)
    require(np.isfinite(peaks).all(), "incomplete_calibration")
    cut, report = v2.cutoff(tracks, peaks)
    for fold in report["folds"]:
        fold["fit"] = models[fold["held_out"]]
    head, report["final"] = estimate(vectors, tracks)
    shift = math.log(fit.GATE / (1 - fit.GATE)) - cut
    params = (*head.params[:-1], head.params[-1] + shift)
    report.update(
        intercept_shift=shift,
        calibration_tracks=len(peaks),
        held_out_peaks=peaks.tolist(),
        held_out_peaks_sha256=fingerprint(peaks),
        shifted_weights_sha256=fingerprint(*params),
    )
    return Head(head.center, head.scale, params), report
