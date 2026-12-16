"""VP3. CPU-only signal transform and exact banded DTW to all prototypes."""

import numpy as np

from experiment import require
from polarity_encoder import signal_digest

BINS = 40
BAND = 7
WIDTH = 32
WINDOW = np.hanning(400)
WEIGHTS = (
    2.0 - np.add.outer(np.arange(BINS), np.arange(BINS)) / (2 * BINS - 2)
) / WIDTH


def _filters():
    mel = 2595 * np.log10(1 + np.array([60, 7800]) / 700)
    edges = 700 * (10 ** (np.linspace(*mel, 34) / 2595) - 1)
    hz = np.fft.rfftfreq(512, 1 / 16000)[:, None]
    rising = (hz - edges[:-2]) / np.diff(edges)[:-1]
    falling = (edges[2:] - hz) / np.diff(edges)[1:]
    triangles = np.maximum(np.minimum(rising, falling), 0.0)
    dct = np.cos(np.pi / 32 * (np.arange(32)[:, None] + 0.5) * np.arange(16))
    dct[:, 0] /= np.sqrt(2)
    return triangles / triangles.sum(axis=0), dct / 4


MEL, DCT = _filters()


def _frames(signal):
    padded = np.pad(signal, 200)
    return np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]


def _pool(signal, weight):
    # Integrate fractional overlaps. Even a long quiet span consumes time.
    ends = np.cumsum(weight)
    starts = np.r_[0.0, ends[:-1]]
    boundaries = np.linspace(0, ends[-1], BINS + 1)[:, None]
    overlap = np.minimum(boundaries[1:], ends) - np.maximum(boundaries[:-1], starts)
    return np.maximum(overlap, 0) @ signal * (BINS / ends[-1])


def transform(pcm, pin):
    """Input is the entire verified PCM. No text, labels or reference boundaries."""
    require(signal_digest(pcm) == pin, "vp3_signal")
    x = pcm.astype(np.float64)
    rms = np.sqrt(np.mean(np.square(_frames(x)), axis=1))
    gain = np.minimum(1.0, 3 * rms / max(1e-4, np.quantile(rms, 0.95)))
    w = 0.05 + 0.95 * gain
    x[1:] -= 0.97 * x[:-1]
    power = np.abs(np.fft.rfft(_frames(x) * WINDOW, n=512)) ** 2
    mel = power @ MEL
    z = np.log(np.maximum(mel, max(1e-10, mel.max() * 1e-7))) @ DCT
    z -= np.average(z, axis=0, weights=w)
    z /= np.maximum(0.1, np.sqrt(np.average(z * z, axis=0, weights=w)))
    parts = _pool(np.clip(z, -4, 4) * gain[:, None], w)
    extended = np.pad(parts, ((1, 1), (0, 0)), mode="edge")
    result = np.column_stack((parts, (extended[2:] - extended[:-2]) / 2))
    require(
        result.shape == (BINS, WIDTH) and np.isfinite(result).all(), "vp3_transform"
    )
    return result


class Prototypes:
    """One DP column per training signal. Only two DTW rows stay resident."""

    def __init__(self, features):
        require(
            features.shape == (len(features), BINS, WIDTH)
            and len(features) > 0
            and features.dtype == np.float64
            and np.isfinite(features).all(),
            "vp3_prototypes",
        )
        self.data = np.ascontiguousarray(features.transpose(1, 0, 2))
        self.norm = np.einsum("ijk,ijk->ij", self.data, self.data)

    def distances(self, x):
        require(
            x.shape == (BINS, WIDTH) and x.dtype == np.float64 and np.isfinite(x).all(),
            "vp3_query",
        )
        previous = np.full((BINS + 1, self.data.shape[1]), np.inf)
        current = np.empty_like(previous)
        previous[0] = 0
        norm = np.einsum("ij,ij->i", x, x)
        for i in range(BINS):
            lo = max(0, i - BAND)
            hi = min(BINS, i + BAND + 1)
            cost = self.norm[lo:hi] + norm[i]
            cost -= 2 * np.einsum("ijk,k->ij", self.data[lo:hi], x[i])
            np.maximum(cost, 0, out=cost)
            cost *= WEIGHTS[i, lo:hi, None]
            current[lo] = np.inf
            if hi < BINS:
                current[hi + 1] = np.inf
            for j in range(lo, hi):
                dest = current[j + 1]
                np.minimum(current[j], previous[j + 1], out=dest)
                dest += 0.05
                np.minimum(dest, previous[j], out=dest)
                dest += cost[j - lo]
            previous, current = current, previous
        return np.round(previous[-1] / BINS, 8)
