"""Deterministic level and background mixtures; no labels or detector inputs."""

from __future__ import annotations

import hashlib
import math
import re
from itertools import accumulate
from typing import TYPE_CHECKING

import corpus
import signal_views
import wake_signal as wake
from experiment import require

if TYPE_CHECKING:
    import numpy as np

LEVELS = {"A": (-24, -48), "B": (-25, -40), "C": (-27, -35)}
GAINS = (-6, 0, 6)
PREFIX = 24 * corpus.FRAME
POLE = 0.82
NEAR_FULL = 0.99


def key(mix: str, db: int) -> str:
    return mix + (f"{db:+d}" if db else "0")


VIEWS = ("original", *(key(m, g) for m in LEVELS for g in GAINS))


def order(index: int) -> tuple[str, ...]:
    require(type(index) is int and index >= 0, "invalid_order")
    offset = index % len(VIEWS)
    return VIEWS[offset:] + VIEWS[:offset]


def background(wav_sha256: str, size: int) -> np.ndarray:
    """One zero-state, unit-innovation AR(1) process per verified WAV digest."""
    import numpy as np

    require(
        re.fullmatch("[0-9a-f]{64}", wav_sha256) and type(size) is int and size > 0,
        "bad_noise_input",
    )
    rng = np.random.Generator(np.random.PCG64(int(wav_sha256, 16)))
    white = rng.standard_normal(size).tolist()
    return np.fromiter(
        accumulate(white, lambda y, x: x + POLE * y), dtype=np.float64, count=size
    )


def rms(x: np.ndarray) -> float:
    import numpy as np

    y = np.asarray(x, dtype=np.float64)
    return math.sqrt(float(np.mean(y * y)))


def amplitude(prefix: np.ndarray, noise: np.ndarray, target: float) -> float:
    """Solve E[(prefix + k*noise)^2] = target^2 without cancellation near k=0."""
    import numpy as np

    x, y = np.asarray(prefix, np.float64), np.asarray(noise, np.float64)
    require(
        x.ndim == 1
        and x.size
        and x.shape == y.shape
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and math.isfinite(target)
        and target > 0,
        "invalid_prefix",
    )
    c = float(np.mean(x * x)) - target * target
    if c >= 0:
        return 0.0
    a, b = float(np.mean(y * y)), float(np.mean(x * y))
    require(a > 0, "empty_background")
    root = math.sqrt(b * b - a * c)
    return -c / (root + b) if b >= 0 else (root - b) / a


def _hash(x: np.ndarray, fmt: str) -> str:
    return hashlib.sha256(x.astype(fmt, copy=False).tobytes()).hexdigest()


def mixtures(pcm: np.ndarray, onset: int, end: int, sha256: str) -> tuple[dict, dict]:
    """Scale each whole source once. The annotation supplies a measuring region only."""
    import numpy as np

    require(
        pcm.shape == (wake.SAMPLES,)
        and type(onset) is type(end) is int
        and PREFIX <= onset < min(end, wake.SAMPLES),
        "invalid_region",
    )
    signal_views.pcm_units(pcm)
    source = pcm.astype(np.float64)
    region = rms(source[onset:end])
    require(region > 0, "silent_region")
    noise = background(sha256, len(source))
    signals, levels = {}, {}
    for mix, (voice_db, background_db) in LEVELS.items():
        target, floor = 10 ** (voice_db / 20), 10 ** (background_db / 20)
        factor = target / region
        base = source * factor
        before = rms(base[:PREFIX])
        k = amplitude(base[:PREFIX], noise[:PREFIX], floor)
        value = base + k * noise
        after = rms(value[:PREFIX])
        require(
            math.isclose(after, max(floor, before), rel_tol=1e-12),
            "incorrect_background",
        )
        value.flags.writeable = False
        signals[mix] = value
        levels[mix] = dict(
            source_gain=factor,
            source_rms=rms(base[onset:end]),
            prefix_before=before,
            prefix_after=after,
            exceeded=before > floor,
            added_amplitude=k,
            mix_f64le_sha256=_hash(value, "<f8"),
        )
    return signals, dict(
        onset=onset,
        end=end,
        end_outside=end > wake.SAMPLES,
        original_rms=region,
        original_prefix=rms(source[:PREFIX]),
        noise_f64le_sha256=_hash(noise, "<f8"),
        levels=levels,
    )


def view(pcm: np.ndarray, mixes: dict, name: str) -> tuple[np.ndarray, dict]:
    """Deliver F32 directly. Mirror the worker's sole truncation for audit only."""
    import numpy as np

    require(name in VIEWS, "unknown_view")
    if name == "original":
        samples, db, mix_hash = pcm.copy(), 0, None
    else:
        mix, db = name[0], int(name[1:])
        value = mixes[mix]
        require(value.shape == pcm.shape and value.dtype == np.float64, "wrong_mix")
        samples = (value * (10 ** (db / 20))).astype(np.float32)
        mix_hash = _hash(value, "<f8")
    require(
        samples.shape == (wake.SAMPLES,)
        and samples.dtype == np.float32
        and np.isfinite(samples).all(),
        "bad_wave",
    )
    scale = np.abs(samples)
    # WakeReplay clips to [-1,1], multiplies by 32767 and truncates. Never
    # divide this diagnostic copy back to F32 or feed it through a second pass.
    effective = np.trunc(np.clip(samples, -1, 1) * np.float32(32767))
    return samples, dict(
        gain_db=db,
        mix_f64le_sha256=mix_hash,
        f32le_sha256=_hash(samples, "<f4"),
        effective_s16le_sha256=_hash(effective, "<i2"),
        saturated=int(np.count_nonzero(scale >= 1)),
        over_range=int(np.count_nonzero(scale > 1)),
        near_full=int(np.count_nonzero(scale >= NEAR_FULL)),
        peak=float(scale.max()),
        prefix_rms=rms(samples[:PREFIX]),
    )
