"""WN4-A. One deterministic, training-only perturbation per global row."""

import numpy as np

from experiment import require
from polarity_corpus import HIGH, LOW

_SEED = 2026121704
_LIMIT = 31_129


def _signed(rng, low, high):
    magnitude = int(rng.integers(low, high + 1)) / 100
    return magnitude if rng.integers(0, 2) else -magnitude


def _wet(x, tilt, d1, c1, d2, c2):
    """Causal two-tap microphone response, then two independent reflections."""
    direct = (1 - tilt) * x
    direct[1:] += tilt * x[:-1]
    wet = direct.copy()
    wet[d1:] += c1 * direct[:-d1]
    wet[d2:] += c2 * direct[:-d2]
    return wet


def _noise(rng, samples):
    white = rng.integers(-32768, 32768, size=samples, dtype=np.int32)
    noise = np.convolve(white.astype(np.float64), (16, 12, 9, 7, 5, 4, 3, 2, 1))[
        :samples
    ]
    noise -= noise.mean()
    return noise


def _pack(mix):
    peak = np.abs(mix).max()
    require(np.isfinite(peak) and peak > 0, "wn4a_peak")
    if peak > _LIMIT:
        mix *= _LIMIT / peak
    np.rint(mix, out=mix)
    require(-_LIMIT <= mix.min() < mix.max() <= _LIMIT, "wn4a_output")
    return mix.astype("<i2").tobytes()


def apply(raw: bytes, index: int) -> bytes:
    """Transform unpadded mono S16LE. The caller excludes held groups first."""
    require(type(index) is int and 0 <= index < 3240, "wn4a_index")
    require(
        type(raw) is bytes and 2 * LOW <= len(raw) <= 2 * HIGH and len(raw) % 2 == 0,
        "wn4a_pcm",
    )
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    require(x.std() >= 8, "wn4a_signal")

    rng = np.random.Generator(np.random.PCG64([_SEED, index]))
    gain_db = int(rng.integers(-12, 4))
    tilt = _signed(rng, 4, 20)
    d1 = int(rng.integers(80, 321))
    c1 = _signed(rng, 8, 22)
    d2 = int(rng.integers(400, 961))
    c2 = _signed(rng, 4, 12)
    snr_db = int(rng.integers(12, 29))

    wet = _wet(x, tilt, d1, c1, d2, c2)
    noise = _noise(rng, len(x))
    level, floor = wet.std(), noise.std()
    require(level > 0 and floor > 0, "wn4a_energy")
    # Only augmentation sees whole-wave levels. The output retains sample 0,
    # original length and clock for subsequent causal feature extraction.
    noise *= level / floor * 10 ** (-snr_db / 20)
    wet += noise
    wet *= 10 ** (gain_db / 20)
    return _pack(wet)
