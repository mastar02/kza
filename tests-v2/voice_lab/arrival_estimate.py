"""PR8. Blind, whole-signal GCC-PHAT for four synthetic channels at 16 kHz."""

from itertools import combinations

import numpy as np

_CHANNELS = range(4)
_PAIRS = tuple(combinations(_CHANNELS, 2))
_RADIUS = 800


def _peak(scores: np.ndarray) -> int | None:
    """Signed lag on the closed search interval, or no reliable pair."""
    p = int(scores.argmax())
    best = scores[p]
    if (
        p == 0
        or p == len(scores) - 1
        or best <= 0.05
        or np.count_nonzero(scores == best) != 1
    ):
        return None
    outside = np.abs(np.arange(len(scores)) - p) > 8
    if best < 2 * scores[outside].max():
        return None
    return p - _RADIUS


def _lag(x: np.ndarray, y: np.ndarray, band: slice, size: int) -> int | None:
    cross = x.conj() * y
    magnitude = np.abs(cross)
    phat = np.zeros(size // 2 + 1, dtype=np.complex128)
    np.divide(cross, magnitude, out=phat[band], where=magnitude > 1e-12)
    signal = np.fft.irfft(phat, n=size)
    return _peak(np.concatenate((signal[-_RADIUS:], signal[: _RADIUS + 1])))


def _decision(pairs: list[int | None]) -> dict:
    result = dict(winner=None, reason="weak_pair", pairs=pairs, residual=None)
    if None in pairs:
        return result
    lag = dict(zip(_PAIRS, pairs, strict=True))
    lag.update({(j, i): -lag[i, j] for i, j in _PAIRS})
    residual = max(
        abs(lag[i, j] + lag[j, k] - lag[i, k]) for i, j, k in combinations(_CHANNELS, 3)
    )
    result.update(residual=residual, reason="inconsistent")
    if residual > 8:
        return result
    # Two winners are impossible: lag[i,j] and lag[j,i] have opposite signs.
    for i in _CHANNELS:
        if all(lag[i, j] >= 64 for j in _CHANNELS if j != i):
            result.update(winner=i, reason="winner")
            return result
    result.update(reason="no_lead")
    return result


def estimate(channels: tuple[np.ndarray, ...]) -> dict:
    """Pairs are ordered (01,02,03,12,13,23). Positive means j arrived later."""
    if (
        type(channels) is not tuple
        or len(channels) != 4
        or not all(
            type(x) is np.ndarray
            and x.dtype == np.float32
            and x.ndim == 1
            and x.flags.c_contiguous
            and 1601 <= x.size <= 600_000
            and x.size == channels[0].size
            and np.isfinite(x).all()
            for x in channels
        )
    ):
        raise ValueError("channels")

    size = 1 << (2 * channels[0].size - 1).bit_length()
    # Bin k represents k*16000/size Hz. Keep both frequency endpoints.
    band = slice((200 * size + 15999) // 16000, (5000 * size) // 16000 + 1)
    spectra = tuple(
        np.fft.rfft(x.astype(np.float64), n=size)[band].copy() for x in channels
    )
    pairs = []
    for i, j in _PAIRS:
        # Reversing a pair reverses its correlation. Fix the numerical
        # orientation by signal content to avoid FFT rounding breaking this
        # symmetry near a tie. Equal inputs can only yield zero or abstention.
        first = int((channels[i] != channels[j]).argmax())
        reverse = channels[i][first] > channels[j][first]
        a, b = (j, i) if reverse else (i, j)
        lag = _lag(spectra[a], spectra[b], band, size)
        pairs.append(-lag if reverse and lag is not None else lag)
    return _decision(pairs)
