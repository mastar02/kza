"""AC8. Offline single-channel WPE for one authenticated synthetic publication.

The caller starts NumPy with one BLAS thread. No filter state crosses clips.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import activity_pcm
from experiment import Invalid, require

WINDOW = 512
HOP = 128
DELAY = 4
TAPS = 8
WARM = DELAY + TAPS - 1


def _predict(bins: np.ndarray) -> np.ndarray:
    """Estimate the direct spectrum. Rows are independent frequencies."""
    # At frame 11 the design contains original frames 7, 6, ..., 0.
    # Only the weights change between fits, never the design or target.
    history = sliding_window_view(bins[:, :-DELAY], TAPS, axis=1)
    design = np.ascontiguousarray(history[:, :, ::-1])
    target = bins[:, WARM:, None]
    floor = np.maximum(1e-8, 0.01 * (np.abs(bins) ** 2).mean(axis=1, keepdims=True))
    diagonal = np.arange(TAPS)
    estimate = bins.copy()
    for _ in range(2):
        power = np.pad(np.abs(estimate) ** 2, ((0, 0), (1, 1)), mode="edge")
        smooth = (power[:, :-2] + power[:, 1:-1] + power[:, 2:]) / 3
        weights = 1.0 / np.maximum(smooth[:, WARM:], floor)
        # Complex weighted least squares, Xᴴ W X and Xᴴ W y.
        adjoint = design.conj().swapaxes(1, 2)
        adjoint *= weights[:, None, :]
        normal = adjoint @ design
        load = 1e-3 * normal.trace(axis1=1, axis2=2).real / TAPS + 1e-8
        normal[:, diagonal, diagonal] += load[:, None]
        coefficients = np.linalg.solve(normal, adjoint @ target)
        estimate[:, WARM:] = (target - design @ coefficients)[:, :, 0]
        require(np.isfinite(estimate).all(), "ac8_late_fit")
    return estimate


def _wpe(pcm: np.ndarray) -> np.ndarray:
    window = np.sin(np.pi * (np.arange(WINDOW) + 0.5) / WINDOW)
    frames = sliding_window_view(np.pad(pcm, WINDOW), WINDOW)[::HOP]
    spectrum = np.fft.rfft(frames * window).T.copy()
    require(np.isfinite(spectrum).all(), "ac8_late_fft")
    # Bound the temporary complex design matrices even at 74 frames.
    for start in range(0, spectrum.shape[0], 32):
        chunk = spectrum[start : start + 32]
        chunk[:] = _predict(chunk)

    synthesis = np.fft.irfft(spectrum.T, n=WINDOW) * window
    require(np.isfinite(synthesis).all(), "ac8_late_ifft")
    # Each retained sample has all four overlaps. The sum of squared
    # weights therefore repeats every hop across the entire retained crop.
    overlap = WINDOW // HOP
    blocks = synthesis.reshape(len(frames), overlap, HOP)
    samples = np.zeros((len(frames) + overlap - 1, HOP), dtype=np.float64)
    for offset in range(overlap):
        samples[offset : offset + len(frames)] += blocks[:, offset]
    norm = (window**2).reshape(overlap, HOP).sum(axis=0)
    return (samples[overlap:-overlap] / norm).ravel()


def _quantize(y: np.ndarray) -> tuple[np.ndarray, int]:
    rounded = np.rint(y * 32768)
    require(np.isfinite(rounded).all(), "ac8_late_pcm")
    limited = int(np.count_nonzero((rounded < -32768) | (rounded > 32767)))
    # A signed integer round trip canonicalizes -0.0 as well.
    pcm16 = np.clip(rounded, -32768, 32767).astype("<i2")
    scaled = pcm16.astype("<f4") / np.float32(32768)
    return np.frombuffer(scaled.tobytes(), dtype="<f4"), limited


def render(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Return immutable normalized PCM16 and the count clipped after rounding."""
    units = activity_pcm._units(x, publication=True)
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise", under="ignore"):
            estimate = _wpe(units / 32768)
            require(estimate.shape == x.shape, "ac8_late_length")
            return _quantize(estimate)
    except (np.linalg.LinAlgError, FloatingPointError):
        raise Invalid("ac8_late_fit") from None
