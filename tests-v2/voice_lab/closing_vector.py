"""WK300-V. Causal OWW features at the first synthetic closing frame."""

import numpy as np

from experiment import require
import wake_complete_window as wn5

_FRAME_BYTES = 2 * wn5.FRAME


def vector(stream, raw: bytes, close: int | None) -> np.ndarray | None:
    """Read the complete S16LE prefix through frame close (one-based), without padding."""
    require(
        type(raw) is bytes and raw and len(raw) % _FRAME_BYTES == 0,
        "wk300v_pcm",
    )
    if close is None:
        return None
    require(
        type(close) is int and 1 <= close <= len(raw) // _FRAME_BYTES,
        "wk300v_close",
    )
    if close < 12:
        return None

    # Run from frame one even if only the last 48 embeddings will be pooled.
    pcm = np.frombuffer(raw[: close * _FRAME_BYTES], dtype="<i2").astype(np.float32)
    pcm /= np.float32(32768)
    history = stream(pcm)
    require(
        type(history) is np.ndarray
        and history.shape == (close, 96)
        and history.dtype == np.float32
        and np.isfinite(history).all(),
        "wk300v_history",
    )
    bands = np.array_split(history[-48:], 4)
    return np.concatenate([band.mean(axis=0, dtype=np.float64) for band in bands])


def training(stream, session, raw: bytes) -> tuple[int | None, np.ndarray | None]:
    """Use WN5-E's first close even if its later guard rejects the clip.

    Only WN5-E scans the guard. Its decision, clip and later samples are
    irrelevant to the vector. Return (None, None) when no close was observed.
    A close before frame 12 still returns (close, None), with close one-based
    as in BA1. An absent trace or missing close field is invalid.
    """
    result = wn5.window(session, raw, fit=True)
    require(type(result) is tuple and len(result) == 2, "wk300v_trace")
    trace, _ = result
    require(type(trace) is dict and "close" in trace, "wk300v_trace")
    index = trace["close"]
    if index is None:
        return None, None
    # In fit mode WN5-E rounds up to a frame, then appends EXTRA zero frames.
    frames = (len(raw) + _FRAME_BYTES - 1) // _FRAME_BYTES + wn5.EXTRA
    require(type(index) is int and 0 <= index < frames, "wk300v_close")
    close = index + 1
    stop = close * _FRAME_BYTES
    prefix = raw[:stop].ljust(stop, b"\0")
    return close, vector(stream, prefix, close)
