"""HF19. In-memory Silero observer for the ten fixed histories of one HF5 window."""

import numpy as np

from experiment import Invalid, require

_FRAME = 1280
_BLOCK = 512
_CONTEXT = 64
_N = 25 * _FRAME
_SIZE = 184

# Source index and number of samples immediately before the target. Only
# phase uses synthetic zeros. Both zero histories consume the real HF5 anchor.
_HISTORY = {
    "cold": (None, 0),
    "phase": (None, 256),
    "zero24": (180, 24 * _FRAME),
    "zero25": (180, _N),
    "white24": (144, 24 * _FRAME),
    "white25": (144, _N),
    "main24": (0, 24 * _FRAME),
    "main25": (0, _N),
    "edge24": (1, 24 * _FRAME),
    "edge25": (1, _N),
}
ARMS = tuple(_HISTORY)


def _pcm(window):
    require(
        type(window) is np.ndarray
        and window.dtype == np.dtype("<i2")
        and window.shape == (_N,),
        "hf19_s16",
    )
    return window


def _step(session, chunk, state, rate):
    try:
        pair = session.run(
            ["output", "stateN"], dict(input=chunk, state=state, sr=rate)
        )
    except Exception:
        raise Invalid("hf19_inference") from None
    require(type(pair) in (tuple, list) and len(pair) == 2, "hf19_outputs")
    score, state = pair
    require(
        type(score) is np.ndarray
        and type(state) is np.ndarray
        and score.shape == (1, 1)
        and state.shape == (2, 1, 128)
        and score.dtype == state.dtype == np.float32
        and 0 <= score.item() <= 1
        and np.isfinite(state).all(),
        "hf19_vad",
    )
    return score.item(), state


def peaks(session, windows: tuple[np.ndarray, ...], index: int, arm: str) -> np.ndarray:
    """Reset for this arm. Attribute a complete block only to its final sample."""
    require(
        type(windows) is tuple
        and len(windows) == _SIZE
        and type(index) is int
        and 0 <= index < _SIZE
        and type(arm) is str
        and arm in ARMS,
        "hf19_case",
    )
    target = _pcm(windows[index])
    source, prior = _HISTORY[arm]
    prefix = (
        np.zeros(prior, "<i2") if source is None else _pcm(windows[source])[-prior:]
    )
    # The initial context is not part of the stream. Consecutive input views
    # overlap by 64 samples, including across a half-block at the boundary.
    audio = np.concatenate((np.zeros(_CONTEXT, "<i2"), prefix, target)).astype(
        np.float32
    )
    audio /= np.float32(32768)
    rate = np.array(16000, np.int64)
    state = np.zeros((2, 1, 128), np.float32)
    values = np.zeros(25, "<f4")
    for end in range(_BLOCK, prior + _N + 1, _BLOCK):
        chunk = audio[None, end - _BLOCK : end + _CONTEXT]
        score, state = _step(session, chunk, state, rate)
        if end > prior:
            frame = (end - prior - 1) // _FRAME
            values[frame] = max(values[frame], score)
    return values
