"""WN4. Closed acoustic window. Inputs are verified synthetic S16LE only."""

from pathlib import Path

import numpy as np

from experiment import digest, require
import mel_causal as mel
import peer_voice as hf
import wake_sequence_model as base

CROSS = np.float32(0.35)
BEFORE, AFTER = 3, 15
FRAME, BLOCK, CONTEXT = hf.FRAME, hf.BLOCK, hf.CONTEXT
FRAMES = BEFORE + 1 + AFTER
SHAPE = (4 * FRAMES, mel.BANDS)
ORT = "1.24.3"
MAX_FRAMES = 1024
assert (FRAME, BLOCK, CONTEXT, hf.HZ, SHAPE) == (1280, 512, 64, 16000, (76, 24))


def engine(root: Path):
    path = root / "assets/models/vad/silero_vad.onnx"
    require(digest(path) == hf.VAD, "wn4_silero")
    session, version = hf._engine(path)
    require(version == ORT, "wn4_ort")
    return session


def _first(session, pcm):
    """Like HF5-C. One cold state per wave. Stop on the first crossing."""
    rate = np.array(hf.HZ, np.int64)
    state = np.zeros((2, 1, 128), np.float32)
    feed = np.zeros((1, CONTEXT + BLOCK), np.float32)
    for end in range(BLOCK, len(pcm) + 1, BLOCK):
        feed[0, CONTEXT:] = pcm[end - BLOCK : end] / np.float32(32768)
        score, state = session.run(
            ["output", "stateN"], dict(input=feed, state=state, sr=rate)
        )
        require(
            isinstance(score, np.ndarray)
            and isinstance(state, np.ndarray)
            and score.shape == (1, 1)
            and state.shape == (2, 1, 128)
            and score.dtype == state.dtype == np.float32
            and np.isfinite(state).all()
            and 0 <= score.item() <= 1,
            "wn4_vad",
        )
        if score[0, 0] >= CROSS:
            return (end - 1) // FRAME
        feed[0, :CONTEXT] = feed[0, -CONTEXT:]
    return None


def window(session, raw: bytes, *, internal=False):
    """Return (f, closed window) or (f, None) if the pulse cannot fire."""
    require(
        type(raw) is bytes
        and 0 < len(raw) <= MAX_FRAMES * FRAME * 2
        and len(raw) % 2 == 0
        and type(internal) is bool
        and (internal or not len(raw) % (2 * FRAME)),
        "wn4_pcm",
    )
    pcm = np.frombuffer(raw, dtype="<i2")
    if internal:
        pcm = np.pad(pcm, (0, -len(pcm) % FRAME))
    first = _first(session, pcm)
    if first is None or first + AFTER >= len(pcm) // FRAME:
        return first, None
    right = (first + AFTER + 1) * FRAME
    left = max(0, first - BEFORE) * FRAME
    # Independent allocation, no suffix or file metadata behind a view.
    out = np.zeros(FRAMES * FRAME, dtype=np.float32)
    out[-(right - left) :] = pcm[left:right] / np.float32(32768)
    return first, out


def features(pcm, *, check=False):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.float32
        and pcm.shape == (FRAMES * FRAME,)
        and type(check) is bool,
        "wn4_closed",
    )
    whole = base.features(pcm)
    require(whole.shape == SHAPE and np.isfinite(whole).all(), "wn4_features")
    if check:
        stream = mel._Front()
        xs = [stream.consume(block[None, :]) for block in pcm.reshape(-1, FRAME)]
        require(
            np.array_equal(np.asarray(xs).reshape(SHAPE), whole),
            "wn4_incremental",
        )
    return whole
