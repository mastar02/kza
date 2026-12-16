"""Clip-local Silero activity for one optional private signal trial."""

from __future__ import annotations

import hashlib
import math
import os
import stat
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexa_ml.offline import reject_remote_source

_FRAME = 1280
_CHUNK = 512
_CONTEXT = 64
_MAX_SAMPLES = 7 * 16000
_MODEL_BYTES = 2_327_524
_MODEL_SHA = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
_Stop = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class Activity:
    frames: int
    voiced: int
    strong: int
    longest: int


def _check(stop: _Stop) -> None:
    if stop() is not False:
        raise InterruptedError


def _canonical(pcm: np.ndarray) -> bool:
    if (
        type(pcm) is not np.ndarray
        or pcm.dtype != np.float32
        or pcm.ndim != 1
        or not pcm.flags.c_contiguous
        or not _FRAME <= pcm.size <= _MAX_SAMPLES
        or not (-1 <= pcm.min() and pcm.max() < 1)
        or np.any(pcm.view(np.uint32) == 0x80000000)  # S16 has no negative zero.
    ):
        return False
    # Validate even the final partial frame. All S16 / 32768 values are exact.
    scratch = np.empty(_FRAME, np.float32)
    try:
        for start in range(0, pcm.size, _FRAME):
            block = pcm[start : start + _FRAME]
            part = scratch[: block.size]
            np.multiply(block, 32768, out=part)
            np.rint(part, out=part)
            np.divide(part, 32768, out=part)
            if not np.array_equal(part, block):
                return False
        return True
    finally:
        scratch.fill(0)


def _verified(root: Path) -> bytes:
    """No symlink traversal. Only the exact HF5-V export can reach ORT."""
    reject_remote_source(str(root))
    if root.anchor != "/" or ".." in root.parts:
        raise ValueError
    directory = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open("/", directory)
        stack.callback(os.close, parent)
        for part in (*root.parts[1:], "vad"):
            parent = os.open(part, directory, dir_fd=parent)
            stack.callback(os.close, parent)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open("silero_vad.onnx", flags, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != _MODEL_BYTES:
            raise ValueError
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(_MODEL_BYTES + 1)
    if len(data) != _MODEL_BYTES or hashlib.sha256(data).hexdigest() != _MODEL_SHA:
        raise ValueError
    return data


def _open(root: Path, stop: _Stop) -> tuple[Any, bool]:
    _check(stop)
    data = _verified(root)
    _check(stop)
    import onnxruntime as ort  # optional dependency, only on the private worker

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.enable_profiling = opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
    opts.log_severity_level = 4
    _check(stop)
    try:
        session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    finally:
        _check(stop)
    inputs = session.get_inputs()
    shapes = {node.name: node.shape for node in inputs}
    if (
        session.get_providers() != ["CPUExecutionProvider"]
        or len(inputs) != 3
        or shapes.keys() != {"input", "state", "sr"}
    ):
        raise ValueError
    shape = shapes["sr"]
    if shape != []:
        (size,) = shape
        if not (size is None or type(size) is str or (type(size) is int and size in (1, -1))):
            raise ValueError
    _check(stop)
    return session, not shape


def _step(session: Any, inputs: dict[str, np.ndarray], stop: _Stop) -> float:
    state = inputs["state"]
    outputs: Any = None
    _check(stop)
    try:
        try:
            outputs = session.run(["output", "stateN"], inputs)
        finally:
            _check(stop)
        if not isinstance(outputs, list | tuple):
            raise ValueError
        score, after = outputs
        if (
            type(score) is not np.ndarray
            or type(after) is not np.ndarray
            or not score.flags.writeable
            or not after.flags.writeable
            or score.dtype != np.float32
            or score.size != 1
            or not 0 <= score.item() <= 1
            or after.dtype != np.float32
            or after.size != state.size
            or not after.flags.c_contiguous
            or not np.isfinite(after).all()
        ):
            raise ValueError
        state[:] = after.reshape(state.shape)
        return float(score.item())
    finally:
        if isinstance(outputs, list | tuple):
            for value in outputs:
                if isinstance(value, np.ndarray) and value.flags.writeable:
                    value.fill(0)


def _measure(session: Any, scalar: bool, pcm: np.ndarray, stop: _Stop) -> Activity:
    audio = np.zeros((1, _CONTEXT + _CHUNK), np.float32)
    state = np.zeros((2, 1, 128), np.float32)
    rate = np.array(16000 if scalar else [16000], np.int64)
    inputs = {"input": audio, "state": state, "sr": rate}
    frames = pcm.size // _FRAME
    pos = voiced = strong = run = longest = 0
    try:
        for end in range(_FRAME, frames * _FRAME + 1, _FRAME):
            peak = 0.0
            # Carry the cursor across frames: 2 then 3 full windows. Never
            # pad or score the final 256 samples of an odd frame count.
            while pos + _CHUNK <= end:
                audio[0, _CONTEXT:] = pcm[pos : pos + _CHUNK]
                peak = max(peak, _step(session, inputs, stop))
                audio[0, :_CONTEXT] = audio[0, -_CONTEXT:]
                pos += _CHUNK
            if peak >= 0.5:
                voiced += 1
                # dsp::frame_rms uses all 1280 samples. The sum of squared
                # S16 units fits exactly in f64 regardless of reduction order.
                frame = pcm[end - _FRAME : end]
                energy = np.einsum("i,i->", frame, frame, dtype=np.float64)
                if np.float32(math.sqrt(float(energy) / _FRAME)) >= np.float32(0.006):
                    strong += 1
                    run += 1
                    longest = max(longest, run)
                    continue
            run = 0
        return Activity(frames, voiced, strong, longest)
    finally:
        audio.fill(0)
        state.fill(0)
        rate.fill(0)


class TrialVoice:
    """One serial review lane. Only the CPU session survives a measurement."""

    __slots__ = ("_root", "_scalar", "_session")

    def __init__(self, paths_models_dir: str | Path) -> None:
        self._root = paths_models_dir if isinstance(paths_models_dir, str | Path) else ""
        self._session: Any = None
        self._scalar = False

    def evaluate(self, pcm: np.ndarray, *, stop: _Stop) -> Activity | None:
        try:
            _check(stop)
            if not _canonical(pcm):
                return None
            if self._session is None:
                self._session, self._scalar = _open(Path(self._root), stop)
            _check(stop)
            result = _measure(self._session, self._scalar, pcm, stop)
            _check(stop)
            return result
        except Exception:  # No RPC diagnostics, paths, names or signal details escape.
            return None
