"""Optional private CPU measurement of four literal CTC masses. Never an action input."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexa_ml.literal_mass import VOCAB, WIDTH, Masses
from nexa_ml.literal_mass import masses as _masses
from nexa_ml.offline import reject_remote_source
from nexa_ml.trial_voice import _canonical, _check

_MIN = 5120
_MAX = 112000
_MODEL = (355_016_210, "1eb8a34dd7373b48b57c924db5c5a54c3bbf58f5cc8e9cf2631820e01e393244")
_TOKENS = (465, "f73651195659898d08dbeda085d13b249701b83a6731a96213597457cf6cf53f")
_Stop = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class LiteralReading:
    samples: int
    label: int
    band: int


def _reading(samples: int, masses: Masses) -> LiteralReading:
    if (
        type(samples) is not int
        or not _MIN <= samples <= _MAX
        or len(masses) != 4
        or not all(type(m) in (float, int) and 0 <= m <= 1 for m in masses)
        or math.fsum(masses) > 1 + 1e-10
    ):
        raise ValueError
    best = max(masses)
    i = masses.index(best)
    band = sum(best >= floor for floor in (0.0001, 0.01, 0.1))
    if band and best > 4 * math.fsum(masses[:i] + masses[i + 1 :]):
        return LiteralReading(samples, i + 1, band)
    return LiteralReading(samples, 0, 0)


def _verified(parent: int, name: str, pin: tuple[int, str], stop: _Stop) -> bytes:
    """Read one bounded regular file. Authenticate the exact buffer ORT will see."""
    _check(stop)
    size, expected = pin
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError
        with os.fdopen(fd, "rb", closefd=False) as stream:
            _check(stop)
            data = stream.read(size)
            _check(stop)
            if len(data) != size or stream.read(1):
                raise ValueError
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    chunk = 4 * 1024 * 1024
    with memoryview(data) as view:
        for start in range(0, size, chunk):
            _check(stop)
            digest.update(view[start : start + chunk])
    _check(stop)
    if digest.hexdigest() != expected:
        raise ValueError
    return data


def _open(root: Path, stop: _Stop) -> Any:
    reject_remote_source(str(root))
    if root.anchor != "/" or ".." in root.parts:
        raise ValueError
    directory = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as files:
        parent = os.open("/", directory)
        files.callback(os.close, parent)
        for part in root.parts[1:]:
            _check(stop)
            parent = os.open(part, directory, dir_fd=parent)
            files.callback(os.close, parent)
        vocab = json.loads(_verified(parent, "vocab.json", _TOKENS, stop))
        if vocab != VOCAB or not all(type(i) is int for i in vocab.values()):
            raise ValueError
        model = _verified(parent, "model_int8.onnx", _MODEL, stop)
    _check(stop)
    import onnxruntime as ort  # optional dependency, only on the private worker

    _check(stop)
    if ort.__version__ != "1.32.0":
        raise ValueError
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_profiling = opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
    opts.log_severity_level = 4
    for pool in ("intra", "inter"):
        opts.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    _check(stop)
    session = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    (input_node,) = session.get_inputs()
    (output_node,) = session.get_outputs()
    if (
        session.get_providers() != ["CPUExecutionProvider"]
        or input_node.name != "input_values"
        or len(input_node.shape) != 2
        or output_node.name != "logits"
        or len(output_node.shape) != 3
        or output_node.shape[-1] != WIDTH
        or input_node.type != "tensor(float)"
        or output_node.type != "tensor(float)"
    ):
        raise ValueError
    return session


def _measure(session: Any, x: np.ndarray, stop: _Stop) -> LiteralReading:
    # Exact WN6 f32 conditioning followed by f64 softmax and f32 posteriors.
    # The only input to the native call is private scratch, never the RPC buffer.
    mean, variance = x.mean(), x.var()
    x -= mean
    x /= np.sqrt(variance + np.float32(1e-7))
    steps = (len(x) - 400) // 320 + 1
    with ExitStack() as cleanup, np.errstate(under="ignore"):
        _check(stop)
        outputs = session.run(["logits"], {"input_values": x[None, :]})
        for a in outputs if isinstance(outputs, list | tuple) else (outputs,):
            if type(a) is np.ndarray and a.flags.writeable:
                cleanup.callback(a.fill, 0)
        _check(stop)
        if not isinstance(outputs, list | tuple):
            raise ValueError
        (logits,) = outputs
        if (
            type(logits) is not np.ndarray
            or logits.dtype != np.float32
            or logits.shape != (1, steps, WIDTH)
            or not np.isfinite(logits).all()
        ):
            raise ValueError
        probs = logits[0].astype(np.float64, order="C")
        cleanup.callback(probs.fill, 0)
        probs -= probs.max(axis=1, keepdims=True)
        np.exp(probs, out=probs)
        probs /= probs.sum(axis=1, keepdims=True)
        prob = probs.astype("<f4")
        cleanup.callback(prob.fill, 0)
        _check(stop)
        return _reading(len(x), _masses(prob, stop=stop))


class LiteralProbe:
    """Owned by the serial private review lane. Only the model can persist."""

    __slots__ = ("_root", "_session")

    def __init__(self, directory: str | Path) -> None:
        self._root = directory if isinstance(directory, str | Path) else ""
        self._session: Any = None

    def evaluate(self, pcm: np.ndarray, *, stop: _Stop) -> LiteralReading | None:
        try:
            _check(stop)
            if (
                type(pcm) is not np.ndarray
                or pcm.dtype != np.float32
                or pcm.ndim != 1
                or not _MIN <= pcm.size <= _MAX
            ):
                return None
            x = pcm.copy(order="C")
            try:
                if not _canonical(x):
                    return None
                _check(stop)
                if self._session is None:
                    # Session construction can finish after the deadline. Keep
                    # the validated model only, then check before using any PCM.
                    self._session = _open(Path(self._root), stop)
                _check(stop)
                result = _measure(self._session, x, stop)
            finally:
                x.fill(0)
            _check(stop)
            return result
        except Exception:  # An unavailable diagnostic must not leak inputs or native errors.
            return None
