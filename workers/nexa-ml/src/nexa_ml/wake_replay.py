"""Offline openWakeWord replay for one private REVIEW clip. No persistent feature history."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic_ns
from typing import Any

import numpy as np

from nexa_ml.offline import reject_remote_source

RECIPE = "oww-p12-v1"
_FRAME = 1280
_LEAD = 30
_TAIL = 10
_SESSION_RETRY_NS = 60_000_000_000
_PINS = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
    "nexa.onnx": "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11",
    "probe-12.onnx": "9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184",
}
# RW18-B qualifies one exact manifest independently of the active model pins.
# Change only after repeating the parity and timing checks for the new exports.
_WARMUP_MANIFEST_SHA256 = "799104e74316b7db2d5ca9e10c377593edce834ec257648c40cf2ef58a30c414"
Stop = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class Peaks:
    primary_peak: float
    probe_peak: float
    primary_frame: int
    probe_frame: int
    recipe: str = RECIPE


@dataclass(frozen=True, slots=True)
class RatePeaks:
    """First maxima of the primary head on the 11/10 and 12/10 views.

    Each frame index starts at one after 33 or 36 emitted warm-up frames.
    Its unit is 1280 samples (80 ms) in that view, including any scored tail.
    Neither index is a frame number or a timestamp in the source clip.
    """

    peak_11: float
    frame_11: int
    peak_12: float
    frame_12: int


def _valid_peak(peak: float, frame: int, last: int) -> bool:
    return type(peak) is float and 0.0 <= peak <= 1.0 and type(frame) is int and 1 <= frame <= last


def valid_base(base: Peaks | None, samples: int) -> bool:
    # Scored source blocks include the tail, never the warm-up.
    frames = (samples + _FRAME - 1) // _FRAME + _TAIL
    return (
        type(base) is Peaks
        and type(base.recipe) is str
        and base.recipe == RECIPE
        and _valid_peak(base.primary_peak, base.primary_frame, frames)
        and _valid_peak(base.probe_peak, base.probe_frame, frames)
    )


def valid_rates(rates: RatePeaks | None, samples: int) -> bool:
    frames = (samples + _FRAME - 1) // _FRAME + _TAIL
    return (
        type(rates) is RatePeaks
        and _valid_peak(rates.peak_11, rates.frame_11, frames * 11 // 10)
        and _valid_peak(rates.peak_12, rates.frame_12, frames * 12 // 10)
    )


class _SessionFailure(Exception):
    """Only a RuntimeError constructing a session qualifies for one delayed retry."""


class _Stopped(Exception):
    """Cancellation is not a loader failure."""


def _check(stop: Stop) -> None:
    if stop():
        raise _Stopped


def _clip_shape(pcm: np.ndarray) -> bool:
    return (
        isinstance(pcm, np.ndarray)
        and pcm.ndim == 1
        and pcm.dtype == np.float32
        and 0 < pcm.size <= 12 * 16000
    )


def _count(samples: int, rate: int) -> int:
    # Pad in the source clock. WakeBank retains, but does not score, a final partial frame.
    return (_LEAD + (samples + _FRAME - 1) // _FRAME + _TAIL) * rate // 10


@contextmanager
def _rate_frames(pcm: np.ndarray, rate: int, stop: Stop) -> Iterator[np.ndarray]:
    """Complete, unquantized frames as emitted by audiod's wake_bank::View."""
    _check(stop)
    if type(rate) is not int or rate not in (11, 12) or not _clip_shape(pcm) or not np.isfinite(pcm).all():
        raise ValueError
    # Ten source frames yield exactly 'rate' frames. The ten-frame tail fits
    # the final group, even when the last sample lies on an exact boundary.
    width = 10 * _FRAME
    source = np.zeros(1 + width, np.float32)
    frames = np.zeros((_count(pcm.size, rate), _FRAME), np.float32)
    try:
        with np.errstate(over="raise", invalid="raise"):
            for offset in range(0, pcm.size + 1, width):
                _check(stop)
                block = pcm[offset : offset + width]
                source.fill(0)
                if offset:
                    source[0] = pcm[offset - 1]
                source[1 : 1 + block.size] = block
                first = _LEAD * rate // 10 + offset // width * rate
                out = frames[first : first + rate].reshape(_FRAME, rate)
                # One column per step in a group of ten samples. Preserve the
                # four f32 operations, including division after multiplication.
                for step in range(1, rate):
                    pos, rem = divmod(step * 10, rate)
                    left, right = source[pos:-1:10], source[pos + 1 :: 10]
                    dst = out[:, step - 1]
                    np.subtract(right, left, out=dst)
                    np.multiply(dst, np.float32(rem), out=dst)
                    np.divide(dst, np.float32(rate), out=dst)
                    np.add(left, dst, out=dst)
                out[:, -1] = source[10::10]
        source.fill(0)
        _check(stop)
        yield frames
    finally:
        source.fill(0)
        frames.fill(0)


def _warmup_qualified(pins: dict[str, str]) -> bool:
    manifest = json.dumps(pins, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(manifest).hexdigest() == _WARMUP_MANIFEST_SHA256


def _verified(path: Path, expected_sha256: str) -> bytes:
    """Reject links in every component. ORT receives the bytes that passed the pin."""
    reject_remote_source(str(path))
    if path.anchor != "/" or ".." in path.parts:
        raise ValueError
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    # The service may traverse ancestors without permission to list them.
    # Retain a no-follow directory handle at each step. Read only the final file.
    directory = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open("/", directory)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, directory, dir_fd=parent)
            os.close(parent)
            parent = child
        fd = os.open(path.name, flags, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 128 * 1024 * 1024:
            raise ValueError
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(info.st_size + 1)
    finally:
        os.close(fd)
    if len(data) != info.st_size or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError
    return data


@dataclass(frozen=True)
class _Head:
    session: Any
    name: str
    window: int

    @classmethod
    def open(cls, session: Any) -> _Head:
        (node,) = session.get_inputs()
        batch, window, width = node.shape
        if batch not in (1, -1) or width != 96:
            raise ValueError
        if type(window) is not int or not 1 <= window <= 120:
            raise ValueError
        return cls(session, node.name, window)

    def peak(self, vectors: np.ndarray, stop: Stop, *, lead: int = _LEAD) -> tuple[float, int]:
        best, frame = -1.0, 0
        for end in range(lead + 1, len(vectors) + 1):
            _check(stop)
            score = 0.0
            if end >= self.window:
                x = vectors[None, end - self.window : end]
                (value,) = self.session.run(None, {self.name: x})
                if value.dtype != np.float32 or value.size != 1:
                    raise ValueError
                score = float(value.item())
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError
            if score > best:
                best, frame = score, end - lead
        return best, frame


@dataclass(frozen=True)
class _Models:
    mel: Any
    embedding: Any
    primary: _Head
    probe: _Head
    _reuse_warmup: bool = False

    @classmethod
    def open(cls, root: Path, stop: Stop) -> _Models:
        # Use one snapshot for both verification and the optional shortcut.
        pins = _PINS.copy()
        blobs = {}
        for name, expected in pins.items():
            _check(stop)
            base = root.parent / "review-models" if name == "probe-12.onnx" else root / "wakeword"
            blobs[name] = _verified(base / name, expected)
        _check(stop)
        import onnxruntime as ort  # noqa: PLC0415 - optional, private model lane only

        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_profiling = opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
        opts.log_severity_level = 4

        def load(name: str) -> Any:
            _check(stop)
            data = blobs.pop(name)
            try:
                session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
            except RuntimeError:
                raise _SessionFailure from None
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise ValueError
            return session

        return cls(
            load("melspectrogram.onnx"),
            load("embedding_model.onnx"),
            _Head.open(load("nexa.onnx")),
            _Head.open(load("probe-12.onnx")),
            _reuse_warmup=_warmup_qualified(pins),
        )

    @contextmanager
    def _features(self, pcm: np.ndarray, stop: Stop, rate: int) -> Iterator[np.ndarray]:
        """Use the exact streaming windows and step boundaries of audiod."""
        _check(stop)
        count = _count(pcm.size, rate)
        with ExitStack() as cleanup:

            def scratch(x: np.ndarray) -> np.ndarray:
                if x.flags.writeable:
                    cleanup.callback(x.fill, 0)
                return x

            # A fresh history per clip, exactly as the native detector's reset.
            x = scratch(np.zeros(480 + count * _FRAME, dtype=np.float32))
            if rate == 10:
                start = 480 + _LEAD * _FRAME
                signal = x[start : start + pcm.size]
                np.clip(pcm, -1, 1, out=signal)
            else:
                signal = x[480:].reshape(count, _FRAME)
                with _rate_frames(pcm, rate, stop) as frames:
                    np.clip(frames, -1, 1, out=signal)
                del frames
            signal *= 32767
            np.trunc(signal, out=signal)
            # A single spectrogram for the full clip changes low-level peaks.
            # Match the streaming windows, including the initial all-ones history.
            history = scratch(np.ones((76, 32), np.float32))
            vectors = scratch(np.empty((count, 96), np.float32))
            lead = _LEAD * rate // 10 if self._reuse_warmup else 0
            for i in range(count):
                _check(stop)
                if 0 < i < lead:
                    # Only synthetic zero windows. Shifting leaves the previous
                    # eight transformed mel rows in place to append again.
                    history[:-8] = history[8:]
                else:
                    offset = i * _FRAME
                    frame = x[None, offset : offset + 480 + _FRAME]
                    (mel,) = self.mel.run(None, {"input": frame})
                    try:
                        if mel.dtype != np.float32 or mel.shape[-1] != 32 or mel.size != 8 * 32:
                            raise ValueError
                        if not np.isfinite(mel).all():
                            raise ValueError
                        history[:-8] = history[8:]
                        np.divide(mel.reshape(8, 32), 10, out=history[-8:])
                        history[-8:] += 2
                    finally:
                        if mel.flags.writeable:
                            mel.fill(0)
                _check(stop)
                if 10 <= i < lead:
                    # The tenth shift has replaced all 76 initial rows. Each
                    # subsequent zero window has the very same embedding input.
                    vectors[i] = vectors[i - 1]
                    continue
                (vector,) = self.embedding.run(None, {"input_1": history[None, ..., None]})
                try:
                    if vector.dtype != np.float32 or vector.size != 96 or not np.isfinite(vector).all():
                        raise ValueError
                    vectors[i] = vector.reshape(96)
                finally:
                    if vector.flags.writeable:
                        vector.fill(0)
            yield vectors

    def evaluate(self, pcm: np.ndarray, stop: Stop) -> Peaks:
        with self._features(pcm, stop, 10) as vectors:
            primary, pi = self.primary.peak(vectors, stop)
            probe, qi = self.probe.peak(vectors, stop)
            _check(stop)
            return Peaks(primary, probe, pi, qi)

    def rate_peak(self, pcm: np.ndarray, rate: int, stop: Stop) -> tuple[float, int]:
        with self._features(pcm, stop, rate) as vectors:
            return self.primary.peak(vectors, stop, lead=_LEAD * rate // 10)


class WakeReplay:
    """Lazy, lane-owned sessions. Missing or incompatible assets disable only this diagnostic."""

    def __init__(self, paths_models_dir: str | Path) -> None:
        self._root = Path(paths_models_dir)
        self._models: _Models | None = None
        self._unavailable = False
        self._retry_at_ns: int | None = None

    @property
    def warm(self) -> bool:
        """Check under the review permit. A signal trial must never initialize sessions."""
        return self._models is not None and not self._unavailable

    def evaluate(self, pcm: np.ndarray, *, stop: Stop = lambda: False) -> Peaks | None:
        """Return only the first maximum of each head. No transcript, VAD or action path."""
        if self._unavailable or not _clip_shape(pcm):
            return None
        try:
            _check(stop)
            if not np.isfinite(pcm).all():
                return None
            if self._models is None:
                if self._retry_at_ns is not None:
                    now = monotonic_ns()
                    if now < self._retry_at_ns:
                        return None
                try:
                    self._models = _Models.open(self._root, stop)
                except _Stopped:
                    if self._retry_at_ns is not None:
                        # Count the whole wait from cancellation, even on a slow load.
                        self._retry_at_ns = monotonic_ns() + _SESSION_RETRY_NS
                    raise
                self._retry_at_ns = None
            return self._models.evaluate(pcm, stop)
        except _SessionFailure:
            if self._retry_at_ns is None:
                self._retry_at_ns = monotonic_ns() + _SESSION_RETRY_NS
            else:
                self._unavailable = True
            return None
        except _Stopped:
            return None
        except Exception:  # noqa: BLE001 - optional, never propagate native errors or input details
            self._unavailable = self._models is None
            return None

    def evaluate_rate(self, pcm: np.ndarray, rate: int, *, stop: Stop) -> tuple[float, int] | None:
        """Continue a completed base replay under the same permit. Never load a model."""
        if self._models is None or self._unavailable or not _clip_shape(pcm):
            return None
        if type(rate) is not int or rate not in (11, 12):
            return None
        try:
            peak = self._models.rate_peak(pcm, rate, stop)
            _check(stop)
            return peak
        except Exception:  # noqa: BLE001 - omit an interrupted or failed optional view
            return None

    def evaluate_with_rates(
        self, pcm: np.ndarray, *, stop: Stop = lambda: False
    ) -> tuple[Peaks | None, RatePeaks | None]:
        """Lab opt-in. Pass one absolute deadline via stop for all three views.

        Cancellation during either optional replay preserves only the base.
        The synchronous caller must collect the result even when stop is set.
        """
        base = self.evaluate(pcm, stop=stop)
        if base is None:
            return None, None
        a = self.evaluate_rate(pcm, 11, stop=stop)
        if a is None:
            return base, None
        b = self.evaluate_rate(pcm, 12, stop=stop)
        return base, RatePeaks(*a, *b) if b is not None else None
