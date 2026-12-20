"""Clip-local Spanish FastConformer RNN-T. Only the fixed offline review export."""

from __future__ import annotations

import math
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np

from nexa_ml.trial_voice import _check, _Stop

_BLANK = 1024
_STATES = (1, 1, 640)
_MAX_PER_FRAME = 10
_POVEY = (np.hanning(400) ** 0.85).astype(np.float32)


def _filters() -> np.ndarray:
    """Slaney scale, area normalized. 16 kHz, 512 FFT, 0..7600 Hz, 80 channels."""
    step = math.log(6.4) / 27
    grid = np.linspace(0, 15 + math.log(7.6) / step, 82)
    edges = np.where(grid < 15, grid * (200 / 3), 1000 * np.exp((grid - 15) * step)).astype(np.float32)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bins = np.arange(257, dtype=np.float32)[None, :] * 31.25
    triangles = np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid))
    return (np.maximum(0, triangles) * (2 / (hi - lo))).T.copy()


_FILTERS = _filters()
_POVEY.flags.writeable = _FILTERS.flags.writeable = False


def _own(stack: ExitStack, value: np.ndarray) -> np.ndarray:
    # Wipe arrays owned by this call, including results returned just as
    # cancellation arrived. No reference to this call belongs to the model.
    if type(value) is not np.ndarray or not value.flags.writeable:
        raise ValueError
    stack.callback(value.fill, 0)
    return value


def _frames(pcm: np.ndarray, lead: int, stack: ExitStack) -> np.ndarray:
    """Reflect about the two outer samples. Include a last half-hop, if present."""
    n = pcm.size + lead
    count = (n + 80) // 160
    signal = _own(stack, np.zeros((count - 1) * 160 + 400, np.float32))
    inside = signal[120 : 120 + n]
    inside[lead:] = pcm
    signal[:120] = inside[:120][::-1]
    right = signal[120 + n :]
    right[:] = inside[-right.size :][::-1]
    return np.lib.stride_tricks.sliding_window_view(signal, 400)[::160]


def _features(pcm: np.ndarray, lead: int, stop: _Stop, output: ExitStack) -> np.ndarray:
    """Povey window, per-frame preemphasis and population CMVN. No dither or VAD."""
    with ExitStack() as work:
        frames = _frames(pcm, lead, work)
        x = _own(work, np.empty(frames.shape, np.float32))
        x[:, 0] = frames[:, 0]
        x[:, 1:] = frames[:, :-1]
        x *= np.float32(0.97)
        np.subtract(frames, x, out=x)
        x *= _POVEY
        _check(stop)
        spectrum = _own(work, np.fft.rfft(x, n=512))
        power = _own(work, np.abs(spectrum))
        np.square(power, out=power)
        bands = _own(work, power @ _FILTERS)
        bands += np.float32(2**-24)
        np.log(bands, out=bands)
        _check(stop)
        mean = _own(work, bands.mean(axis=0))
        bands -= mean
        squared = _own(work, np.square(bands))
        scale = _own(work, squared.mean(axis=0))
        np.sqrt(scale, out=scale)
        scale += np.float32(1e-5)
        np.reciprocal(scale, out=scale)
        bands *= scale
        if bands.dtype != np.float32 or not np.isfinite(bands).all():
            raise ValueError
        return _own(output, bands.T[None].copy(order="C"))


def _outputs(session, feed, spec, stack, stop):
    _check(stop)
    values = session.run(None, feed)
    # Schedule cleanup before checking the count, shapes or deadline.
    for value in values:
        if type(value) is np.ndarray and value.flags.writeable:
            _own(stack, value)
    _check(stop)
    for value, (shape, dtype) in zip(values, spec, strict=True):
        if (
            type(value) is not np.ndarray
            or value.dtype != dtype
            or not value.flags.writeable
            or value.shape != shape
            or not np.isfinite(value).all()
        ):
            raise ValueError
    return values


def _encode(session, x, stop, stack):
    n = x.shape[-1]
    frames = (n + 7) // 8
    inputs = {"audio_signal": x, "length": np.array([n], dtype=np.int64)}
    encoded, length = _outputs(
        session, inputs, (((1, 512, frames), np.float32), ((1,), np.int64)), stack, stop
    )
    if length.item() != frames:
        raise ValueError
    return encoded


def _predict(session, token, state, stop, stack):
    # Only one recurrent state is live across joiner frames.
    with ExitStack() as call:
        target = _own(call, np.array([[token]], dtype=np.int32))
        inputs = {
            "targets": target,
            "target_length": np.ones(1, np.int32),
            "states.1": state[0],
            "onnx::LSTM_3": state[1],
        }
        spec = (((1, 640, 1), np.float32), ((1,), np.int32), (_STATES, np.float32), (_STATES, np.float32))
        pred, count, h, c = _outputs(session, inputs, spec, call, stop)
        if count.item() != 1:
            raise ValueError
        state[0][:] = h
        state[1][:] = c
        return _own(stack, pred.copy())


def _next(session, frame, pred, stop):
    with ExitStack() as call:
        # Give ORT an owned contiguous slice, not a strided view into the whole utterance.
        feed = {"encoder_outputs": _own(call, frame.copy(order="C")), "decoder_outputs": pred}
        (logits,) = _outputs(session, feed, (((1, 1, 1, _BLANK + 1), np.float32),), call, stop)
        return int(np.argmax(logits))


@dataclass(frozen=True, slots=True, repr=False)
class Network:
    encoder: Any
    decoder: Any
    joiner: Any
    words: tuple[str, ...]

    def decode(self, pcm: np.ndarray, lead: int, stop: _Stop) -> str:
        """No prompt, previous utterance, beam search, LM or speaker information."""
        _check(stop)
        with ExitStack() as stack:
            with ExitStack() as feature_space:
                x = _features(pcm, lead, stop, feature_space)
                encoded = _encode(self.encoder, x, stop, stack)
            frames = encoded.shape[2]
            labels = _own(stack, np.zeros(frames * _MAX_PER_FRAME, np.int32))
            state = tuple(_own(stack, np.zeros(_STATES, np.float32)) for _ in range(2))
            total = 0
            with ExitStack() as step:
                pred = _predict(self.decoder, _BLANK, state, stop, step)
                for t in range(frames):
                    for _ in range(_MAX_PER_FRAME):
                        token = _next(self.joiner, encoded[:, :, t : t + 1], pred, stop)
                        if token == _BLANK:
                            break
                        if token == 0:  # <unk> must not disappear into an otherwise literal formula.
                            raise ValueError
                        labels[total] = token
                        total += 1
                        step.close()
                        pred = _predict(self.decoder, token, state, stop, step)
                    else:
                        # A saturated frame must not be reported as a complete reading.
                        raise ValueError
            _check(stop)
            text = "".join(self.words[i] for i in labels[:total]).replace("▁", " ").strip()
        _check(stop)
        return text
