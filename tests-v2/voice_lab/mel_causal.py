"""LM1. NumPy-only causal inference on synthetic mono S16/32768 signals."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from experiment import Invalid, require

HZ, FRAME = 16000, 1280
LENGTH, HOP, FFT = 400, 160, 512
BANDS, LOW, HIGH = 24, 80, 7600
FLOOR, ALPHA, TIME = 1e-7, 0.8, 0.6
RHO = math.exp(-HOP / (HZ * TIME))
WINDOW, WIDTH, HIDDEN, CONTEXT = 12, 96, 24, 16
GATE = float(np.float32(0.90))
CLIP, MIN_SCALE = 6.0, 1e-6
SCHEMA = "nexa-mel-causal-v1"
_SHAPES = (
    (WIDTH,),
    (WIDTH,),
    (WIDTH, HIDDEN),
    (HIDDEN,),
    (WINDOW * HIDDEN, CONTEXT),
    (CONTEXT,),
    (CONTEXT, 1),
    (1,),
)


def _frontend_recipe():
    return {
        "hz": HZ,
        "samples": FRAME,
        "format": "mono_s16_div_32768_f32",
        "window": "right_aligned_mean_removed_periodic_hann",
        "length": LENGTH,
        "hop": HOP,
        "fft": FFT,
        "spectrum": "power_by_window_energy",
        "bands": BANDS,
        "mel": "htk_triangle_hz_sum_one",
        "hz_limits": [LOW, HIGH],
        "level": "log1p_power_over_prior_ema",
        "time_s": TIME,
        "floor": FLOOR,
        "alpha": ALPHA,
        "pool": "mean_consecutive_pairs",
        "output": "f32",
        "constant_context_veto": WINDOW,
    }


def _abi():
    spec = [
        SCHEMA,
        _frontend_recipe(),
        _SHAPES,
        GATE,
        MIN_SCALE,
        CLIP,
        "tanh_tanh_sigmoid",
    ]
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).digest()


_HEADER = b"KZA-LM1-f64le\0" + _abi()
_SIZE = len(_HEADER) + 8 * sum(math.prod(shape) for shape in _SHAPES)


@dataclass(frozen=True, slots=True)
class _Model:
    raw: bytes = field(repr=False)
    arrays: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        require(
            type(self.raw) is bytes
            and len(self.raw) == _SIZE
            and self.raw.startswith(_HEADER),
            "mel_model_format",
        )
        offset, arrays = len(_HEADER), []
        for shape in _SHAPES:
            a = np.frombuffer(
                self.raw, dtype="<f8", count=math.prod(shape), offset=offset
            )
            require(np.isfinite(a).all() and np.max(np.abs(a)) <= 1e6, "mel_parameter")
            arrays.append(a.reshape(shape))
            offset += a.nbytes
        require((arrays[1] >= MIN_SCALE).all(), "mel_scale")
        object.__setattr__(self, "arrays", tuple(arrays))


def _pack(*arrays):
    require(
        len(arrays) == len(_SHAPES)
        and all(
            a.shape == shape and a.dtype == np.float64
            for a, shape in zip(arrays, _SHAPES, strict=True)
        ),
        "mel_model_shape",
    )
    return _Model(
        _HEADER + b"".join(a.astype("<f8", copy=False).tobytes() for a in arrays)
    )


def dumps(model):
    require(type(model) is _Model, "mel_model")
    return model.raw


def loads(raw: bytes, sha256: str):
    """Require both the external pin and the exact, finite fixed-size layout."""
    require(
        type(raw) is bytes
        and len(raw) == _SIZE
        and type(sha256) is str
        and hashlib.sha256(raw).hexdigest() == sha256,
        "mel_model_sha256",
    )
    return _Model(raw)


def _filters():
    limits = 2595 * np.log10(1 + np.array([LOW, HIGH]) / 700)
    edges = 700 * (10 ** (np.linspace(*limits, BANDS + 2) / 2595) - 1)
    freq = np.fft.rfftfreq(FFT, 1 / HZ)[:, None]
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    weights = np.maximum(
        0,
        np.minimum((freq - left) / (center - left), (right - freq) / (right - center)),
    )
    norm = weights.sum(axis=0)
    require((norm > 0).all(), "mel_empty_band")
    return weights / norm


_HANN = np.hanning(LENGTH + 1)[:-1]
_ENERGY = float(_HANN @ _HANN)
_FILTERS = _filters()
_HANN.flags.writeable = _FILTERS.flags.writeable = False


def _frames(pcm, *, one=False):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.float32
        and pcm.ndim == 1
        and pcm.flags.c_contiguous
        and pcm.size > 0
        and pcm.size % FRAME == 0
        and (not one or pcm.size == FRAME)
        and np.isfinite(pcm).all()
        and pcm.min() >= -1
        and pcm.max() < 1,
        "mel_pcm",
    )
    units = pcm * 32768
    require(np.array_equal(units, np.rint(units)), "mel_not_pcm16")
    return pcm.reshape(-1, FRAME)


class _Front:
    def __init__(self):
        self.previous = np.zeros(LENGTH - HOP)
        self.level = np.zeros(BANDS)

    def consume(self, frames):
        """Each FFT ends on a hop. Normalize before incorporating its power."""
        joined = np.concatenate((self.previous, frames.reshape(-1)))
        windows = np.lib.stride_tricks.sliding_window_view(joined, LENGTH)[::HOP]
        samples = (windows - windows.mean(axis=1, keepdims=True)) * _HANN
        fft = np.fft.rfft(samples, n=FFT, axis=1)
        power = (fft.real**2 + fft.imag**2) / _ENERGY
        energy = np.einsum("tf,fb->tb", power, _FILTERS, optimize=False)
        prior = np.empty_like(energy)
        for i, values in enumerate(energy):
            prior[i] = self.level
            self.level *= RHO
            self.level += (1 - RHO) * values
        self.previous[:] = joined[-len(self.previous) :]
        logs = np.log1p(energy / (FLOOR * np.power(1 + prior / FLOOR, ALPHA)))
        pooled = logs.reshape(len(frames), 4, 2, BANDS).mean(axis=2)
        return pooled.reshape(len(frames), WIDTH).astype(np.float32)


def _extract(frames):
    front = _Front()
    vectors = np.empty((len(frames), WIDTH), dtype=np.float32)
    # Bound temporary spectra even for long synthetic stability runs.
    for start in range(0, len(frames), 64):
        block = slice(start, start + 64)
        vectors[block] = front.consume(frames[block])
    return vectors


def features(pcm):
    """One independent signal, including its 11 warm-up frames."""
    return _extract(_frames(pcm))


def _project(model, vectors):
    center, scale, w, b = model.arrays[:4]
    z = np.clip((vectors - center) / scale, -CLIP, CLIP)
    return np.tanh(np.einsum("nt,th->nh", z, w, optimize=False) + b)


def _activate(model, windows):
    v, c, out, bias = model.arrays[4:]
    weights = v.reshape(WINDOW, HIDDEN, CONTEXT)
    y = np.tanh(np.einsum("nth,thc->nc", windows, weights, optimize=False) + c)
    logits = np.einsum("nc,c->n", y, out[:, 0], optimize=False) + bias
    return np.exp(-np.logaddexp(0.0, -logits)).astype(np.float32)


def _complete_scores(model, vectors):
    projected = _project(model, vectors)
    windows = np.lib.stride_tricks.sliding_window_view(projected, WINDOW, axis=0)
    return _activate(model, windows.swapaxes(1, 2))


class Stream:
    """Call push with one PCM16/32768 float32 frame. Reset on any gap."""

    def __init__(self, model):
        require(type(model) is _Model, "mel_model")
        self.model = model
        self.reset()

    def reset(self):
        self._front = _Front()
        self._history = np.zeros((WINDOW, HIDDEN))
        self._active = np.zeros(WINDOW, dtype=bool)
        self._filled = 0

    def push(self, frame):
        try:
            frames = _frames(frame, one=True)
        except Invalid:
            self.reset()
            raise
        self._history[:-1] = self._history[1:]
        self._history[-1] = _project(self.model, self._front.consume(frames))[0]
        self._active[:-1] = self._active[1:]
        self._active[-1] = frame.min() != frame.max()
        self._filled = min(self._filled + 1, WINDOW)
        if self._filled < WINDOW or not self._active.any():
            return 0.0
        return float(_activate(self.model, self._history[None])[0])


def scores(model, pcm):
    """All frame scores, including zeros at start and on digital silence."""
    require(type(model) is _Model, "mel_model")
    frames = _frames(pcm)
    result = np.zeros(len(frames), dtype=np.float32)
    if len(frames) >= WINDOW:
        active = np.ptp(frames, axis=1) > 0
        valid = np.lib.stride_tricks.sliding_window_view(active, WINDOW).any(axis=1)
        result[WINDOW - 1 :] = np.where(
            valid, _complete_scores(model, _extract(frames)), 0
        )
    return result


def scan(model, pcm, *, skip=0):
    """One-based frame numbers relative to the first non-skipped input frame."""
    values = scores(model, pcm)
    require(
        type(skip) is int and 0 <= skip < len(values) and len(values) >= WINDOW,
        "mel_scan",
    )
    start = max(skip, WINDOW - 1)
    peaks = values[start:]
    best = int(peaks.argmax())
    indices = np.flatnonzero(peaks >= GATE)
    offset = start + 1 - skip
    return {
        "first": offset + int(indices[0]) if len(indices) else None,
        "peak": float(peaks[best]),
        "peak_frame": offset + best,
    }


def recipe():
    from mel_causal_fit import recipe as training_recipe

    return training_recipe()


def train(paths, session):
    """Return model and JSON-ready receipt, reading only six pinned tune assets.

    paths maps voice filenames to absolute paths. session creates the local
    Piper CPU session. No session, asset or training code is used for inference.
    """
    from mel_causal_fit import train as fit

    return fit(paths, session)
