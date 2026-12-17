"""PR8. Independent F32 construction and blind four-channel timing."""

from __future__ import annotations

import hashlib
import io
import time
import wave

import numpy as np

import arrival_estimate
from experiment import require

DELAYS = {
    "frames": (0, 1280, 2560, 1280),
    "direct": (0, 112, 272, 432),
    "attenuated": (0, 112, 272, 432),
    "echo": (0, 112, 272, 432),
    "skew": (224, 112, 352, 672),
}
MIXES = tuple(DELAYS)
EARLY = (113, 163, 229, 281)
LATE = (347, 461, 557, 631)


def source(root, sample):
    path = root / "tune" / (sample["id"] + ".wav")
    require(not path.is_symlink(), "wave_link")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sample["sha256"], "wave_changed")
    with wave.open(io.BytesIO(data), "rb") as f:
        require(
            (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes())
            == (1, 2, 16000, sample["samples"]),
            "wave_format",
        )
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    require(x.size == sample["samples"], "short_wave")
    return x.astype(np.float32) / np.float32(32768)


def digest(x):
    return hashlib.sha256(x.astype("<f4", copy=False)).hexdigest()


def _delay(x, offset):
    y = np.zeros_like(x)
    y[offset:] = x[: x.size - offset]
    return y


def channels(x, end, seed, masks, mix):
    require(
        x.dtype == np.float32
        and x.ndim == 1
        and 0 < end <= x.size
        and 0 <= seed <= 0xFFFFFFFF
        and np.isfinite(x).all()
        and np.max(np.abs(x)) <= 1
        and masks.dtype == np.uint32
        and masks.ndim == 1
        and masks.size >= x.size,
        "source",
    )
    echo = mix in ("echo", "skew")
    result = []
    for role, d in enumerate(DELAYS[mix]):
        require(end + d + (LATE[role] if echo else 0) <= x.size, "tail")
        k = np.uint32(max(1, (seed + role) & 0xFFFFFFFF))
        odd = np.bitwise_count(masks[: x.size] & k) & 1
        noise = np.where(odd, np.float32(-0.002), np.float32(0.002))
        voice = _delay(x, d)
        if echo or mix == "attenuated":
            voice *= np.float32(0.75)
        if echo:
            voice += np.float32(0.1875) * _delay(x, d + EARLY[role])
            voice -= np.float32(0.0625) * _delay(x, d + LATE[role])
        scale = np.float32((1, 0.47, 0.27, 0.15)[role])
        gain = np.float32((0.55, 1.95, 1.10, 1)[role])
        y = gain * (scale * voice + noise)
        require(y.dtype == np.float32 and np.max(np.abs(y)) <= 1, "clipped")
        y.flags.writeable = False
        result.append(y)
    return tuple(result)


def blind(inputs, order):
    require(
        len(order) == len(inputs) == 4
        and all(type(i) is int for i in order)
        and sorted(order) == list(range(4)),
        "permutation",
    )
    # The permutation and all labels remain outside the estimator.
    waves = tuple(inputs[i] for i in order)
    began = time.perf_counter_ns()
    result = arrival_estimate.estimate(waves)
    cost = time.perf_counter_ns() - began
    winner = result["winner"]
    require(type(cost) is int and 0 < cost < 2**63, "cost")
    return dict(
        **result,
        role=None if winner is None else order[winner],
        elapsed_ns=cost,
    )


def verify_crops(row, signals):
    def crop(room, start, end):
        role = (room - row["rotation"]) % 4
        return digest(signals[role][start:end])

    for clip in row["published"]:
        require(
            crop(clip["room"], clip["start"], clip["end"]) == clip["pcm"],
            "publication_bytes",
        )
    for call in row["calls"]:
        for i, start in enumerate(call["starts"]):
            if start is not None:
                require(
                    crop(i, start, start + call["samples"]) == call["pcm"],
                    "verifier_bytes",
                )
