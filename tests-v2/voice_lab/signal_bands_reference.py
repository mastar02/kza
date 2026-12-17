"""SB1. Fixed synthetic specimens and a separate NumPy spectrum reference."""

import hashlib
import struct

import numpy as np

import activity_pcm as ac
import spanish_adapter_inputs as source
from experiment import require

LENGTHS = (1, 2, 127, 255, 256, 257, 511, 512, 513, 1279, 1280, 16001, 111999, 112000)
FREQUENCIES = (
    1,
    31,
    62,
    93,
    124,
    125,
    126,
    500,
    999,
    1000,
    1001,
    2037,
    3999,
    4000,
    4001,
    6346,
    7970,
    7999,
)
FIXED = 152
ARCHIVE = 975 * 2
HEADER = struct.Struct("<I32s")
SEAL = "1f2c71e11f70589e42837a695b6217c4f6751b758ccd6bc8d227e3394fd2f854"


def fixtures():
    for n in LENGTHS:
        z = np.zeros(n, dtype="<i2")
        a = np.arange(n, dtype=np.int64)
        yield z
        yield z + np.int16(1)
        yield np.where(a % 2, -32767, 32767).astype("<i2")
        yield np.where(a == 0, -32768, 0).astype("<i2")
        yield np.where(a == n - 1, -1, 0).astype("<i2")
        yield np.where(a == n // 2, 32767, 0).astype("<i2")
        rng = np.random.Generator(np.random.PCG64(n))
        yield rng.integers(-32768, 32768, size=n, dtype="<i2")
    for hz in FREQUENCIES:
        for n, amp in ((513, 1), (16000, -128), (32007, 31009)):
            phase = 2 * np.pi * ((np.arange(n) * hz) % 16000) / 16000
            yield np.rint(amp * np.sin(phase)).astype("<i2")


def bank(root):
    data = source.evaluation(root)
    indices = ac.inventory(data)
    require(len(indices) == 975, "sb1_inventory")
    yield from fixtures()
    for i in sorted(indices):
        for level in ac.LEVELS:
            neutral = ac.variant(data.pcm[i], level, "neutral")
            yield (neutral * 32768).astype("<i2")


def record(x):
    require(
        type(x) is np.ndarray
        and x.ndim == 1
        and 1 <= len(x) <= 112000
        and x.dtype == np.dtype("<i2")
        and x.flags.c_contiguous,
        "sb1_signal",
    )
    return HEADER.pack(len(x), hashlib.sha256(x).digest())


def manifest(samples):
    require(len(samples) == FIXED + ARCHIVE, "sb1_size")
    return b"".join(map(record, samples))


def digest(x):
    return hashlib.sha256(x).hexdigest()


def spectrum(x):
    """Real FFT over overlapping slices. Never use the native FFT or its tables."""
    record(x)
    if not x.any():
        return None
    y = np.pad(x.astype(np.float64), (256, 511))
    a = np.lib.stride_tricks.sliding_window_view(y, 512)[::256]
    window = np.sin((np.arange(512) + 0.5) * (np.pi / 512))
    power = np.sum(np.abs(np.fft.rfft(a * window)) ** 2, axis=0)
    power[1:-1] *= 2
    parts = np.add.reduceat(power, [0, 4, 32, 128])
    signal = np.sum(np.square(x, dtype=np.int64))
    require(abs(parts.sum() / (512 * signal) - 1) < 1e-11, "sb1_parseval")
    quota = parts * (100 / parts.sum())
    numbers = np.floor(quota).astype(int)
    residual = 100 - int(numbers.sum())
    require(0 <= residual <= 4, "sb1_round")
    numbers[np.argsort(numbers - quota, kind="stable")[:residual]] += 1
    return numbers.tolist()
