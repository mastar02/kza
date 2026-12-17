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
LEVELS = ("native", "quiet")
PROFILES = ("neutral", "peak", "hp100")
MAX_SAMPLES = 112_000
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
    """SC2 authenticates the synthetic KS2/LQ1/MA1 manifests and traces.

    AC5 binds the grid, PCM hashes and distinct publication indices before
    rendering. SB1's additional seal covers their ordered S16 renderings.
    """
    require(type(ac.LEVELS) is tuple and ac.LEVELS == LEVELS, "sb1_levels")
    data = source.evaluation(root)
    indices = ac.inventory(data)
    require(type(indices) is dict and len(indices) == 975, "sb1_inventory")
    yield from fixtures()
    for i in sorted(indices):
        for level in LEVELS:
            neutral = ac.variant(data.pcm[i], level, "neutral")
            yield units(neutral)


def _shape(x, dtype):
    require(
        type(x) is np.ndarray
        and x.ndim == 1
        and 1 <= len(x) <= MAX_SAMPLES
        and x.dtype == np.dtype(dtype)
        and x.dtype.metadata is None
        and x.flags.c_contiguous,
        "sb1_signal",
    )


def units(x):
    """Invert S16/32768 exactly. Reject overflow before casting and compare bits."""
    _shape(x, "<f4")
    require(
        np.isfinite(x).all() and x.min() >= -1 and x.max() <= 32767 / 32768,
        "sb1_units",
    )
    scale = np.float32(32768)
    result = np.rint(x * scale).astype("<i2")
    restored = result.astype("<f4") / scale
    # Equality of floats alone would let -0.0 masquerade as a PCM16 zero.
    require(np.array_equal(restored.view("<u4"), x.view("<u4")), "sb1_units")
    return result


def record(x):
    _shape(x, "<i2")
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
    return _distribute(parts)


def _distribute(parts):
    """Break ties in the computed float64 remainders by lower band index."""
    quota = parts * (100 / parts.sum())
    numbers = np.floor(quota).astype(int)
    residual = 100 - int(numbers.sum())
    require(0 <= residual <= 4, "sb1_round")
    numbers[np.argsort(numbers - quota, kind="stable")[:residual]] += 1
    return numbers.tolist()
