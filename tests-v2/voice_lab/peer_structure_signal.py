"""HF22. Synthetic S16 controls and a fixed, model-free structure test."""

import numpy as np

from experiment import require
import peer_voice as hf

FAMILIES = ("permuted", "filtered", "modulated")
BLOCK = 320
SUPPORT = (hf.N // 512 * 512) // BLOCK * BLOCK


def _blocks(pcm):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == "<i2"
        and pcm.shape == (hf.N,)
        and pcm.flags.c_contiguous,
        "hf22_pcm",
    )
    return pcm.reshape(-1, BLOCK)


def _noise(seed, n):
    bits = np.random.PCG64(seed).random_raw(n)
    return (bits & 65535).astype(np.int64) - 32768


def control(pcm, j, family):
    """Regenerate one negative independently of the order of the experiment."""
    require(type(j) is int and 0 <= j < 48 and family in FAMILIES, "hf22_control")
    blocks = _blocks(pcm)
    i = j // 2
    if family == "permuted":
        rng = np.random.Generator(np.random.PCG64(220000 + i))
        result = np.stack([block[rng.permutation(BLOCK)] for block in blocks])
        require(np.array_equal(np.sort(blocks), np.sort(result)), "hf22_permutation")
        out = result.reshape(-1)
    elif family == "filtered":
        noise = _noise(221000 + i, hf.N + 4)
        source = np.convolve(noise, np.ones(5, np.int64), "valid").reshape(-1, BLOCK)
        target = np.square(blocks, dtype=np.float64).sum(axis=1)
        power = np.square(source, dtype=np.float64).sum(axis=1)
        require(np.all(power > 0), "hf22_noise")
        out = hf._s16((source * np.sqrt(target / power)[:, None]).reshape(-1), 1.0)
    else:
        n = np.arange(hf.N)
        hz = (250, 500, 1000)[i % 3]
        tone = np.rint(8192 * np.sin((2 * np.pi * hz / hf.HZ) * n))
        tone *= 1 - np.abs(n % 4000 - 2000) / 2500
        knocks = _noise(222000 + i, 1920).reshape(3, 640)
        for frame, knock in zip((3, 12, 20), knocks, strict=True):
            start = frame * hf.FRAME
            tone[start : start + 640] += knock * np.arange(640, 0, -1) / 640
        out = hf._s16(tone, hf._gain(tone, hf.LEVELS[j % 2]))
    out.setflags(write=False)
    return out


def _judge(d, usable):
    # Never squeeze out missing blocks before computing the two lags.
    valid = usable[:-10] & usable[1:-9] & usable[10:]
    n = int(valid.sum())
    if n < 12:
        return "weak"

    def twice_median(other):
        distance = np.abs(d[:-10] - other).max(axis=1)
        values = np.sort(distance[valid])
        return values[(n - 1) // 2] + values[n // 2]

    contrast = twice_median(d[10:]) - twice_median(d[1:-9])
    return "positive" if contrast >= 2000 else "negative"


def score(pcm):
    """One categorical result. No sample at or beyond offset 31680 is used."""
    blocks = _blocks(pcm)[: SUPPORT // BLOCK].astype(np.int64)
    if np.any(np.abs(blocks) >= 32441):
        return "clipped"
    ac = BLOCK * np.square(blocks).sum(axis=1) - np.square(blocks.sum(axis=1))
    usable = ac >= 4 * BLOCK**2

    def roughness(lag):
        # Even 10000 * 320 * 319 * 65535**2 fits in signed 64 bits.
        diff = blocks[:, lag:] - blocks[:, :-lag]
        numerator = np.square(diff).sum(axis=1) * (10000 * BLOCK)
        return numerator // np.where(usable, 2 * ac, 1)

    return _judge(np.column_stack((roughness(1), roughness(4))), usable)
