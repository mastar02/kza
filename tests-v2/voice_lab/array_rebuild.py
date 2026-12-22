"""AR226. Reconstruct one synthetic role of the registered BA1 array."""

from functools import lru_cache
import re

import numpy as np

from experiment import require

_FRAME = 1280
_U32 = 0xFFFFFFFF
_WAKE = 5
_SIGNAL = (1000, 470, 270, 150)
_UNIT = (1000,) * 4
_DELAY = (0, 1, 2, 1)
# signal, gain, delay, hit, shared_noise. All four use the full source length.
_PROFILES = {
    "clear": (_SIGNAL, _UNIT, _DELAY, None, False),
    "gain": (_SIGNAL, (550, 1950, 1100, 1000), _DELAY, None, False),
    "impact": (_SIGNAL, _UNIT, _DELAY, 1, False),
    "tie": (_UNIT, _UNIT, (0,) * 4, None, True),
}


@lru_cache(maxsize=2)
def _masks(count):
    # As in PR7, apply the transposed xorshift32 steps in reverse order.
    # The low bit of step i is the parity of mask[i] & initial_state.
    # Cache only immutable, seed-independent powers-of-two sized tables.
    def bits():
        mask = 1
        for _ in range(count):
            mask ^= mask >> 5
            mask ^= (mask << 17) & _U32
            mask ^= mask >> 13
            yield mask

    table = np.fromiter(bits(), dtype=np.uint32, count=count)
    return table.tobytes()


def _check(sample, source):
    # The caller authenticates sha256 against the original WAV including its
    # container. Only the decoded mono samples are available here.
    require(
        type(sample) is dict
        and sample.keys() == {"id", "sha256", "onset", "end", "samples"}
        and type(sample["id"]) is str
        and re.fullmatch(r"tune-[012]-[0-9]{3}-0", sample["id"])
        and type(sample["sha256"]) is str
        and re.fullmatch(r"[0-9a-fA-F]{64}", sample["sha256"])
        and all(type(sample[k]) is int for k in ("onset", "end", "samples"))
        and 16 * _FRAME <= sample["onset"] < sample["end"]
        and sample["end"] + 66 * _FRAME <= sample["samples"]
        and sample["samples"] % _FRAME == 0,
        "ar226_sample",
    )
    require(
        type(source) is np.ndarray
        and source.dtype.str == "<f4"
        and source.dtype.metadata is None
        and source.shape == (sample["samples"],)
        and not source.flags.writeable
        and np.isfinite(source).all()
        and source.min() >= -1
        and source.max() < 1,
        "ar226_source",
    )
    # The original conversion from i16 excludes fractional units and -0.
    units = (source * np.float32(32768)).astype("<i2")
    exact = units.astype("<f4") / np.float32(32768)
    require(np.array_equal(exact.view("<u4"), source.view("<u4")), "ar226_source")


def synthesize(sample, source, profile, role, seed):
    """Return the immutable f32 PCM of array_lab.rs, before any detector."""
    require(
        type(profile) is str
        and profile in _PROFILES
        and type(role) is int
        and 0 <= role < 4
        and type(seed) is int
        and 0 <= seed <= _U32,
        "ar226_trial",
    )
    _check(sample, source)
    signal, gain, delay, hit, shared = _PROFILES[profile]
    state = max(1, (seed + (0 if shared else role)) & _U32)
    n = source.size
    masks = np.frombuffer(_masks(1 << (n - 1).bit_length()), dtype=np.uint32, count=n)
    odd = np.bitwise_count(masks & np.uint32(state)) & 1
    sign = np.float32(1) - np.float32(2) * odd

    # Noise advances even through the initial delay and both impact frames.
    # Keep Rust's separate binary32 rounding at each arithmetic step.
    offset = delay[role] * _FRAME
    pcm = np.zeros(n, dtype="<f4")
    pcm[offset:] = source[: n - offset] * (np.float32(signal[role]) / np.float32(1000))
    pcm += sign * np.float32(0.002)
    if hit == role:
        start = (sample["onset"] // _FRAME + delay[role] + _WAKE) * _FRAME
        span = slice(start, start + 2 * _FRAME)
        pcm[span] = sign[span] * np.float32(0.32)
    pcm *= np.float32(gain[role]) / np.float32(1000)
    np.clip(pcm, -1, 1, out=pcm)
    return np.frombuffer(pcm.tobytes(), dtype="<f4")
