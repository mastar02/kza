"""WA591. Rebuild WA587's paired PCM hash from one synthetic BA1 S16LE body."""

from hashlib import sha256

import numpy as np
from experiment import require

_FRAME = 1280


def _power(block):
    return np.einsum("ij,ij->i", block, block, dtype=np.float64)


def _quantize(slope, energy, filtered):
    scaled = slope * np.sqrt(energy / filtered)[:, None]
    rounded = np.rint(scaled)
    # Both powers (including quarter units) are exact in binary64.
    # |y| <= sqrt(1280 * 32768**2) < 2**21, so division, sqrt and product
    # have combined absolute error below 2**-27. Only half boundaries
    # inside that margin could flip the rounded integer.
    i, j = np.nonzero(np.abs(rounded - scaled) >= 0.5 - 2**-27)
    if i.size:
        # Both choices above this magnitude already force frame bypass.
        relevant = np.abs(scaled[i, j]) < 32769
        i, j = i[relevant], j[relevant]
        lo = np.abs(scaled[i, j]).astype(np.int64)
        # Compare (4*slope)^2 * energy with (2*lo+1)^2 * 4*filtered.
        # Each square is < 2**36. Split the 44-bit powers into two 22-bit
        # limbs so every product and subtraction stays inside signed int64.
        base = 1 << 22
        a = (4 * slope[i, j]).astype(np.int64) ** 2
        b = (2 * lo + 1) ** 2
        eh, el = np.divmod(energy[i].astype(np.int64), base)
        fh, fl = np.divmod((4 * filtered[i]).astype(np.int64), base)
        carry, remainder = np.divmod(a * el - b * fl, base)
        high = a * eh - b * fh + carry
        up = (high > 0) | ((high == 0) & ((remainder > 0) | (lo % 2 == 1)))
        rounded[i, j] = np.copysign(lo + up, scaled[i, j])
    return rounded


def reference(pcm: bytes) -> tuple[list[int], list[int], str]:
    """Return silent and bypass frame indices and the frame-interleaved SHA.

    Input identity and the RIFF container belong to the caller. History is one
    raw sample across all boundaries, including silence and whole-frame bypass.
    """
    require(
        type(pcm) is bytes
        and 2 * _FRAME <= len(pcm) <= 800_000
        and len(pcm) % (2 * _FRAME) == 0,
        "wa591_pcm",
    )
    raw = np.frombuffer(pcm, dtype="<i2")
    slope = raw.astype(np.float64)
    slope[1:] -= raw[:-1] * 0.5
    src = raw.reshape(-1, _FRAME)
    slope = slope.reshape(src.shape)
    energy = _power(src)
    filtered = _power(slope)
    silent = energy == 0
    # A nonzero S16 sequence cannot halve its predecessor for 1280 steps.
    require(np.all(silent | (filtered > 0)), "wa591_energy")
    filtered[silent] = 1
    rounded = _quantize(slope, energy, filtered)
    bypass = (rounded.min(axis=1) < -32768) | (rounded.max(axis=1) > 32767)
    rounded[bypass] = src[bypass]
    paired = np.empty((len(src), 2, _FRAME), dtype="<i2")
    paired[:, 0] = src
    paired[:, 1] = rounded
    return (
        np.flatnonzero(silent).tolist(),
        np.flatnonzero(bypass).tolist(),
        sha256(paired).hexdigest(),
    )
