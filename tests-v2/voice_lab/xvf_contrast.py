"""HF13. Count changes within paired windows, never retain levels or series.

The caller authenticates the snapshots and validates the complete HF9/HF12
deltas, including continuity and all cross-channel constraints. This projection
checks the counters it uses. Coincidence within a window is not synchrony, and
a change in beam energy or gain is not evidence of speech.
"""

from itertools import pairwise
from math import isfinite

FRAMES = 750
_FULL = (
    "windows",
    "with_energy",
    "with_energy_change",
    "with_gain_change",
    "with_both_changes",
    "with_energy_and_both_changes",
)
BASE_FIELDS = (
    "windows",
    "samples",
    "adjacent_pairs",
    "energy_changes",
    "gain_changes",
    "positive_samples",
    "windows_with_energy",
    "windows_with_energy_change",
    "windows_with_gain_change",
    "measured_frames",
    "paired_frames",
    "low_frames",
    *("low_full_" + suffix for suffix in _FULL),
)
RAW_FIELDS = (
    "raw_live_zero",
    "raw_live_unit",
    "raw_peer_zero",
    "raw_peer_unit",
    "raw_live_floor",
    "raw_peer_floor",
    "raw_both_floor",
    "raw_live_only_floor",
    "raw_mismatch",
    "raw_live_floor_subblocks",
    "raw_live_only_floor_subblocks",
    "raw_during_floor_raised",
    "raw_live_varying",
    "raw_live_varying_floor_min",
    "raw_subblocks",
    *("raw_both_full_" + suffix for suffix in _FULL),
)


def _pair(value):
    if type(value) is not tuple or len(value) != 2:
        raise ValueError()
    return value


def _readings(samples):
    if type(samples) is not list or not 24 <= len(samples) <= 32:
        raise ValueError()
    positive = 0
    for item in samples:
        vector, gain = _pair(item)
        if (
            type(vector) is not tuple
            or len(vector) != 4
            or not all(type(x) is float and isfinite(x) and x >= 0 for x in vector)
            or type(gain) is not float
            or not isfinite(gain)
            or gain <= 0
        ):
            raise ValueError()
        positive += any(vector)
    # No inferred units, smoothing or threshold. Compare each tuple, not
    # its sum. A beam swap can preserve the sum exactly.
    energy_changes = gain_changes = 0
    for (a, x), (b, y) in pairwise(samples):
        energy_changes += a != b
        gain_changes += x != y
    return positive, energy_changes, gain_changes


def _full(out, prefix, flags):
    positive, energy, gain = flags
    out[prefix + "windows"] += 1
    out[prefix + "with_energy"] += positive
    out[prefix + "with_energy_change"] += energy
    out[prefix + "with_gain_change"] += gain
    out[prefix + "with_both_changes"] += energy and gain
    out[prefix + "with_energy_and_both_changes"] += positive and energy and gain


def _count(delta, key, limit=FRAMES):
    value = delta.get(key)
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError()
    return value


def _raw(out, delta, low, flags):
    lz = _count(delta, "raw_live_zero")
    lu = _count(delta, "raw_live_unit")
    pz = _count(delta, "raw_peer_zero")
    pu = _count(delta, "raw_peer_unit")
    live, peer = lz + lu, pz + pu
    both = _count(delta, "raw_both_floor")
    mismatch = _count(delta, "raw_mismatch")
    if (
        max(live, peer) > FRAMES
        or not max(0, live + peer - FRAMES) <= both <= min(live, peer)
        or not abs(live - low) <= mismatch <= min(live + low, 2 * FRAMES - live - low)
        or (live + low - mismatch) % 2
    ):
        raise ValueError()
    varying = _count(delta, "raw_live_varying", 4 * (FRAMES - lz))
    raised = _count(delta, "raw_during_floor_raised", 4 * (live - both))
    out["raw_live_zero"] += lz
    out["raw_live_unit"] += lu
    out["raw_peer_zero"] += pz
    out["raw_peer_unit"] += pu
    out["raw_live_floor"] += live
    out["raw_peer_floor"] += peer
    out["raw_both_floor"] += both
    out["raw_live_only_floor"] += live - both
    out["raw_mismatch"] += mismatch
    out["raw_live_floor_subblocks"] += 4 * live
    out["raw_live_only_floor_subblocks"] += 4 * (live - both)
    out["raw_during_floor_raised"] += raised
    out["raw_live_varying"] += varying
    # Subtract each window's maximum outside the floor before aggregating.
    # A different window cannot account for these varying subblocks.
    out["raw_live_varying_floor_min"] += max(0, varying - 4 * (FRAMES - live))
    out["raw_subblocks"] += 4 * FRAMES
    if both == FRAMES:
        _full(out, "raw_both_full_", flags)


def summarize(windows, *, raw: bool) -> dict[str, int]:
    """Return aggregate counts only. A positive sample has any positive beam."""
    if (
        type(raw) is not bool
        or type(windows) is not list
        or not 2 <= len(windows) <= 20
    ):
        raise ValueError()
    out = dict.fromkeys(BASE_FIELDS + (RAW_FIELDS if raw else ()), 0)
    for window in windows:
        delta, samples = _pair(window)
        if (
            type(delta) is not dict
            or _count(delta, "measured_frames") != FRAMES
            or _count(delta, "paired_frames") != FRAMES
        ):
            raise ValueError()
        low = _count(delta, "low_frames")
        positive, energy, gain = _readings(samples)
        flags = positive > 0, energy > 0, gain > 0
        out["windows"] += 1
        out["samples"] += len(samples)
        out["adjacent_pairs"] += len(samples) - 1
        out["positive_samples"] += positive
        out["energy_changes"] += energy
        out["gain_changes"] += gain
        out["windows_with_energy"] += flags[0]
        out["windows_with_energy_change"] += flags[1]
        out["windows_with_gain_change"] += flags[2]
        out["measured_frames"] += FRAMES
        out["paired_frames"] += FRAMES
        out["low_frames"] += low
        if low == FRAMES:
            _full(out, "low_full_", flags)
        if raw:
            _raw(out, delta, low, flags)
    return out
