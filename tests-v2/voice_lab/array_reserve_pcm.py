"""AR231. Rebuild a synthetic holdout scene in nominal role order, before rotation."""

import re

import numpy as np

import array_arrival_signals as arrival
import array_rebuild as rebuild
from experiment import require

PROFILES = ("gain", "equal", "opposite", "echo", "skew")
_SWAP = (1, 0, 2, 3)


def tail(profile, role):
    """Offsets to add to the reference onset and exclusive end, in samples."""
    require(
        type(profile) is str
        and profile in PROFILES
        and type(role) is int
        and 0 <= role < 4,
        "ar231_role",
    )
    if profile in ("echo", "skew"):
        delay = arrival.DELAYS[profile][role]
        return delay, delay + arrival.LATE[role]
    delay = arrival.DELAYS["frames"][role]
    return delay, delay


def _check(sample, source):
    # The caller authenticates the container digest before decoding the WAV.
    require(
        type(sample) is dict
        and sample.keys() == {"id", "sha256", "onset", "end", "samples"}
        and type(sample["id"]) is str
        and re.fullmatch(r"holdout-[01]-0(?:[0-2][0-9]|3[0-4])-[0-3]", sample["id"])
        and type(sample["sha256"]) is str
        and re.fullmatch(r"[0-9a-fA-F]{64}", sample["sha256"])
        and all(type(sample[k]) is int for k in ("onset", "end", "samples"))
        and 16 * rebuild._FRAME <= sample["onset"] < sample["end"]
        and sample["end"] + 66 * rebuild._FRAME <= sample["samples"] <= 186880
        and sample["samples"] % rebuild._FRAME == 0,
        "ar231_sample",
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
        "ar231_source",
    )
    units = (source * np.float32(32768)).astype("<i2")
    exact = units.astype("<f4") / np.float32(32768)
    require(np.array_equal(exact.view("<u4"), source.view("<u4")), "ar231_source")


def _noise(source, seed, masks, profile):
    # PR7 exports only digests. Keep its pre-gain f32 rounding for flat/swap.
    signal, gains, *_ = rebuild._PROFILES["gain"]
    gains = np.array(gains, dtype="<f4") / np.float32(1000)
    for role, gain in enumerate(gains):
        multiplier = np.float32(1) if profile == "equal" else gains[_SWAP[role]]
        amplitude = np.float32(0.002) * multiplier / gain
        state = np.uint32(max(1, (seed + role) & rebuild._U32))
        odd = np.bitwise_count(masks & state) & 1
        voice = arrival._delay(source, arrival.DELAYS["frames"][role])
        voice *= np.float32(signal[role]) / np.float32(1000)
        voice += np.where(odd, -amplitude, amplitude)
        voice *= gain
        require(np.max(np.abs(voice)) <= 1, "clipped")
        yield voice


def mixes(sample, source, profile, seed):
    """Four full-length immutable F32LE waves with the registered per-role noise seeds."""
    require(
        type(profile) is str
        and profile in PROFILES
        and type(seed) is int
        and 0 <= seed <= rebuild._U32,
        "ar231_trial",
    )
    _check(sample, source)
    n = source.size
    masks = np.frombuffer(
        rebuild._masks(1 << (n - 1).bit_length()), dtype=np.uint32, count=n
    )
    if profile in ("equal", "opposite"):
        waves = _noise(source, seed, masks, profile)
    else:
        # PR8's frames control is the same gain scene as AR226 and PR7.
        mode = "frames" if profile == "gain" else profile
        waves = arrival.channels(source, sample["end"], seed, masks, mode)
    return tuple(np.frombuffer(y.tobytes(), dtype="<f4") for y in waves)
