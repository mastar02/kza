"""VD54-C. Two paired listening conditions for the same untrimmed native signal."""

from hashlib import sha256

import numpy as np

PROFILES = ("near", "far")
HZ, FRAME = 16_000, 1_280
NATIVE_HZ, NATIVE_FRAME, MAX_FRAMES = 24_000, 1_920, 119
LEAD, TAIL, LIMIT = 30, 66, 187
BLOCK, NATIVE_BLOCK, ACTIVE_RMS = 320, 480, 0.002
ECHOES = ((27, 0.31), (58, -0.18), (110, 0.10))
LEVELS = {"near": (0.055, 0.00055), "far": (0.016, 0.0017)}


def _lowpass():
    # At 48 kHz, leave the transition entirely between 7 and 8 kHz.
    axis = np.arange(-192, 193, dtype=np.float64)
    taps = np.sinc(axis * (7_500 / 24_000)) * np.kaiser(axis.size, 10.0)
    taps *= 2 / taps.sum()
    taps.setflags(write=False)
    return taps


_FILTER = _lowpass()


def _resample(source):
    # Interpolate by two, compensate the symmetric filter's 192-sample delay,
    # then decimate by three. Both borders use zero extension.
    high = np.zeros(source.size * 2, dtype=np.float64)
    high[::2] = source
    return np.convolve(high, _FILTER, "same")[::3]


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _background(seed, n, level):
    # Both profiles share the noise realization. A low floor on the near
    # profile keeps the post-turn observations free of digital blanks.
    rng = np.random.Generator(np.random.PCG64(seed))
    bed = np.convolve(rng.standard_normal(n), 0.82 ** np.arange(64))[:n]
    bed -= bed.mean()
    return bed * (level / _rms(bed))


def _quantize(x):
    # Casting to f32 before rounding can push a near-tie onto a half-integer.
    units = np.rint(x * 32768.0)
    if not np.isfinite(units).all() or units.max() >= 32767 or units.min() <= -32768:
        raise ValueError("vd54_saturation")
    return units.astype("<i2")


def mix(case: dict, raw: np.ndarray, profile: str) -> tuple[np.ndarray, dict]:
    """Return exact S16/32768 samples and scoring-only marks. Only seed is read."""
    if (
        not isinstance(case, dict)
        or type(case.get("seed")) is not int
        or not 0 <= case["seed"] < 2**31
    ):
        raise ValueError("vd54_seed")
    if type(profile) is not str or profile not in PROFILES:
        raise ValueError("vd54_profile")
    if (
        type(raw) is not np.ndarray
        or raw.dtype != np.dtype("<f4")
        or raw.ndim != 1
        or not 0 < raw.size <= MAX_FRAMES * NATIVE_FRAME
        or raw.size % NATIVE_FRAME
        or not np.isfinite(raw).all()
    ):
        raise ValueError("vd54_native")

    source = raw.astype(np.float64)
    blocks = source.reshape(-1, NATIVE_BLOCK)
    active = np.flatnonzero(np.sqrt(np.mean(blocks * blocks, axis=1)) >= ACTIVE_RMS)
    if not active.size:
        raise ValueError("vd54_no_activity")

    seed = case["seed"]
    phase = (seed % 4) * BLOCK
    start = LEAD * FRAME + phase
    direct = _resample(source)
    end = start + direct.size
    frames = (end + FRAME - 1) // FRAME
    tail = min(TAIL, LIMIT - frames)
    n = (frames + tail) * FRAME
    room = np.zeros(n, dtype=np.float64)
    room[start:end] = direct
    room_end = end
    if profile == "far":
        for delay_ms, level in ECHOES:
            delay = delay_ms * (HZ // 1000)
            room_end = end + delay
            room[start + delay : room_end] += level * direct

    target, floor = LEVELS[profile]
    noise = _background(seed, n, floor)
    direct_rms = _rms(direct)
    peak = float(np.max(np.abs(room)))
    if not peak:
        raise ValueError("vd54_no_baseband")
    # Use the whole signal for gain, never the activity bounds. Limit the
    # full impulse response before adding noise, without flattening peaks.
    nominal = target / max(0.0001, direct_rms)
    headroom = min(0.82, 0.94 - float(np.max(np.abs(noise))))
    gain = min(nominal, headroom / peak)
    codes = _quantize(room * gain + noise)
    samples = codes.astype(np.float32) * np.float32(1 / 32768)
    marks = dict(
        profile=profile,
        samples=n,
        phase=phase,
        onset=start,
        end=end,
        active_onset=start + int(active[0]) * BLOCK,
        active_end=start + (int(active[-1]) + 1) * BLOCK,
        active_blocks=int(active.size),
        room_end=room_end,
        tail_frames=tail,
        tail_shortened=tail < TAIL,
        tail_missing_frames=TAIL - tail,
        raw_samples=raw.size,
        raw_sha256=sha256(raw.tobytes()).hexdigest(),
        raw_rms=_rms(source),
        raw_peak=float(np.max(np.abs(source))),
        raw_over=int(np.count_nonzero(np.abs(source) > 1)),
        direct_gain=gain,
        direct_rms=direct_rms * gain,
        peak_limited=gain < nominal,
        noise_rms=_rms(noise),
        mixed_rms=_rms(samples),
        mixed_peak=float(np.max(np.abs(samples))),
        clipped=int(np.count_nonzero((codes == -32768) | (codes == 32767))),
        pcm_sha256=sha256(codes.tobytes()).hexdigest(),
    )
    return samples, marks
