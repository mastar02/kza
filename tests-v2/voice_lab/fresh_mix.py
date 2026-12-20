"""VD86-S. Paired, synthetic waveforms for blind laboratory playback."""

from hashlib import sha256

import numpy as np

import voice_design_mix as vd54

PROFILES = ("near", "far", "overlap", "music")
MIX_FAILURES = (
    "vd54_no_activity",
    "vd54_no_baseband",
    "vd54_saturation",
    "vd86_background_no_activity",
    "vd86_no_overlap",
    "vd86_background_no_baseband",
    "vd86_no_interference",
)


def _far(seed, raw, marks):
    # VD54 decides all geometry and gain. Reconstruct its analog input to
    # the quantizer so the new sum never uses already rounded PCM.
    direct = vd54._resample(raw.astype(np.float64))
    room = np.zeros(marks["samples"], dtype=np.float64)
    start, end = marks["onset"], marks["end"]
    room[start:end] = direct
    for ms, level in vd54.ECHOES:
        delay = ms * (vd54.HZ // 1000)
        room[start + delay : end + delay] += level * direct
    room *= marks["direct_gain"]
    room += vd54._background(seed, room.size, vd54.LEVELS["far"][1])
    return room


def _speech(seed, background, marks):
    delay = vd54.BLOCK * (1 + (seed // 4) % 3)
    start = marks["onset"] + delay
    source = background.astype(np.float64)
    blocks = source.reshape(-1, vd54.NATIVE_BLOCK)
    active = np.sqrt(np.mean(blocks * blocks, axis=1)) >= vd54.ACTIVE_RMS
    if not active.any():
        raise ValueError("vd86_background_no_activity")
    # Test the fixed placement. Never seek ahead or move either utterance.
    if not active[: (marks["end"] - start) // vd54.BLOCK].any():
        raise ValueError("vd86_no_overlap")
    direct = vd54._resample(source)
    # Symmetric, unity DC gain, centered at the prescribed delay.
    filtered = np.convolve(direct, np.array([1, 4, 6, 4, 1]) / 16, "same")
    return (
        start,
        filtered[: marks["samples"] - start],
        dict(
            delay=delay,
            raw_samples=background.size,
            raw_sha256=sha256(background.tobytes()).hexdigest(),
            truncated=start + filtered.size > marks["samples"],
        ),
    )


def _music(seed, n):
    t = (2 * np.pi / vd54.HZ) * np.arange(n, dtype=np.float64)
    phase = 2 * np.pi * ((seed % 997) / 997)
    envelope = 0.65 + 0.25 * np.cos(2 * t + phase) + 0.10 * np.cos(0.5 * t + phase)
    chord = sum(
        np.sin(hz * t + i * phase) for i, hz in enumerate((196, 247, 294, 392), 1)
    )
    return (
        0,
        envelope * chord,
        dict(delay=None, raw_samples=None, raw_sha256=None, truncated=False),
    )


def mix(
    seed: int, raw: np.ndarray, profile: str, background: np.ndarray | None = None
) -> tuple[np.ndarray, dict]:
    """Mix native f32LE synthesis. Only codes in MIX_FAILURES are acoustic skips."""
    if type(profile) is not str or profile not in PROFILES:
        raise ValueError("vd86_profile")
    if profile == "overlap":
        if (
            type(background) is not np.ndarray
            or background.dtype != np.dtype("<f4")
            or background.ndim != 1
            or not 0 < background.size <= vd54.MAX_FRAMES * vd54.NATIVE_FRAME
            or background.size % vd54.NATIVE_FRAME
            or not np.isfinite(background).all()
        ):
            raise ValueError("vd86_background")
        if (
            type(raw) is np.ndarray
            and raw.dtype == background.dtype
            and np.array_equal(raw, background)
        ):
            raise ValueError("vd86_same_background")
    elif background is not None:
        raise ValueError("vd86_background")
    case = dict(seed=seed)
    if profile in vd54.PROFILES:
        return vd54.mix(case, raw, profile)

    far, marks = vd54.mix(case, raw, "far")
    if profile == "overlap":
        start, layer, info = _speech(seed, background, marks)
        ratio = 0.5
    else:
        start, layer, info = _music(seed, marks["samples"])
        ratio = 0.25
    stop = start + layer.size
    a, b = max(start, marks["onset"]), min(stop, marks["end"])
    shared = layer[a - start : b - start]
    full_rms, shared_rms = vd54._rms(layer), vd54._rms(shared)
    if not shared_rms:
        raise ValueError("vd86_background_no_baseband")
    target = marks["direct_rms"] * ratio
    gain = target / max(full_rms, shared_rms)
    layer *= gain
    room = _far(seed, raw, marks)
    room[start:stop] += layer
    codes = vd54._quantize(room)
    samples = codes.astype(np.float32) * np.float32(1 / 32768)
    if np.array_equal(samples[a:b], far[a:b]):
        raise ValueError("vd86_no_interference")
    info.update(
        onset=start,
        end=stop,
        gain=gain,
        target_rms=target,
        rms=vd54._rms(layer),
        overlap_rms=vd54._rms(shared),
        peak=float(np.max(np.abs(layer))),
    )
    marks.update(
        profile=profile,
        interference=info,
        mixed_rms=vd54._rms(samples),
        mixed_peak=float(np.max(np.abs(samples))),
        pcm_sha256=sha256(codes.tobytes()).hexdigest(),
    )
    return samples, marks
