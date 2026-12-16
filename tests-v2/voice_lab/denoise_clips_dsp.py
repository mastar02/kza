"""DN1. One full-crop spectral attenuation, with exact sample alignment."""

import signal_views
from experiment import require
from time_origin import MAX_SAMPLES

FRAME = 512
HOP = FRAME // 2
RECIPE = {
    "frame_samples": FRAME,
    "hop_samples": HOP,
    "window": "sine_half_sample",
    "extension": "symmetric",
    "noise_floor": "power_p20_lower_nonzero_frames_at_least_5",
    "subtraction": 0.75,
    "min_gain": 0.5,
    "epsilon": 1e-20,
    "smoothing": "frequency_121_edge",
    "quantization": "ties_even_saturate_s16",
}


def gains(power, active):
    """Exclude fully digital silence from the per-frequency order statistic."""
    import numpy as np

    eligible = power[active]
    if len(eligible) < 5:
        return np.ones_like(power)
    k = (len(eligible) - 1) // 5
    floor = np.partition(eligible, k, axis=0)[k]
    raw = 1 - RECIPE["subtraction"] * floor / np.maximum(power, RECIPE["epsilon"])
    bounded = np.sqrt(np.maximum(RECIPE["min_gain"] ** 2, raw))
    extended = np.pad(bounded, ((0, 0), (1, 1)), mode="edge")
    return (extended[:, :-2] + 2 * bounded + extended[:, 2:]) / 4


def overlap(x, *, unity=False):
    """The unity switch calibrates reconstruction in tests, outside the CLI."""
    import numpy as np

    n = len(x)
    extended = np.pad(x, (HOP, HOP + (-n) % HOP), mode="symmetric")
    frames = np.lib.stride_tricks.sliding_window_view(extended, FRAME)[::HOP]
    window = np.sin(np.pi * (np.arange(FRAME) + 0.5) / FRAME)
    spectrum = np.fft.rfft(frames * window, axis=1)
    if not unity:
        gain = gains(np.abs(spectrum) ** 2, np.any(frames != 0, axis=1))
        require(
            np.all((gain >= RECIPE["min_gain"]) & (gain <= 1)), "gain_out_of_bounds"
        )
        spectrum *= gain
    rebuilt = np.fft.irfft(spectrum, n=FRAME, axis=1) * window
    # Only the interior blocks belong to the crop. Every sample, including
    # the first and last, has exactly two contributions.
    sums = rebuilt[:-1, HOP:] + rebuilt[1:, :HOP]
    weight = window[HOP:] ** 2 + window[:HOP] ** 2
    return (sums / weight).reshape(-1)[:n]


def quantize(values):
    import numpy as np

    rounded = np.rint(values)
    require(np.isfinite(rounded).all(), "nonfinite_dsp")
    overflow = np.count_nonzero((rounded < -32768) | (rounded > 32767))
    pcm = np.clip(rounded, -32768, 32767).astype(np.int16).astype(np.float32)
    return pcm / 32768.0, int(overflow)


def prepare(pcm, arm):
    import numpy as np

    require(arm in ("neutral", "dn1"), "unknown_treatment")
    units = signal_views.pcm_units(pcm)
    require(
        len(units) <= MAX_SAMPLES and not np.any((pcm == 0) & np.signbit(pcm)),
        "noncanonical_input",
    )
    if arm == "neutral":
        return pcm.copy(), 0
    return quantize(overlap(units))


def describe(audio, overflow):
    # This filter has a time/frequency mask. There is no scalar level gain.
    stats = signal_views.levels(audio, 1.0)
    del stats["gain"]
    return stats | {"overflow_samples": overflow}
