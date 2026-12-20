"""VD54-Z. Matched, offline border contrasts for the first published interval.

Each slot contributes all nine views or none. The common 160 ms front margin
and 7 s cap apply even to the baseline, shorter pad and rear pad. No future
audio is required. Neither activity marks nor transcript labels select PCM.
This experiment never changes a capture, veto or admission decision.
"""

import numpy as np

from experiment import require
from hybrid_run import sha
import voice_design_mix as mix
import voice_design_pass as vd

VIEWS = (
    "a",
    "pre",
    "pre_zero",
    "post_silence",
    "pre_last",
    "pre_floor",
    "pre_noise",
    "sandwich",
    "pre_short",
)
FRAME = mix.FRAME
MARGIN = 2 * FRAME


def _floor(case, profile, wave, marks):
    """Rebuild the synthetic noise alone on the original full-wave clock."""
    seed = case.get("seed")
    native = marks.get("raw_samples")
    require(
        type(seed) is int
        and 0 <= seed < 2**31
        and profile in mix.PROFILES
        and profile == marks.get("profile")
        and type(native) is int
        and 0 < native <= mix.MAX_FRAMES * mix.NATIVE_FRAME
        and native % mix.NATIVE_FRAME == 0,
        "vd54z_source",
    )
    phase = (seed % 4) * mix.BLOCK
    start = mix.LEAD * FRAME + phase
    end = start + (native // mix.NATIVE_FRAME) * FRAME
    echo = mix.ECHOES[-1][0] * (mix.HZ // 1000) if profile == "far" else 0
    stop = end + echo
    n = min(mix.LIMIT, (end + FRAME - 1) // FRAME + mix.TAIL) * FRAME
    require(
        wave.size == n == marks.get("samples")
        and marks.get("phase") == phase
        and marks.get("onset") == start
        and marks.get("end") == end
        and marks.get("room_end") == stop
        and stop < n,
        "vd54z_clock",
    )
    units = wave * np.float32(32768)
    codes = units.astype("<i2")
    require(
        units.tobytes() == codes.astype("<f4").tobytes()
        and sha(codes) == marks.get("pcm_sha256"),
        "vd54z_codes",
    )
    # Centering and level both depend on n. Quantize the full background
    # exactly once, never subtract a quantized estimate from the mixed PCM.
    noise = mix._background(seed, n, mix.LEVELS[profile][1])
    floor = mix._quantize(noise).astype("<f4") * np.float32(1 / 32768)
    require(
        floor[:start].tobytes() == wave[:start].tobytes()
        and floor[stop:].tobytes() == wave[stop:].tobytes(),
        "vd54z_floor",
    )
    return floor


def _bounds(row, size):
    require(type(row) is dict and type(row.get("clips")) is list, "vd54z_event")
    if not row["clips"]:
        return None
    clip = row["clips"][0]
    require(type(clip) is dict, "vd54z_clip")
    lo, hi = clip.get("start"), clip.get("end")
    require(
        type(lo) is type(hi) is int
        and 0 <= lo < hi <= size
        and lo % FRAME == 0
        and hi - lo <= vd.CAPTURE_LIMIT,
        "vd54z_bounds",
    )
    return lo, hi


def _signals(wave, floor, lo, hi):
    clip = wave[lo:hi]
    blank = np.zeros(FRAME, dtype="<f4")
    return (
        clip,
        wave[lo - MARGIN : hi],
        np.pad(clip, (MARGIN, 0)),
        np.pad(clip, (0, MARGIN)),
        np.concatenate((blank, wave[lo - FRAME : hi])),
        np.concatenate((blank, floor[lo - FRAME : lo], clip)),
        np.concatenate((floor[lo - MARGIN : lo], clip)),
        np.pad(clip, FRAME),
        np.pad(clip, (FRAME, 0)),
    )


def matrix(inv):
    """Return unique frozen f32le PCM in slot/view order and 480 keys per view."""
    require(len(inv.arms) == 2, "vd54z_arms")
    _, core = vd.matrix(inv, False)
    require(core["a"] == core["b"], "vd54z_arms")
    pcm = {}
    views = {name: [None] * vd.SLOTS for name in VIEWS}
    for i, (slot, a, b) in enumerate(zip(inv.slots, *inv.arms, strict=True)):
        case, _, profile, wave, marks = slot
        whole, first = core["whole"][i], core["a"][i]
        if wave is None:
            require(
                marks.get("status") != "ok"
                and all(v is None for v in (whole, first, a, b)),
                "vd54z_unavailable",
            )
            continue
        require(
            marks.get("status") == "ok"
            and type(wave) is np.ndarray
            and wave.dtype == np.dtype("<f4")
            and wave.ndim == 1
            and wave.flags.c_contiguous
            and not wave.flags.writeable
            and sha(wave) == whole,
            "vd54z_wave",
        )
        bounds = _bounds(a, wave.size)
        require(bounds == _bounds(b, wave.size), "vd54z_arms")
        if bounds is None:
            require(first is None, "vd54z_unpublished")
            continue
        lo, hi = bounds
        require(sha(wave[lo:hi]) == first, "vd54z_crop")
        if lo < MARGIN or hi - lo + MARGIN > vd.CAPTURE_LIMIT:
            continue
        floor = _floor(case, profile, wave, marks)
        for name, signal in zip(VIEWS, _signals(wave, floor, lo, hi), strict=True):
            # Isolate each interval, including slices of the original WAV.
            # A decoder cannot expose its neighbours or thaw a mutable owner.
            frozen = np.frombuffer(signal.tobytes(), dtype="<f4")
            views[name][i] = vd._add(pcm, frozen)
    require(pcm, "vd54z_empty")
    return pcm, views
