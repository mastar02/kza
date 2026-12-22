"""AG350. Bind ordinary synthetic_capture output to one rendered BA1 pass.

The caller authenticates the bank, launch options and executable, and checks
new clipping against the original samples. The stream alone cannot prove
those facts. No labels, readings or later clips are used to choose a case.
"""

import math
import re

import numpy as np

from experiment import Invalid, require
from fresh_bank import to_wave
from hybrid_run import encode, sha
from name_cover import native_score
import profile_stage as stage
import voice_design_capture as capture

_BAD = (Invalid, *capture.BAD)


def _native(value):
    # synthetic_capture stores these f32s as JSON floats with their exact
    # promoted values. Never round a short decimal into matching a score.
    return (
        type(value) is float
        and math.copysign(1, value) > 0
        and native_score(value) == value
    )


def _bind(key, case, data, event):
    # cases_from checks the WAV digest even without a publication. Here the
    # header is fixed by the render contract, not the original bank's header.
    require(
        type(case) is dict
        and case["schema"] == "nexa-synthetic-v1"
        and case["split"] in ("tune", "holdout", "guard")
        and case["id"] == key
        and key.startswith(case["split"] + "-")
        and re.fullmatch(r"[A-Za-z0-9-]{1,96}", key)
        and type(case["samples"]) is int
        and type(data) is bytes
        and len(data) == 2 * case["samples"]
        and case["sha256"] == sha(to_wave(data)),
        "ag350_wave",
    )
    require(
        event["max_wake_ms"] <= float(np.finfo(np.float32).max)
        and all(_native(event[k]) for k in ("peak", "secondary", "max_wake_ms"))
        and all(_native(value) for tick in event["trace"] for value in tick),
        "ag350_levels",
    )
    if event["clips"]:
        samples = np.frombuffer(data, dtype="<i2").astype("<f4") / np.float32(32768)
        # Rust reports decision_rms, which can omit up to nine leading
        # frames. Its offset is not on the wire. Check every publication.
        for clip in event["clips"]:
            require(_native(clip["rms"]) and _native(clip["score"]), "ag350_clip")
            capture._clip_pcm(samples, clip)


def _validate(cases, raw, pcm):
    require(
        type(cases) is dict
        and cases
        and type(pcm) is dict
        and all(type(k) is str for group in (cases, pcm) for k in group)
        and list(cases) == list(pcm)
        and type(raw) is bytes,
        "ag350_order",
    )
    lines = raw.splitlines(keepends=True)
    require(
        len(lines) == len(cases)
        and all(line.endswith(b"\n") and b"\r" not in line for line in lines),
        "ag350_lines",
    )
    events = [stage.record(line, "ag350_json") for line in lines]
    # Exact native schema, acquisition order, .40 threshold, trace maxima,
    # counters, verifier eligibility, bounds, duration, cuts and tails.
    capture.native._capture(cases, events)
    result = dict(zip(cases, events, strict=True))
    for key, event in result.items():
        _bind(key, cases[key], pcm[key], event)
    return result


def validate(cases: dict, raw: bytes, pcm: dict[str, bytes]) -> dict:
    """Return intact events in the supplied acquisition order, including misses."""
    try:
        return _validate(cases, raw, pcm)
    except _BAD:
        pass
    del cases, raw, pcm
    raise Invalid("ag350_events") from None


def stable(event) -> str:
    """Hash one validated event, retaining cut, tail, verifier and all scores."""
    try:
        content = event.copy()
        del content["max_wake_ms"]
        content["trace"] = [[a, b] for a, b, _ in event["trace"]]
        content["clips"] = [
            {k: v for k, v in clip.items() if k != "shadow_ms"}
            for clip in event["clips"]
        ]
        return sha(encode(content))
    except _BAD:
        pass
    raise Invalid("ag350_stable") from None
