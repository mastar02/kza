"""Exact FJ1-R publication geometry, independent of recognizers and turn outcomes.

At 66584f34 journey/input.rs shifts only delayed living. array/feed.rs pushes
whole frames with no startup or EOF fill. Recording::into_utterance serializes
its own f32 samples. SharedShadow's 320 ms pads belong only to the verifier.
without_echo may replace matched frames with zeros and endpoint.remaining()
can shorten the last frame. No gap filling, echo repair, or reconstruction of
discontinuous pre-roll. A match only establishes the geometry of these bytes.
"""

from hashlib import sha256
from pathlib import Path
import re
import struct

import numpy as np

from corpus import FRAME, HZ
from experiment import Invalid, require
from sherpa_inputs import _Files

_ROOMS = ("escritorio", "living", "cocina", "hall")


def _tracks(root, case, scene):
    key, split, n = case["id"], case["split"], case["samples"]
    require(
        split in ("tune", "guard", "holdout")
        and re.fullmatch(rf"{split}-[0-9]-[0-9]{{3}}-[0-9]", key)
        and scene in ("solo", "delayed", "tie")
        and all(type(case[k]) is int for k in ("samples", "onset", "end"))
        and FRAME <= n <= 400_000
        and n % FRAME == 0
        and 0 <= case["onset"] < case["end"] <= n,
        "fj_crop_source",
    )
    # Reopen even on rows without deliveries. Use the same descriptor and SHA
    # checks as function_journey._inputs, decoding only this in-memory snapshot.
    raw = _Files().read(root / split / f"{key}.wav", case["sha256"])
    return _decode(raw, n, scene)


def _decode(raw, n, scene):
    """Reproduce only the three scheduled views from a verified WAV snapshot."""
    require(scene in ("solo", "delayed", "tie"), "fj_crop_source")
    header = struct.pack(
        "<4sI8sIHHIIHH4sI",
        b"RIFF",
        36 + 2 * n,
        b"WAVEfmt ",
        16,
        1,
        1,
        HZ,
        2 * HZ,
        2,
        16,
        b"data",
        2 * n,
    )
    require(len(raw) == 44 + 2 * n and raw[:44] == header, "fj_crop_wave")
    pcm = np.frombuffer(raw, dtype="<i2", offset=44).astype("<f4")
    pcm /= 32768
    tracks = {"escritorio": (pcm, 0)}
    if scene == "tie":
        tracks["living"] = tracks["escritorio"]
    elif scene == "delayed":
        delayed = np.zeros_like(pcm)
        # Scale in f32. Halving the signed integers would lose odd half-LSBs.
        delayed[FRAME:] = pcm[:-FRAME] * 0.5
        tracks["living"] = delayed, FRAME
    return tracks


def _missing(status):
    return dict(
        status=status,
        begin=None,
        end=None,
        leading_lost=None,
        trailing_lost=None,
        complete=False,
    )


def _match(case, body, tracks):
    room, n, pin = body["room"], body["samples"], body["pcm_sha256"]
    require(
        room in _ROOMS
        and type(n) is int
        and n > 0
        and type(body["rate"]) is int
        and body["rate"] == HZ
        and re.fullmatch("[0-9a-f]{64}", pin),
        "fj_crop_publication",
    )
    if n % FRAME:
        return _missing("unaligned")
    if room not in tracks:
        return _missing("absent")
    pcm, delay = tracks[room]
    begin = None
    for pos in range(0, len(pcm) - n + 1, FRAME):
        if sha256(pcm[pos : pos + n]).hexdigest() == pin:
            if begin is not None:
                return _missing("ambiguous")
            begin = pos
    if begin is None:
        return _missing("absent")

    end = begin + n
    # The reference shifts with the microphone. Do not clamp it to EOF:
    # a truncated tail is still missing even for the whole delayed track.
    left, right = case["onset"] + delay, case["end"] + delay
    leading = min(right - left, max(0, begin - left))
    trailing = min(right - left, max(0, right - end))
    return dict(
        status="unique",
        begin=begin,
        end=end,
        leading_lost=leading,
        trailing_lost=trailing,
        complete=leading == trailing == 0,
    )


def locate(root: Path, case: dict, row: dict) -> dict[int, dict]:
    """Map absolute event indices for all publication kinds on an authenticated BA1 case.

    Coordinates and losses are samples, intervals half-open. Lengths off the
    1280-sample grid yield unaligned. Absent means no signal was scheduled in
    that room or no aligned start matched. Only unique yields coordinates.
    """
    try:
        require(
            row["case"]["id"] == case["id"] and type(row["events"]) is list,
            "fj_crop_binding",
        )
        tracks = _tracks(root, case, row["case"]["scene"])
        return _intervals(case, row, tracks)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError):
        raise Invalid("fj_crop_invalid") from None


def _intervals(case, row, tracks):
    result = {}
    for index, event in enumerate(row["events"]):
        require(type(event["event"]) is str, "fj_crop_event")
        if event["event"] == "publication":
            result[index] = _match(case, event["body"], tracks)
    return result
