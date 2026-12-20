"""LP156-I. Return a complete, pinned LP154 stream for synthetic replay.

Use sealed_stream() for transport. The bytes contain PCM and acoustic scores,
without labels, identifiers, timings, text, wake decisions or authorization.
The two lower-level test helpers do not bind a stream to a reference digest.
"""

from collections.abc import Iterator
import math
import os
from pathlib import Path
import struct

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import onset_evidence as ft97
import sherpa_score
import voice_design_matrix
import voice_design_mix as mix

__all__ = ("sealed_stream",)

_HEADER = struct.Struct("<8sII")
_CASE = struct.Struct("<II")
_FRAME = struct.Struct("<4f")
_LIMIT = {"ba1": 400_000 // 1280, "vd54": mix.LIMIT, "vd86": mix.LIMIT}
_BAD = (*ft97.prefix.capture.BAD, struct.error, OSError)
_HOLES = {
    "ba1": (),
    "vd54": (90, 91, 144, 145),
    "vd86": (*range(160, 164), *range(504, 508)),
}
# Replayed on FT97 d11eea34 with LP154-I at 9a648402. These are pins of
# complete wire bytes, independent of the caller's external FT97 summary pin.
_STREAMS = {
    "ba1": (
        404_346_336,
        "963cf00b5672dbd0e47a41cea7e52a8ebadc775974655cfd945d817c43e95448",
    ),
    "vd54": (
        83_922_832,
        "70333a31d46e4b67fc50f432a95d8419a472d64c5e5fae597381512eacf23386",
    ),
    "vd86": (
        549_802_768,
        "4fb69b0b271134ca9b92a7253515c9e0b8e6e5ef058e99b03d653b3c490158c9",
    ),
}
# VD54-C marks plus VD54-D's binding and replica diagnostics. FT97
# reconstructs the values. Reduced synthetic fixtures omit some diagnostics.
_VD54_MARKS = frozenset(
    """profile samples phase onset end active_onset active_end active_blocks
    room_end tail_frames tail_shortened tail_missing_frames raw_samples raw_sha256
    raw_rms raw_peak raw_over direct_gain direct_rms peak_limited noise_rms
    mixed_rms mixed_peak clipped pcm_sha256 native_status status stop wav sha256
    native_diverged pcm_diverged status_changed""".split()
)


def _holes(slots):
    return tuple(i for i, (_, pcm, _) in enumerate(slots) if pcm is None)


def verified(root: Path, suite: str, pin: str):
    """Reconstruct FT97 against its pin. Returns mutable in-memory test data."""
    require(
        type(suite) is str and suite in _LIMIT and isinstance(root, Path), "lp154_suite"
    )
    try:
        ft97.bank._pin(pin)
        state = ft97.store.private(root, folder=True)
        folder = root / ("ft97-" + suite)
        prior = ft97._sealed(folder, pin)
        summary = ft97.store.record(prior[1], "lp154_summary")
        names = [stem + ".jsonl" for stem in ft97.SUITES[suite][1]]
        require(
            type(summary) is dict
            and summary["schema"] == "nexa-synthetic-ft97-v1"
            and summary["suite"] == suite
            and summary["synthetic_only"] is True
            and summary["production_authorized_by_report"] is False
            and type(summary["activity"]) is dict
            and summary["activity"].keys() == set(names),
            "lp154_summary",
        )
        # Canonical JSON sorts keys. Rust's BA1 schedule starts with tune.
        activity = [ft97.bank._pin(summary["activity"][k]) for k in names]
        seal = ft97.bank._pin(summary["seal"])
        result = ft97.verified(root, suite, seal, activity, verify=pin)
        require(
            encode(result[3]) == prior[1]
            and prior == ft97._sealed(folder, pin)
            and os.path.samestat(state, ft97.store.private(root, folder=True)),
            "lp154_changed",
        )
        return result
    except _BAD:
        raise Invalid("lp154_input") from None


def _aliases(suite, slots):
    """Bind position independently of the labels supplied in the two traces."""
    if suite == "vd86":
        ft97.fresh.detection._grid([(c, m, x) for c, x, m in slots])
        return [ft97.fresh.audio.label(i) for i in range(len(slots))]
    aliases = []
    if suite == "ba1":
        grid = (
            (split, key, spec)
            for split in ft97.prefix.SPLITS
            for key, spec in sherpa_score._grid(split)
        )
        for (case, pcm, marks), (split, key, spec) in zip(slots, grid, strict=True):
            require(
                pcm is not None
                and type(marks) is dict
                and (marks is case or encode(marks) == encode(case))
                and case["split"] == split
                and case["id"] == key
                and (case["voice"], case["text"], case["expected"], case["profile"])
                == spec,
                "lp154_ba1",
            )
            ft97.prefix.measure.check_case(key, case)
            annotation = ft97.prefix.inputs.fj._annotation(case)
            require(all(case[k] == v for k, v in annotation.items()), "lp154_labels")
            aliases.append(key)
    else:
        matrix = voice_design_matrix.cases()
        for i, (case, pcm, m) in enumerate(slots):
            profile = mix.PROFILES[i % 2]
            require(encode(case) == encode(matrix[i // 2]), "lp154_vd54")
            if pcm is None:
                require(m is None, "lp154_hole")
            else:
                require(type(m) is dict and m.keys() <= _VD54_MARKS, "lp154_vd54")
                ft97.bank._pin(m["pcm_sha256"])
                require(
                    m["status"] == "ok"
                    and m["profile"] == profile
                    and m["wav"] == f"forward-{case['id']}-{profile}.wav"
                    and type(m["active_onset"]) is type(m["active_end"]) is int
                    and m["onset"] <= m["active_onset"] < m["active_end"] <= m["end"],
                    "lp154_vd54",
                )
            aliases.append(ft97.adapter.label(i))
        require(_holes(slots) == _HOLES["vd54"], "lp154_twins")
    return aliases


def _block(i, key, pcm, marks, event, activity):
    require(
        type(event) is type(activity) is dict
        and activity.keys() == {"id", "sha256", "activity"}
        and activity["id"] == event["id"] == key
        and all(type(marks[k]) is int for k in ("onset", "end", "samples"))
        and 0 <= marks["onset"] < marks["end"] <= marks["samples"],
        "lp154_binding",
    )
    capture = ft97.prefix.capture
    capture.native._capture({key: marks}, [event])
    require(event["max_wake_ms"] <= float(np.finfo(np.float32).max), "lp154_clock")
    # A read-only view can still have a writable owner. Bind RMS and WAV
    # fingerprints to the same private snapshot used for the emitted codes.
    x = np.frombuffer(pcm.tobytes(), dtype="<f4")
    ft97._levels(x, marks, event, activity)
    for clip in event["clips"]:
        capture._clip_pcm(x, clip)
    rows = bytearray(_CASE.pack(i, event["frames"]))
    for (vad, rms), (primary, secondary, _) in zip(
        activity["activity"], event["trace"], strict=True
    ):
        # The third trace field is elapsed time. The historical producer
        # already mapped an absent additional score to zero. Reject nulls.
        # Native capture checks bounds and maxima. FT97 checks the exact
        # activity pair and RMS sign. Reject lossy wake casts and negative
        # zeros before packing the remaining probabilities.
        require(
            math.copysign(1, vad) > 0
            and all(
                type(score) is float
                and math.copysign(1, score) > 0
                and ft97.gate.f32(score) == score
                for score in (primary, secondary)
            ),
            "lp154_score",
        )
        rows.extend(_FRAME.pack(vad, rms, primary, secondary))
    rows.extend((x * 32768).astype("<i2").tobytes())
    return bytes(rows)


def blocks(suite: str, slots, events, activities) -> Iterator[bytes]:
    """Pack test inputs eagerly. Structural checks cannot establish provenance."""
    require(type(suite) is str and suite in _LIMIT, "lp154_suite")
    try:
        require(
            all(
                type(xs) is list and len(xs) == ft97.COUNTS[suite]
                for xs in (slots, events, activities)
            )
            and all(
                type(slot) is tuple and len(slot) == 3 and type(slot[0]) is dict
                for slot in slots
            ),
            "lp154_population",
        )
        for _, pcm, _ in slots:
            if pcm is not None:
                require(
                    type(pcm) is np.ndarray
                    and pcm.dtype == np.dtype("<f4")
                    and pcm.ndim == 1
                    and pcm.flags.c_contiguous
                    and not pcm.flags.writeable
                    and 0 < pcm.size <= _LIMIT[suite] * 1280
                    and pcm.size % 1280 == 0,
                    "lp154_pcm",
                )
        aliases = _aliases(suite, slots)
        parts = [b""]
        for i, (key, (_, pcm, marks), event, activity) in enumerate(
            zip(aliases, slots, events, activities, strict=True)
        ):
            if pcm is None:
                require(event is None and activity is None, "lp154_hole")
                continue
            parts.append(_block(i, key, pcm, marks, event, activity))
        parts[0] = _HEADER.pack(b"LP154v1\0", len(slots), len(parts) - 1)
        return iter(parts)
    except _BAD:
        raise Invalid("lp154_frames") from None


def sealed_stream(root: Path, suite: str, pin: str) -> bytes:
    """Authenticate FT97 and the complete wire image before releasing any byte."""
    try:
        slots, events, activities, _ = verified(root, suite, pin)
        require(
            type(slots) is list
            and len(slots) == ft97.COUNTS[suite]
            and _holes(slots) == _HOLES[suite],
            "lp156_slots",
        )
        frozen = blocks(suite, slots, events, activities)
        del slots, events, activities
        wire = b"".join(frozen)
        size, digest = _STREAMS[suite]
        require(len(wire) == size and sha(wire) == digest, "lp156_digest")
        return wire
    except (Invalid, *_BAD):
        # The consumer only needs a fixed rejection. Do not attach the
        # original exception, which may contain a path or a malformed value.
        pass
    raise Invalid("lp156_stream")
