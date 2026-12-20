"""VN99-I. First unpadded synthetic VD86 intervals for blind readers.

Short and pause use the first component (native Silero VAD) of the sealed
FT97 activity pairs. They do not run FT56's VAD or use wake scores. Native
is the first recorded publication, with no inferred closure. Each slot and
each half-open interval survives even when several share the same f32le key.
Only the distinct crop arrays go to the reader.

Training overlap uses the WLA6 comparisons with WLA1 and WLA2, including
normalized references at unavailable positions. VD86 uses VoiceDesign.
Different generators, populations and dates do not establish independence.
"""

import hashlib
from pathlib import Path

import numpy as np

import boundary_trace as trace
import causal_inputs as causal
import causal_voice as voice
from experiment import Invalid, require
from hybrid_run import encode, sha
import onset_evidence as ft97
import profile_stage as store
from voice_design_capture import BAD
import whisper_edges_inputs as edges
import whisper_lateral_inputs as training

SUITE = "vd86"
VIEWS = causal.VIEWS
ACTIVITY_SOURCE = "ft97_native_silero"


class _Scope(tuple):
    """Unpack the four FT97 results and bind their in-memory content for reuse."""


def _binding(data):
    slots, events, activities, summary = data
    require(
        len(slots) == len(events) == len(activities) == ft97.COUNTS[SUITE],
        "vn99_grid",
    )
    digest = hashlib.sha256(encode(summary))
    for (case, wave, marks), event, activity in zip(
        slots, events, activities, strict=True
    ):
        if wave is not None:
            require(
                type(wave) is np.ndarray
                and wave.dtype.str == "<f4"
                and wave.dtype.metadata is None
                and wave.ndim == 1
                and wave.flags.c_contiguous
                and not wave.flags.writeable,
                "vn99_signal",
            )
        digest.update(
            encode(
                (case, marks, sha(wave) if wave is not None else None, event, activity)
            )
        )
    return digest.digest()


def _anchor(root, seal):
    info = store.private(root, folder=True)
    return (root, info.st_dev, info.st_ino, ft97._sealed(root / "ft97-vd86", seal))


def scope(root: Path, seal: str):
    """Authenticate both passes once. Keep this tuple intact for inputs()."""
    require(isinstance(root, Path), "vn99_root")
    try:
        before = _anchor(root, ft97.bank._pin(seal))
        raw = before[-1][1]
        index = store.record(raw, "vn99_summary")
        files = index["activity"]
        names = [s + ".jsonl" for s in ft97.SUITES[SUITE][1]]
        require(
            index["suite"] == SUITE
            and type(files) is dict
            and files.keys() == set(names),
            "vn99_suite",
        )
        # Canonical JSON sorts object keys. Use the actual FT97 pass order.
        pins = [files[k] for k in names]
        result = _Scope(ft97.verified(root, SUITE, index["seal"], pins, verify=seal))
        require(
            encode(result[3]) == raw and _anchor(root, seal) == before, "vn99_summary"
        )
        result.anchor = before
        result.seal = seal
        result.binding = _binding(result)
        return result
    except (OSError, *BAD):
        raise Invalid("vn99_source") from None


def _put(pcm, wave, span, *, native=False):
    start, end, closed = span
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= wave.size
        and start % voice.FRAME == 0,
        "vn99_bounds",
    )
    size = end - start
    if native:
        # A 5 s cap after a variable native prefix may end between frames.
        require(
            closed is None
            and 14 * trace.FRAME <= size <= 25 * trace.FRAME + trace._CAP
            and (
                size % trace.FRAME == 0
                or (
                    size >= trace.FRAME + trace._CAP
                    and (size - trace._CAP) % trace.FRAME == 0
                )
            ),
            "vn99_native",
        )
    else:
        require(
            type(closed) is bool
            and end % voice.FRAME == 0
            and size <= voice._LIMIT * voice.FRAME,
            "vn99_causal",
        )
    raw = wave[start:end].tobytes()
    key = sha(raw)
    if key in pcm:
        require(pcm[key].base == raw, "vn99_collision")
    else:
        pcm[key] = np.frombuffer(raw, dtype="<f4")
    return dict(start=start, end=end, key=key, closed=closed)


def _row(pcm, i, wave, event, activity):
    row = dict(slot=i, key=None, **dict.fromkeys(VIEWS))
    if wave is None:
        require(event is activity is None, "vn99_hole")
        return row
    voice._validate(wave)
    require(
        event["id"] == activity["id"] == ft97.fresh.audio.label(i)
        and event["sha256"] == activity["sha256"]
        and len(activity["activity"]) == event["frames"]
        and wave.size == event["frames"] * voice.FRAME,
        "vn99_link",
    )
    row["key"] = sha(wave)
    if event["clips"]:
        first = event["clips"][0]
        row["native"] = _put(
            pcm, wave, (first["start"], first["end"], None), native=True
        )
    scores = [vad for vad, _ in activity["activity"]]
    for name, (lead, quiet, keep) in causal.PRESETS.items():
        spans = voice.intervals(scores, lead=lead, quiet_frames=quiet, keep=keep)
        if spans:
            row[name] = _put(pcm, wave, spans[0])
    return row


def inputs(root: Path, scope_result):
    """Build inputs from scope() without reopening the synthesis or captures."""
    try:
        require(
            type(scope_result) is _Scope
            and root == scope_result.anchor[0]
            and _anchor(root, scope_result.seal) == scope_result.anchor,
            "vn99_scope",
        )
        slots, events, activities, _ = scope_result
        pcm, layout, cases = {}, [], []
        for i, ((case, wave, marks), event, activity) in enumerate(
            zip(slots, events, activities, strict=True)
        ):
            require(type(marks["slot"]) is int and marks["slot"] == i, "vn99_slot")
            layout.append(_row(pcm, i, wave, event, activity))
            cases.append(case)
        waves = [r["key"] for r in layout]
        overlap = edges._overlap(SUITE, cases, waves, layout, training._training(root))
        require(
            _binding(scope_result) == scope_result.binding
            and _anchor(root, scope_result.seal) == scope_result.anchor,
            "vn99_changed",
        )
        overlap.update(activity_source=ACTIVITY_SOURCE, independent_validation=False)
        return pcm, layout, overlap
    except (OSError, *BAD):
        raise Invalid("vn99_inputs") from None


def load(root: Path, seal: str):
    """Return unique PCM in slot/view order, all 1536 positions, and overlap."""
    return inputs(root, scope(root, seal))
