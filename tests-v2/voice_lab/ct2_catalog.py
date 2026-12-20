"""WT102-I. First unpadded intervals of three sealed synthetic FT97 banks.

Native is the first FT85 af publication (BA1/VD54), or VD86's first native
publication. Short and pause always use FT97's recorded native Silero VAD,
never wake scores, labels, the extended FT85 arm or a fresh VAD inference.
Keep open, partial and absent positions. Only the reader's PCM is deduplicated.

VD86 delegates to VN99-I, including its overlap metadata. BA1 and VD54 keep
the WLA6 overlap schema. To compare with WLA6, project each layout row onto
VIEWS and combine the keys by first occurrence in BA1 then VD54. WLA6 used
other capture and activity receipts. Matching recipes or digests of individual
clips do not imply identical catalogs, readers or independent validation.
"""

import os
from pathlib import Path

import causal_inputs as causal
import causal_voice as voice
from experiment import Invalid, require
import fresh_intervals as fresh
from hybrid_run import encode, sha
import onset_evidence as ft97
from voice_design_capture import BAD
import whisper_edges_inputs as edges
import whisper_lateral_inputs as training

ACTIVITY_SOURCE = fresh.ACTIVITY_SOURCE
VIEWS = causal.VIEWS


def _row(pcm, suite, i, slot, event, activity):
    case, wave, marks = slot
    row = dict(slot=i, key=None, **dict.fromkeys(VIEWS))
    if wave is None:
        require(suite == "vd54" and marks is event is activity is None, "wt102i_hole")
        return row
    voice._validate(wave)
    expected = case["id"] if suite == "ba1" else ft97.adapter.label(i)
    require(
        not wave.flags.writeable
        and wave.dtype.metadata is None
        and event["id"] == activity["id"] == expected
        and event["sha256"] == activity["sha256"] == marks["sha256"]
        and type(event["frames"]) is int
        and len(activity["activity"]) == event["frames"]
        and wave.size == marks["samples"] == event["frames"] * voice.FRAME
        and type(event["clips"]) is list,
        "wt102i_link",
    )
    row["key"] = sha(wave)
    if event["clips"]:
        first = event["clips"][0]
        require(type(first["kind"]) is int and first["kind"] in (1, 5), "wt102i_kind")
        row["native"] = fresh._put(
            pcm, wave, (first["start"], first["end"], None), native=True
        )
    # FT97 binds the VAD trace to this wave and checks the RMS against the
    # actual samples. Only the first component is a VAD score.
    scores = [vad for vad, _ in activity["activity"]]
    for name, (lead, quiet, keep) in causal.PRESETS.items():
        parts = voice.intervals(scores, lead=lead, quiet_frames=quiet, keep=keep)
        if parts:
            row[name] = fresh._put(pcm, wave, parts[0])
    return row


def _prefix(root, suite, pin):
    state = ft97.store.private(root, folder=True)
    folder = root / ("ft97-" + suite)
    before, raw = ft97._sealed(folder, pin)
    index = ft97.store.record(raw, "wt102i_summary")
    files = index.get("activity")
    # BA1 is tune, holdout, guard. Sorted JSON keys are not the execution order.
    names = [name + ".jsonl" for name in ft97.SUITES[suite][1]]
    require(
        index.get("suite") == suite
        and "seal" in index
        and type(files) is dict
        and files.keys() == set(names),
        "wt102i_schedule",
    )
    slots, events, activities, summary = ft97.verified(
        root, suite, index["seal"], [files[k] for k in names], verify=pin
    )
    require(
        len(slots) == len(events) == len(activities) == ft97.COUNTS[suite]
        and encode(summary) == raw,
        "wt102i_replay",
    )
    pcm = {}
    layout = [
        _row(pcm, suite, i, slot, event, activity)
        for i, (slot, event, activity) in enumerate(
            zip(slots, events, activities, strict=True)
        )
    ]
    overlap = edges._overlap(
        suite,
        [s[0] for s in slots],
        [r["key"] for r in layout],
        layout,
        training._training(root),
    )
    require(
        os.path.samestat(state, ft97.store.private(root, folder=True))
        and (before, raw) == ft97._sealed(folder, pin),
        "wt102i_changed",
    )
    return slots, pcm, layout, overlap


def load(root: Path, suite: str, baseline: str):
    """Return all FT97 slots, immutable f32le PCM, per-slot layout and overlaps."""
    require(
        isinstance(root, Path)
        and type(suite) is str
        and suite in ("ba1", "vd54", "vd86"),
        "wt102i_suite",
    )
    require(
        VIEWS == edges.VIEWS == fresh.VIEWS and tuple(causal.PRESETS) == VIEWS[1:],
        "wt102i_recipe",
    )
    pin = ft97.bank._pin(baseline)
    try:
        if suite == "vd86":
            scope = fresh.scope(root, pin)
            return scope[0], *fresh.inputs(root, scope)
        return _prefix(root, suite, pin)
    except (OSError, *BAD):
        raise Invalid("wt102i_inputs") from None
