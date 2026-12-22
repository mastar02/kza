"""CV163. Pin a left-extension comparison to the same LP159-Q native clips.

The score clock counts complete activity frames supplied to the selector,
not inference cost or a wall-clock delay. Geometry under early_proposed
includes all exploratory spans. Its early_overflow subset exceeds the CT2
limit and contributes only the original native span to the early reader.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

import causal_leading as lead
import causal_overlay as cv
import causal_voice as voice
import ct2_reads
from experiment import require
from hybrid_run import encode, sha
import sealed_replay as replay

PLAN = "3270caa134c4de9881c4281f0e288e694d48797a2ace0599285a677850235320"
OVERLAY = "e457e7b4d3c6e83ccab4c030f183876572a4772b"
CT2_READS = "1cded26637dcc379437457fc94656e1fb032648987c2027b445bd247f2678979"
PINS = {
    "ba1": "5817dedc8a60e2c008d375f56185b56b7914e12404c8a452b90994cc877ca2c5",
    "vd54": "7f2f706b8d5f6142f1f86b2a9e62027169343941af23efac17600ecd9045052b",
    "vd86": "58e1728678fba873805b7e7576a25536f3c12dcd992da9bf32ee21de0c3f05c1",
}
VIEWS = ("native", "early", "bounded")
LIMIT = 112_000


def _scope(root, suite):
    require(type(suite) is str and suite in PINS, "cv163_suite")
    lab = Path(__file__).resolve().parent
    require(
        lab == replay.LAB
        and getattr(cv, "replay", None) is replay
        and replay.exp.digest(lab / "CAUSAL_LEADING.md") == PLAN
        and Path(lead.__file__).resolve() == lab / "causal_leading.py"
        and lead.sealed_wire is cv.observer.sealed_wire is replay.wire
        and lead.attach is cv.observer.attach
        and type(lead.FRAME) is int
        and lead.FRAME == cv.observer.FRAME == voice.FRAME == replay.wire.FRAME == 1280
        and Path(voice.__file__).resolve() == replay.exp.LAB / "causal_voice.py"
        and sys.modules.get("ct2_reads") is ct2_reads
        and Path(ct2_reads.__file__).resolve() == replay.exp.LAB / "ct2_reads.py",
        "cv163_source",
    )
    reads = replay.exp.digest(replay.exp.LAB / "ct2_reads.py")
    require(reads == CT2_READS, "cv163_reads")
    state = replay.store.private(root, folder=True)
    source, analysis = cv._identity()
    ft = replay.PINS[suite]
    name, pin = cv.BANKS[suite]
    archive = replay.ft97.bank._snapshot(root / ("ft97-" + suite))
    capture = replay.ft97.bank._snapshot(replay._path(root, name))
    stamp, raw = replay.ft97._sealed(root / ("cv162-" + suite), PINS[suite])
    before = replay.store.record(raw, "cv163_overlay")
    require(
        before["schema"] == "nexa-synthetic-cv162-v1"
        and before["suite"] == suite
        and before["synthetic_only"] is True
        and before["production_authorized_by_report"] is False
        and before["ft97"] == ft
        and before["capture"] == pin
        and before["protocol"] == cv.PLAN
        and encode(before["sources"]) == encode(dict(source, driver=OVERLAY))
        and before["analysis"] == analysis
        and (before["native_target"]["git"], before["native_target"]["sha256"])
        == cv.TARGET,
        "cv163_origin",
    )
    metadata = dict(
        source=source,
        protocol=PLAN,
        suite=suite,
        ft97=ft,
        capture=pin,
        overlay=PINS[suite],
        target=before["native_target"],
        script_sha256=replay.exp.digest(Path(__file__)),
        observer_sha256=replay.exp.digest(Path(lead.__file__)),
        ct2_reads_sha256=reads,
        synthetic_only=before["synthetic_only"],
        production_authorized_by_report=before["production_authorized_by_report"],
    )
    return (state.st_dev, state.st_ino, archive, capture, stamp), metadata


def _selection(row, activity, clip):
    require(
        type(row["frames"]) is int
        and type(activity) is dict
        and len(activity["activity"]) == row["frames"],
        "cv163_alignment",
    )
    # Count actual tape reads. Check their right edges independently against
    # the exact sample boundary, including clips that end halfway through a frame.
    end = 0 if clip is None else clip["end"]
    scores = []
    extra = 0
    for i in range(end // lead.FRAME):
        vad, _ = activity["activity"][i]
        scores.append(vad)
        extra += int((i + 1) * replay.wire.FRAME > end)
    require(extra == 0 and len(scores) == end // replay.wire.FRAME, "cv163_clock")
    clock = dict(score_frames_observed=len(scores), extra_frames_observed=extra)
    starts = lead.choose(scores, None if clip is None else clip.copy())
    require(type(starts) is dict and tuple(starts) == VIEWS, "cv163_choices")
    if clip is None:
        require(all(v is None for v in starts.values()), "cv163_created")
        return starts, clock
    a, b = clip["start"], clip["end"]
    e, t = starts["early"], starts["bounded"]
    require(
        all(type(i) is int and i % lead.FRAME == 0 for i in starts.values())
        and 0 <= e <= t <= a == starts["native"] < b
        and b - a <= LIMIT
        and t in (e, a)
        and b - t <= LIMIT
        and (
            t == a
            or (
                a - t <= 6 * lead.FRAME
                and clip["kind"] == 1
                and clip["solo"]
                and not clip["ambiguous"]
                and not clip["leading_speech_cut"]
                and clip["parent"] is None
                and (b - a > 64000 or b - t <= 64000)
            )
        ),
        "cv163_policy",
    )
    return starts, clock


def _put(pcm, wave, a, b):
    raw = wave[a:b].tobytes()
    key = sha(raw)
    if key in pcm:
        require(pcm[key].base == raw, "cv163_collision")
    else:
        pcm[key] = np.frombuffer(raw, dtype="<f4")
        ct2_reads._signal(key, pcm[key])
    return dict(start=a, end=b, closed=None, key=key)


def _coverage(first, marks, base, a):
    expanded = cv.join._published(dict(first, start=a), marks)
    delta = expanded["samples"] - base["samples"]
    inside = expanded["covered_samples"] - base["covered_samples"]
    require(
        0 <= inside <= delta
        and expanded["lost_end_samples"] == base["lost_end_samples"]
        and expanded["veto"] == base["veto"]
        and (not base["complete"] or expanded["complete"]),
        "cv163_drift",
    )
    c = dict(
        changed=int(delta > 0),
        added_samples=delta,
        restored_samples=inside,
        outside_samples=delta - inside,
        gained_complete=int(expanded["complete"] and not base["complete"]),
        gained_onset=int(expanded["onset_covered"] and not base["onset_covered"]),
    )
    c.update(
        {
            k: int(expanded[k])
            for k in (
                "samples",
                "covered_samples",
                "onset_covered",
                "veto",
                "complete",
                "complete_no_cut",
                "incomplete_no_cut",
                "late",
                "early_end",
                "disjoint",
            )
        }
    )
    return c


def _row(i, slot, row, activity, pcm):
    _, wave, marks = slot
    entry = dict(slot=i, key=None, clip=None, **dict.fromkeys(VIEWS))
    counts = Counter(scheduled=1)
    if wave is None:
        require(row is activity is None, "cv163_hole")
        counts["unavailable"] = 1
        return entry, counts
    require(
        type(row) is dict
        and type(row["i"]) is int
        and row["i"] == i
        and type(row["arms"]) is list
        and len(row["arms"]) == 2
        and row["arms"][0]["enabled"] is False
        and row["arms"][1]["enabled"] is True
        and type(wave) is np.ndarray
        and wave.dtype.str == "<f4"
        and not wave.flags.writeable
        and wave.ndim == 1
        and wave.size == marks["samples"] == row["frames"] * lead.FRAME,
        "cv163_slot",
    )
    entry["key"] = sha(wave)
    arm = row["arms"][1]
    clips = arm["clips"]
    require(
        type(clips) is list
        and type(arm["published"]) is int
        and len(clips) == arm["published"],
        "cv163_count",
    )
    first = clips[0] if clips else None
    if clips:
        replay.wire._clip(first, row["frames"])
    starts, clock = _selection(row, activity, first)
    counts.update(clock)
    counts["observed"] = 1
    if first is None:
        counts["no_publication"] = 1
        return entry, counts
    overflow = first["end"] - starts["early"] > LIMIT
    counts.update(
        published=1,
        extra_publication=int(len(clips) > 1),
        early_overflow=int(overflow),
        veto=int(first["leading_speech_cut"]),
        secondary=int(first["kind"] == 5),
    )
    entry["clip"] = first.copy()
    base = cv.join._published(first, marks)
    for view, a in starts.items():
        if view == "early" and overflow:
            a = first["start"]
        entry[view] = _put(pcm, wave, a, first["end"])
        c = _coverage(first, marks, base, a)
        if view == "early":
            proposed = _coverage(first, marks, base, starts["early"]) if overflow else c
            counts.update({"early_proposed_" + k: v for k, v in proposed.items()})
            counts.update(
                {
                    "early_overflow_" + k: v if overflow else 0
                    for k, v in proposed.items()
                }
            )
        counts.update({view + "_" + k: v for k, v in c.items()})
    return entry, counts


def _assemble(suite, slots, rows, activities):
    require(
        all(
            type(x) is list and len(x) == replay.ft97.COUNTS[suite]
            for x in (slots, rows, activities)
        ),
        "cv163_population",
    )
    pcm, layout, groups = {}, [], defaultdict(Counter)
    for i, (slot, row, activity) in enumerate(
        zip(slots, rows, activities, strict=True)
    ):
        item, counts = _row(i, slot, row, activity, pcm)
        layout.append(item)
        for k in replay.ft97._groups(suite, i, slot):
            groups[k].update(counts)
    require(
        groups["all"]["scheduled"] == len(slots) and 0 < len(pcm) <= 4608,
        "cv163_population",
    )
    return pcm, layout, dict(groups)


def inventory(root, suite):
    before, meta = _scope(root, suite)
    slots, events, activities, _ = replay.frames.verified(root, suite, meta["ft97"])
    require(replay.frames._holes(slots) == replay.frames._HOLES[suite], "cv163_holes")
    stream = b"".join(replay.frames.blocks(suite, slots, events, activities))
    require((len(stream), sha(stream)) == replay.frames._STREAMS[suite], "cv163_frames")
    packet = replay.wire.layout(stream)
    base = replay._base(suite, dict(meta["source"], driver=cv.CAPTURE), stream)
    del stream, events
    feed = replay._path(root, cv.BANKS[suite][0])
    target, rows, stamp = replay._read(feed, meta["capture"], base, packet)
    require(target == meta["target"] and stamp == before[3], "cv163_capture")
    pcm, layout, groups = _assemble(suite, slots, rows, activities)
    extra = groups["all"].get("extra_frames_observed")
    observed = groups["all"].get("score_frames_observed")
    require(
        type(extra) is type(observed) is int
        and extra == 0
        and observed
        == sum(
            r["clip"]["end"] // replay.wire.FRAME
            for r in layout
            if r["clip"] is not None
        ),
        "cv163_clock",
    )
    columns = dict(
        views=list(VIEWS),
        slots=len(slots),
        unique=len(pcm),
        layout_sha256=sha(encode(layout)),
        order_sha256=sha(encode(list(pcm))),
        groups=groups,
        score_frames_observed=observed,
        extra_frames_observed=extra,
    )
    require((before, meta) == _scope(root, suite), "cv163_changed")
    return (before, meta), columns, (slots, pcm, layout)
