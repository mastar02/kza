"""SI1. Paired diagnostics over externally verified, synthetic one-phrase WAVs."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import island_reads_inputs as frozen
import island_reads_score as lexical
import light_losses_inputs as native
import measure
import rate_views as rate
import sherpa_score as sm
import speech_islands_stream as stream
import word_context_score as word
from corpus import FRAME, HZ
from experiment import Invalid, require

NATIVE = ("cur", "h90")
ISLANDS = ("speech", "named")
REASONS = ("initial", "absent", "late", "prefix_short", "prefix_collision")
CONTROL_TAGS = (*sm.CONTROL_TAGS, "addressed", "with_name", "without_name")
QUALITY = (
    "published",
    "first_contact",
    "first_whole",
    "exact_request",
    "initial_nexa",
    "named_direction",
    "named_verb",
)
REPEATS = (
    "multiple_clips",
    "multiple_contacts",
    "repeated_text",
    "repeated_name",
    "repeated_named_switch",
)
COVERAGE = (
    "published",
    "no_read",
    "first_contact",
    "first_whole",
    "first_partial",
    "first_outside",
    "any_contact",
    "any_whole",
    "clips",
    "extra_clips",
    "outside_clips",
    *REPEATS,
)
REQUEST_FLAGS = (
    "exact_request",
    "initial_nexa",
    "named_verb",
    "named_direction",
    "opposite",
    "verb_absent",
    "multiple_verbs",
)
CONTROL_FLAGS = (
    *lexical.LEXICAL,
    "initial_nexa_without_address",
    "invented_name",
    "exposed",
    "negation_lost",
    "negation_dropped",
)
RISK = (
    "opposite",
    "verb_absent",
    "multiple_verbs",
    "any_opposite",
    "any_verb_absent",
    "any_multiple_verbs",
    *REPEATS,
    "extra_clips",
)
CONTROL_RISK = (
    "published",
    "any_contact",
    *REPEATS,
    "extra_clips",
    "clips_exposed",
    "later_exposure_only",
    *("any_" + k for k in CONTROL_FLAGS),
)


@dataclass(frozen=True, slots=True)
class _Clip:
    start: int
    end: int
    decided: int | None  # Exclusive number of observed frames, islands only.
    row: dict


def _manifest(cases):
    require(type(cases) is dict, "invalid_manifest")
    bank = {348: "tune", 576: "guard", 280: "holdout"}.get(len(cases))
    require(bank, "unknown_synthetic_grid")
    grid = dict(sm._grid(bank))
    require(list(grid) == list(cases), "wrong_manifest_order")
    seen = set()
    for key, case in cases.items():
        sm._validate_case(case, key, bank, grid[key])
        require(
            case["sha256"] not in seen and case["samples"] % FRAME == 0, "wrong_wave"
        )
        seen.add(case["sha256"])
    return bank


def _cut(decision, previous, frames):
    require(
        type(decision) is stream.Decision and type(decision.cut) is stream.Cut,
        "invalid_decision",
    )
    c = decision.cut
    require(
        type(decision.reason) is str
        and decision.reason in REASONS
        and all(
            type(v) is int for v in (c.start, c.end, c.onset, c.decided, c.quiet_before)
        )
        and previous <= c.onset < c.end <= c.decided <= frames
        and c.quiet_before == min(c.onset, stream.SETTLE)
        and c.start == c.onset - min(c.quiet_before, stream.PREFIX)
        and c.end - c.onset >= stream.MIN_VOICE + stream.TRAILING
        and c.end - c.start <= stream.MAX_LENGTH
        and c.decided == c.end + stream.SETTLE - stream.TRAILING
        and (decision.reason == "prefix_short") == (c.quiet_before < stream.SETTLE)
        and (decision.reason != "late" or c.onset + stream.INITIAL < c.end),
        "invalid_cut",
    )
    cross = decision.evidence
    if decision.reason != "initial":
        require(cross is None, "unexpected_crossing")
    else:
        heads = dict(stream.HEADS)
        require(
            type(cross) is stream.Crossing
            and type(cross.frame) is int
            and c.onset <= cross.frame < min(c.end, c.onset + stream.INITIAL)
            and type(cross.detector) is str
            and cross.detector in heads
            and type(cross.score) in (int, float)
            and heads[cross.detector] <= cross.score <= 1,
            "invalid_initial_crossing",
        )
    return c


def _slots(rows, groups):
    # Do not let False or a float alias a dictionary key with ordinal zero.
    require(
        type(rows) is dict
        and all(
            type(slot) is tuple
            and len(slot) == 2
            and type(slot[0]) is str
            and type(slot[1]) is int
            for slot in rows
        )
        and list(rows)
        == [(key, i) for key, clips in groups.items() for i in range(len(clips))],
        "invalid_reading_order",
    )


def _identity(case, row, i, start, end):
    require(
        type(row) is dict
        and row["id"] == case["id"]
        and type(row["clip"]) is int
        and row["clip"] == i
        and row["sha256"] == case["sha256"]
        and type(row["samples"]) is int
        and row["samples"] == end - start,
        "mispaired_reading",
    )


def _publications(cases, run):
    require(
        type(run.events) is dict and list(run.events) == list(cases),
        "wrong_native_grid",
    )
    groups = {key: event["clips"] for key, event in run.events.items()}
    _slots(run.reads, groups)
    result = {}
    for key, case in cases.items():
        event = run.events[key]
        require(
            event["id"] == key
            and event["sha256"] == case["sha256"]
            and type(event["frames"]) is int
            and event["frames"] * FRAME == case["samples"]
            and type(groups[key]) is list,
            "wrong_native_wave",
        )
        clips = result[key] = []
        previous = 0
        for i, meta in enumerate(groups[key]):
            start, end = meta["start"], meta["end"]
            require(
                type(start) is int
                and type(end) is int
                and previous <= start < end <= case["samples"]
                and start % FRAME == 0,
                "invalid_native_order",
            )
            previous = start
            row = run.reads[key, i]
            _identity(case, row, i, start, end)
            native.check_read(case, meta, row)
            clips.append(_Clip(start, end, None, row))
    return result


def _islands(cases, decisions, reads):
    require(
        type(decisions) is dict and list(decisions) == list(cases), "wrong_island_grid"
    )
    _slots(reads, decisions)
    speech, named, reasons = {}, {}, Counter()
    for key, case in cases.items():
        require(type(decisions[key]) is list, "invalid_decision_list")
        speech[key], named[key] = [], []
        previous = 0
        for i, decision in enumerate(decisions[key]):
            cut = _cut(decision, previous, case["samples"] // FRAME)
            previous = cut.decided
            start, end = cut.start * FRAME, cut.end * FRAME
            row = reads[key, i]
            _identity(case, row, i, start, end)
            frozen.validate(row)
            require(
                type(row["start"]) is int
                and row["start"] == start
                and type(row["end"]) is int
                and row["end"] == end
                and type(row["pcm_f32le_sha256"]) is str
                and re.fullmatch("[a-f0-9]{64}", row["pcm_f32le_sha256"]),
                "wrong_frozen_crop",
            )
            clip = _Clip(start, end, cut.decided, row)
            speech[key].append(clip)
            reasons[decision.reason] += 1
            if decision.reason == "initial":
                named[key].append(clip)
    return speech, named, {k: reasons[k] for k in REASONS}


def _flags(case, ref, hyp):
    markers = lexical.markers(ref, hyp)
    markers.update(sm._flags(case, tuple(ref), tuple(hyp)))
    if case["request"]:
        verbs = [w for w in hyp if w in word.SWITCH_VERBS]
        markers["named_verb"] = markers.get("named_direction", False) and verbs == [
            w for w in ref if w in word.SWITCH_VERBS
        ]
    else:
        markers["invented_name"] = "nexa" not in ref and "nexa" in hyp
    return {key for key, hit in markers.items() if hit}


def _wave(case, clips):
    """Diagnose every clip, but keep first-reading credit on the first one."""
    points = Counter(clips=len(clips), extra_clips=max(0, len(clips) - 1))
    if not clips:
        points["no_read"] = 1
        return points
    ref = measure.words(case["text"])
    onset, end = case["onset"], case["end"]
    seen, totals = set(), Counter()
    contacts = 0
    for i, clip in enumerate(clips):
        contact = clip.start < end and onset < clip.end
        whole = clip.start <= onset and clip.end >= end
        contacts += contact
        points["outside_clips"] += int(not contact)
        hyp = measure.words(clip.row["reads"][0]["text"])
        flags = _flags(case, ref, hyp)
        if i == 0:
            points.update(flags)
            points.update(
                published=1,
                first_contact=int(contact),
                first_whole=int(whole),
                first_partial=int(contact and not whole),
                first_outside=int(not contact),
            )
        if whole:
            points["any_whole"] = 1
        if hyp and tuple(hyp) in seen:
            points["repeated_text"] = 1
        seen.add(tuple(hyp))
        totals.update(flags)
        totals["named_switch"] += int(
            "name" in flags and "switch_verb" in flags and not rate.markers(hyp)
        )
    for name, n in totals.items():
        points["any_" + name] = int(n > 0)
        points["clips_" + name] = n
    points.update(
        any_contact=int(contacts > 0),
        multiple_contacts=int(contacts > 1),
        multiple_clips=int(len(clips) > 1),
        repeated_name=int(totals["name"] > 1),
        repeated_named_switch=int(totals["named_switch"] > 1),
        later_exact_only=int(
            totals["exact_request"] > 0 and not points["exact_request"]
        ),
        later_exposure_only=int(totals["exposed"] > 0 and not points["exposed"]),
    )
    return points


def _groups(cases):
    requests = [k for k, c in cases.items() if c["request"]]
    intents = sorted({cases[k]["expected"] for k in requests} | {"off", "room_off"})
    controls = {k: [] for k in CONTROL_TAGS}
    for key, case in cases.items():
        if case["request"]:
            continue
        ref = tuple(measure.words(case["text"]))
        for name in sm._tags(case, ref):
            controls[name].append(key)
        if case["named"]:
            controls["addressed"].append(key)
        controls["with_name" if "nexa" in ref else "without_name"].append(key)
    return (
        requests,
        {i: [k for k in requests if cases[k]["expected"] == i] for i in intents},
        controls,
    )


def _sum(keys, points, fields, prefix=""):
    return {f: sum(points[key][prefix + f] for key in keys) for f in fields}


def _cohort(keys, points, fields):
    return {
        "waves": len(keys),
        **_sum(keys, points, COVERAGE),
        "first": _sum(keys, points, fields),
        "any": _sum(keys, points, fields, "any_"),
        "clip_counts": _sum(keys, points, fields, "clips_"),
        **_sum(keys, points, ("later_exact_only", "later_exposure_only")),
    }


def _processing(cases, views):
    clips = [c for group in views.values() for c in group]
    source = sum(case["samples"] for case in cases.values())
    selected = sum(c.end - c.start for c in clips)
    stats = {
        "source_samples": source,
        "processed_samples": selected,
        "source_s": source / HZ,
        "audio_s": selected / HZ,
        "processed_pct": round(selected * 100 / source, 4),
        "audio_s_per_hour": round(selected * 3600 / source, 3),
    }
    for key in ("latency_ms", "cpu_ms"):
        values = [c.row[key] for c in clips]
        stats[key] = {**measure.percentiles(values), "sum": round(math.fsum(values), 2)}
    return stats


def _method(cases, views, mode, groups):
    requests, intents, controls = groups
    # Measure the first selected entry at rank zero, retaining its original
    # publication ordinal in the row and in the diagnostic below.
    first = {key: clips[0] for key, clips in views.items() if clips}
    primary = {(key, 0): clip.row for key, clip in first.items()}
    points = {k: _wave(cases[k], clips) for k, clips in views.items()}
    observed = [k for k in requests if k in first]

    def after_end(keys, decision=False):
        def offset(k):
            edge = first[k].decided * FRAME if decision else first[k].end
            return (edge - cases[k]["end"]) / 16

        return measure.percentiles([offset(k) for k in keys], signed=True)

    decisions = None
    if mode in ISLANDS:
        whole = [k for k in observed if points[k]["first_whole"]]
        decisions = dict(
            after_end_ms=after_end(observed, True),
            whole_after_end_ms=after_end(whole, True),
        )
    return points, {
        "asr": measure.transcripts(cases, primary),
        "coverage": {"waves": len(cases), **_sum(cases, points, COVERAGE)},
        "first_indices": {k: clip.row["clip"] for k, clip in first.items()},
        "requests": _cohort(requests, points, REQUEST_FLAGS),
        "by_intent": {
            k: _cohort(ids, points, REQUEST_FLAGS) for k, ids in intents.items()
        },
        "controls": {
            k: _cohort(ids, points, CONTROL_FLAGS) for k, ids in controls.items()
        },
        "processing": _processing(cases, views),
        "decisions": decisions,
        "first_clip_end_after_request_ms": after_end(observed),
    }


def _compare(before, after, groups):
    requests, intents, controls = groups

    def changes(ids, fields, up, down):
        return {
            key: {
                up: [k for k in ids if after[k][key] > before[k][key]],
                down: [k for k in ids if after[k][key] < before[k][key]],
            }
            for key in fields
        }

    def quality(ids):
        return changes(ids, QUALITY, "gained", "lost")

    return {
        "requests": quality(requests),
        "by_intent": {k: quality(ids) for k, ids in intents.items()},
        "request_risks": changes(requests, RISK, "added", "removed"),
        "controls": {
            k: changes(ids, CONTROL_RISK, "added", "removed")
            for k, ids in controls.items()
        },
    }


def summarize(cases, runs, decisions, reads):
    """Score one full SI1 grid without I/O or dispatching any request."""
    try:
        bank = _manifest(cases)
        require(type(runs) is dict and set(runs) == set(NATIVE), "wrong_native_methods")
        streams = {k: _publications(cases, runs[k]) for k in NATIVE}
        streams["speech"], streams["named"], reasons = _islands(cases, decisions, reads)
        groups = _groups(cases)
        methods, points = {}, {}
        for mode, views in streams.items():
            points[mode], methods[mode] = _method(cases, views, mode, groups)
        return {
            "bank": bank,
            "cases": len(cases),
            "reasons": reasons,
            "methods": methods,
            "comparisons": {
                f"{target}_vs_{base}": _compare(points[base], points[target], groups)
                for target in ISLANDS
                for base in (*NATIVE, "speech")
                if target != base
            },
        }
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
        Invalid,
    ) as error:
        reason = (
            str(error) if isinstance(error, Invalid) else "malformed_synthetic_grid"
        )
        raise ValueError(reason) from None
