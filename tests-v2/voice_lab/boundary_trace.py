"""EA1-X. Compare sealed synthetic capture lists in memory without exposing transcripts."""

from __future__ import annotations

import math
from collections import Counter
from itertools import zip_longest

import bridge_proof_inputs as native
import corpus
import measure
import sherpa_score as synthetic
from bridge_proof import signature
from experiment import Invalid, require
from rebind_reads import same
from sherpa_inputs import CASE

SCHEMA = "nexa-boundary-trace-v1"
FRAME = corpus.FRAME
_CAP = 5 * corpus.HZ
_EVENT_FIELDS = sorted(native.EVENT - {"max_wake_ms", "clips", "trace"})
_CLIP_FIELDS = sorted(native.CLIP - {"shadow_ms"})
_CLOSE = ("missing", "before", "during", "after")
_TAIL = ("missing", *measure.TAIL_STATES)
_FLAGS = (
    "detected",
    "selected",
    "published",
    "multiple",
    "quiet",
    "quiet_uncut",
    "complete",
    "complete_quiet",
    "cut",
    "continued",
    "unknown",
)


def _manifest(rows):
    require(type(rows) is list and rows and type(rows[0]) is dict, "ea1_manifest")
    split = rows[0]["split"]
    require(type(split) is str and split in ("tune", "guard", "holdout"), "ea1_split")
    grid = list(synthetic._grid(split))
    require(len(rows) == len(grid), "ea1_grid")
    cases = {}
    for case, (key, spec) in zip(rows, grid, strict=True):
        synthetic._validate_case(case, key, split, spec)
        measure.check_case(key, case)
        _, voice, phrase, profile = key.split("-")
        v, i, p = int(voice), int(phrase), int(profile)
        _, speaker, scale = corpus.VOICES[split][v]
        seed = 10000 * (v + 1) + 100 * i + p
        pause = (
            (160, 320, 480, 720)[(v + i) % 4]
            if case["profile"] == "pause" and case["named"]
            else 0
        )
        require(
            case.keys() == CASE
            and type(case["length_scale"]) is float
            and case["length_scale"] == scale
            and all(
                type(case[k]) is int for k in ("speaker", "seed", "clipped", "pause_ms")
            )
            and case["speaker"] == speaker
            and case["seed"] == seed
            and case["pause_ms"] == pause
            and 0 <= case["clipped"] <= case["samples"]
            and case["onset"] == 38400 + (seed % 4) * 320
            and case["samples"] == ((case["end"] + FRAME - 1) // FRAME + 66) * FRAME,
            "ea1_marks",
        )
        cases[key] = case
    require(len({c["sha256"] for c in rows}) == len(rows), "ea1_reused_wave")
    return split, cases


def _capture(rows, cases):
    require(type(rows) is list and len(rows) == len(cases), "ea1_capture_grid")
    events = dict(zip(cases, rows, strict=True))
    require(
        all(type(e) is dict and e["id"] == k for k, e in events.items()), "ea1_order"
    )
    # Includes stable_capture for trace maxima, timing and threshold. Its
    # stripped hash intentionally drops two protections, so never reuse it
    # for equality. The unstripped keys below retain both cut and tail.
    native.validate_events(events, cases)
    for e in rows:
        require(
            e["selected"] <= len(e["clips"]) + e["dropped"]
            and e["selected"] + e["incomplete"] + e["no_speech"] <= e["detected"],
            "ea1_balance",
        )
        for c in e["clips"]:
            start, end = c["start"], c["end"]
            size = end - start
            # Up to 24 frames of history plus the trigger and 1..5 s
            # post-trigger. Only exhaustion of the cap can trim a frame.
            require(
                14 * FRAME <= size <= 25 * FRAME + _CAP
                and (
                    size % FRAME == 0
                    or (size >= FRAME + _CAP and (size - _CAP) % FRAME == 0)
                ),
                "ea1_duration",
            )
            axis = 0 if c["kind"] == 1 else 1
            require(
                c["score"] >= (e["threshold"] if axis == 0 else 0.55)
                and any(
                    t[axis] == c["score"]
                    for t in e["trace"][: (end + FRAME - 1) // FRAME]
                ),
                "ea1_score",
            )
    return measure.capture_keys(events)


def _number_equal(a, b):
    # Echo capture_keys' exact JSON numeric equality including signed zero.
    return (
        type(a) is type(b)
        and a == b
        and (a != 0 or math.copysign(1, a) == math.copysign(1, b))
    )


def _close(case, clip):
    if clip is None:
        return "missing"
    end = clip["end"]
    if end <= case["onset"]:
        return "before"
    return "during" if end < case["end"] else "after"


def _quiet(c):
    return c["command_tail"] == "quiet" and not c["leading_speech_cut"]


def _flags(case, event):
    clips = event["clips"]
    complete = [
        c
        for c in clips
        if c["start"] <= case["onset"]
        and c["end"] >= case["end"]
        and not c["leading_speech_cut"]
    ]
    return dict(
        detected=bool(event["detected"]),
        selected=bool(event["selected"]),
        published=bool(clips),
        multiple=len(clips) > 1,
        quiet=any(c["command_tail"] == "quiet" for c in clips),
        quiet_uncut=any(map(_quiet, clips)),
        complete=bool(complete),
        complete_quiet=any(map(_quiet, complete)),
        cut=any(c["leading_speech_cut"] for c in clips),
        continued=any(c["command_tail"] == "continued" for c in clips),
        unknown=any(c["command_tail"] == "unknown" for c in clips),
    )


def _summary(cases, events, indices):
    clips = [c for i in indices for c in events[i]["clips"]]
    flags = Counter()
    first = Counter()
    after = []
    for i in indices:
        case, e = cases[i], events[i]
        flags.update(_flags(case, e))
        first[_close(case, e["clips"][0] if e["clips"] else None)] += 1
        if e["clips"]:
            after.append((e["clips"][0]["end"] - case["end"]) / 16)
    return dict(
        n=len(indices),
        waves={k: flags[k] for k in _FLAGS},
        counters={k: sum(events[i][k] for i in indices) for k in native.COUNTERS},
        clips=len(clips),
        primary=sum(c["kind"] == 1 for c in clips),
        secondary=sum(c["kind"] == 5 for c in clips),
        empty_verifier=sum(c["kind"] == 5 and not c["shadow"].strip() for c in clips),
        cuts=sum(c["leading_speech_cut"] for c in clips),
        tails={
            state: sum(c["command_tail"] == state for c in clips)
            for state in measure.TAIL_STATES
        },
        first_close={stage: first[stage] for stage in _CLOSE},
        first_close_from_end_ms=measure.percentiles(after, signed=True),
    )


def _tail(clip):
    return clip["command_tail"] if clip is not None else "missing"


def _interval(clip):
    return clip["start"], clip["end"]


def _new(before, after, key):
    return sum((Counter(map(key, after)) - Counter(map(key, before))).values())


def _delta(case, a, b, name):
    # Aligned fields count common ordinals. Separate multiset differences
    # also cover dropped, inserted, repeated and reordered publications.
    left, right = a["clips"], b["clips"]
    event_fields = {k for k in _EVENT_FIELDS if not same(a[k], b[k])}
    clip_fields = Counter()
    for x, y in zip(left, right):
        changes = {k for k in _CLIP_FIELDS if not same(x[k], y[k])}
        if name == "b" and changes:
            require(
                changes == {"command_tail"}
                and x["command_tail"] in ("quiet", "unknown")
                and y["command_tail"] == "continued",
                "ea1_not_veto_only",
            )
        clip_fields.update(changes)
    primary = secondary = frames = 0
    for x, y in zip(a["trace"], b["trace"], strict=True):
        p = not _number_equal(x[0], y[0])
        s = not _number_equal(x[1], y[1])
        primary += p
        secondary += s
        frames += p or s
    require(name == "reference" or not frames, "ea1_changed_scores")
    if frames:
        event_fields.add("trace")
    if len(left) != len(right):
        event_fields.add("clip_count")
    if name == "b":
        require(not event_fields, "ea1_not_veto_only")
    windows = list(map(_interval, left)) != list(map(_interval, right))
    clip_change = bool(clip_fields or len(left) != len(right))
    old, new = _flags(case, a), _flags(case, b)
    first_shift = (right[0]["end"] - left[0]["end"]) / 16 if left and right else None
    tails = [(_tail(x), _tail(y)) for x, y in zip_longest(left, right)]
    closes = [(_close(case, x), _close(case, y)) for x, y in zip_longest(left, right)]
    return dict(
        changed=bool(event_fields or clip_change),
        clips=clip_change,
        asr=windows,
        event_fields=event_fields,
        clip_fields=clip_fields,
        levels=(primary, secondary, frames),
        flags={k: (old[k], new[k]) for k in _FLAGS},
        tails=tails,
        closes=closes,
        shift=first_shift,
        added=max(len(right) - len(left), 0),
        removed=max(len(left) - len(right), 0),
        new_intervals=_new(left, right, _interval),
        lost_intervals=_new(right, left, _interval),
        new_clips=_new(left, right, signature),
        lost_clips=_new(right, left, signature),
        new_quiet_uncut=_new(filter(_quiet, left), filter(_quiet, right), signature),
        lost_quiet_uncut=_new(filter(_quiet, right), filter(_quiet, left), signature),
    )


def _transition(deltas, field, states, *, first):
    # The first-clip denominator includes even missing/missing waves.
    # The all-slot denominator is the sum of max(len(A), len(other)).
    if first:
        counts = Counter(
            d[field][0] if d[field] else ("missing", "missing") for d in deltas
        )
    else:
        counts = Counter(pair for d in deltas for pair in d[field])
    return {left: {right: counts[left, right] for right in states} for left in states}


def _paired(deltas, key):
    counts = Counter(d["flags"][key] for d in deltas)
    return dict(
        neither=counts[False, False],
        gained=counts[False, True],
        lost=counts[True, False],
        both=counts[True, True],
    )


def _comparison(deltas):
    shifts = [d["shift"] for d in deltas if d["shift"] is not None]
    return dict(
        n=len(deltas),
        changed=sum(d["changed"] for d in deltas),
        clips_changed=sum(d["clips"] for d in deltas),
        asr_changed=sum(d["asr"] for d in deltas),
        event_fields={
            k: sum(k in d["event_fields"] for d in deltas)
            for k in (*_EVENT_FIELDS, "trace", "clip_count")
        },
        clip_fields={k: sum(d["clip_fields"][k] for d in deltas) for k in _CLIP_FIELDS},
        score_frames={
            k: sum(d["levels"][j] for d in deltas)
            for j, k in enumerate(("primary", "secondary", "either"))
        },
        paired={k: _paired(deltas, k) for k in _FLAGS},
        clips={
            k: sum(d[k] for d in deltas)
            for k in (
                "added",
                "removed",
                "new_intervals",
                "lost_intervals",
                "new_clips",
                "lost_clips",
                "new_quiet_uncut",
                "lost_quiet_uncut",
            )
        },
        waves_new_interval=sum(d["new_intervals"] > 0 for d in deltas),
        waves_new_clip=sum(d["new_clips"] > 0 for d in deltas),
        waves_new_quiet_uncut=sum(d["new_quiet_uncut"] > 0 for d in deltas),
        first_tail=_transition(deltas, "tails", _TAIL, first=True),
        first_close=_transition(deltas, "closes", _CLOSE, first=True),
        all_tails=_transition(deltas, "tails", _TAIL, first=False),
        all_closes=_transition(deltas, "closes", _CLOSE, first=False),
        earlier=sum(t < 0 for t in shifts),
        unchanged_end=sum(t == 0 for t in shifts),
        later=sum(t > 0 for t in shifts),
        first_end_delta_ms=measure.percentiles(shifts, signed=True),
    )


def _compare(manifest, reference, arms):
    split, cases = _manifest(manifest)
    require(
        type(arms) is dict
        and {"a", "b"} <= arms.keys()
        and all(type(k) is str and len(k) == 1 and "a" <= k <= "z" for k in arms),
        "ea1_arms",
    )
    groups = dict(
        overall=range(len(manifest)),
        requests=[i for i, c in enumerate(manifest) if c["request"]],
        controls=[i for i, c in enumerate(manifest) if not c["request"]],
    )
    base = arms["a"]
    keys = _capture(base, cases)
    totals = {}
    comparisons = {}
    for name, events in [*sorted(arms.items()), ("reference", reference)]:
        current = keys if name == "a" else _capture(events, cases)
        totals[name] = {
            k: _summary(manifest, events, indices) for k, indices in groups.items()
        }
        if name == "a":
            continue
        deltas = [
            _delta(case, a, b, name)
            for case, a, b in zip(manifest, base, events, strict=True)
        ]
        changes = [i for i, d in enumerate(deltas) if d["changed"]]
        clips = [i for i, d in enumerate(deltas) if d["clips"]]
        asr = [i for i, d in enumerate(deltas) if d["asr"]]
        # Independent whole-bank projections catch unclassified fields.
        require(
            (not changes)
            == (keys["capture_content_sha256"] == current["capture_content_sha256"])
            and (not asr) == (keys["asr_input_sha256"] == current["asr_input_sha256"]),
            "ea1_unaccounted_change",
        )
        comparisons[name] = dict(
            same_capture=not changes,
            same_asr_inputs=not asr,
            changed_indices=changes,
            clip_changed_indices=clips,
            asr_changed_indices=asr,
            **{
                k: _comparison([deltas[i] for i in indices])
                for k, indices in groups.items()
            },
        )
    return dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        split=split,
        waves=len(manifest),
        baseline="a",
        totals=totals,
        comparisons=comparisons,
    )


def compare(
    manifest: list[dict], reference: list[dict], arms: dict[str, list[dict]]
) -> dict:
    """Compare A to each replay and to its historical reference, without I/O.

    Args:
        manifest: One complete ordered tune, guard or holdout corpus.
        reference: Historical capture, allowed to differ in both score streams.
        arms: New captures indexed by lowercase letter. Require a and b.
            The only B change allowed is quiet/unknown to continued.

    Returns:
        Aggregate counts and zero-based manifest indices, with no identifiers
        or verifier strings. Gains and losses run from A to the named arm.
        Field counts compare corresponding ordinals, while new clips count
        multiset additions with all metadata except verifier latency. New
        intervals ignore metadata. The first slot includes absent waves.
        All-slot matrices include unmatched deliveries opposite missing.
        Closures compare exclusive ends to the marked source onset and end.
        Quiet and uncut does not imply that a command would be understood,
        admitted or authorized. The caller authenticates file hashes and
        PCM. This comparison identifies crops by WAV digest and bounds.

    Raises:
        Invalid: Incomplete or inconsistent input, replay drift or a B mutation.
    """
    try:
        return _compare(manifest, reference, arms)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError):
        raise Invalid("ea1_invalid_capture") from None
