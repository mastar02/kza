"""WT129-C. Account for every synthetic VD86 slot on the verified FT97 trace.

One vote per slot, even for repeated crossings, detections or publications.
Stages use the furthest observed event. A crossing is a score anywhere on
the tape, not the identity of the trigger. In particular the secondary bank
has its own delay and acoustic gates. Counters can overlap and do not identify
the cause of a miss. Different groups overlap too.

The fixed primary sensitivity grid is 0.20, 0.30 and the original 0.40,
compared as f32. It changes no detector state. Additional means a new
primary crossing vs 0.40 on this same tape, including controls and slots
already published by another path. It predicts neither admission nor action.

Times use the end of the 80 ms frame relative to the nominal or active onset
of the principal synthesis. Negative offsets precede that mark. Use the first
maximum on ties. A zero peak contributes to the score distribution but has
no timestamp. before_active counts frame ends at or before the active onset,
after_active counts ends strictly beyond the active end. These offsets cannot
identify a speaker or measure compute or publication latency.
"""

from collections import defaultdict
from math import ceil
from typing import NamedTuple

from experiment import Invalid, require
import fresh_detection as detection
import fresh_prefix
from measure import HZ
import onset_evidence as evidence
from wake_onset_gate import BANK_MIN, FRAME, THRESHOLD, f32

_GRID = {"p20": f32(0.20), "p30": f32(0.30), "p40": f32(0.40)}
_STAGES = (
    "unavailable",
    "no_crossing",
    "crossing_no_detection",
    "detected_no_publication",
    "published",
)
_CROSSINGS = ("neither", "primary_only", "secondary_only", "both")
_FLAGS = ("selected", "guard", "dropped", "no_speech", "incomplete")


class _Signal(NamedTuple):
    peak: float
    peak_end: int | None
    first_end: int | None


class _Row(NamedTuple):
    stage: str
    crossing: str
    primary: _Signal
    secondary: _Signal
    onset: int
    active_onset: int
    active_end: int
    first_kind: int | None
    flags: tuple[str, ...]


def _signal(trace, axis, threshold):
    peak, peak_end, first = 0.0, None, None
    for i, tick in enumerate(trace, 1):
        score = f32(tick[axis])
        if score > peak:
            peak, peak_end = score, i * FRAME
        if first is None and score >= threshold:
            first = i * FRAME
    return _Signal(peak, peak_end, first)


def _observe(slot, event, activity):
    _, pcm, marks = slot
    if pcm is None:
        require(event is activity is None, "wt129c_hole")
        return None
    require(
        not pcm.flags.writeable
        and type(activity) is dict
        and activity.keys() == {"id", "sha256", "activity"},
        "wt129c_activity",
    )
    for clip in event["clips"]:
        detection.capture._clip_pcm(pcm, clip)
    # FT97 validates both identities, every VAD and every frame's S16 RMS.
    crossing, state, _, candidates = evidence._inspect(slot, event, activity)
    primary = _signal(event["trace"], 0, THRESHOLD)
    secondary = _signal(event["trace"], 1, BANK_MIN)
    require(
        (primary.first_end is not None) == (crossing in ("primary_only", "both"))
        and (secondary.first_end is not None)
        == (crossing in ("secondary_only", "both"))
        and crossing in _CROSSINGS,
        "wt129c_crossing",
    )
    first = event["clips"][0]["kind"] if event["clips"] else None
    if first is not None:
        stage = "published"
    elif event["detected"]:
        stage = "detected_no_publication"
    elif crossing != "neither":
        stage = "crossing_no_detection"
    else:
        stage = "no_crossing"
    flags = [k for k in _FLAGS if event[k]]
    if state == "eligible":
        flags.append("ft97_eligible")
    if any(opportunity for _, _, opportunity in candidates):
        flags.append("ft97_opportunity")
    return _Row(
        stage,
        crossing,
        primary,
        secondary,
        marks["onset"],
        marks["active_onset"],
        marks["active_end"],
        first,
        tuple(flags),
    )


def _stats(values):
    # Same nearest ranks as measure.percentiles, without rounding a score
    # just below a threshold to the threshold itself.
    xs = sorted(values)
    n = len(xs)
    return dict(
        n=n,
        min=xs[0] if n else None,
        max=xs[-1] if n else None,
        **{f"p{q}": xs[ceil(n * q / 100) - 1] if n else None for q in (50, 95, 99)},
    )


def _offset(end, onset):
    # VD86-M binds both marks to 320-sample blocks and frame ends to 1280.
    # Reject any fractional millisecond rather than rounding a negative offset.
    ms, remainder = divmod((end - onset) * 1000, HZ)
    require(remainder == 0, "wt129c_alignment")
    return ms


def _timing(points):
    return dict(
        from_onset_ms=_stats(_offset(end, r.onset) for r, end in points),
        from_active_onset_ms=_stats(_offset(end, r.active_onset) for r, end in points),
        before_active=sum(end <= r.active_onset for r, end in points),
        after_active=sum(end > r.active_end for r, end in points),
    )


def _signals(rows):
    result = {}
    for path in ("primary", "secondary"):
        pairs = [(r, getattr(r, path)) for r in rows]
        result[path] = dict(
            peak=_stats(s.peak for _, s in pairs),
            peak_time=_timing(
                [(r, s.peak_end) for r, s in pairs if s.peak_end is not None]
            ),
            first_cross_time=_timing(
                [(r, s.first_end) for r, s in pairs if s.first_end is not None]
            ),
        )
    return result


def _sensitivity(rows, threshold):
    above = [r for r in rows if r.primary.peak >= threshold]
    extra = [r for r in above if r.primary.first_end is None]
    require(threshold != THRESHOLD or not extra, "wt129c_reference")
    return dict(
        crossed=len(above),
        additional=len(extra),
        additional_published=sum(r.first_kind is not None for r in extra),
        additional_unpublished=sum(r.first_kind is None for r in extra),
        additional_neither=sum(r.crossing == "neither" for r in extra),
        additional_secondary_only=sum(r.crossing == "secondary_only" for r in extra),
    )


def _group(group):
    rows = [r for r in group if r is not None]
    misses = [r for r in rows if r.first_kind is None]
    stages = dict.fromkeys(_STAGES, 0)
    stages["unavailable"] = len(group) - len(rows)
    paths = {k: dict.fromkeys(_STAGES[1:], 0) for k in _CROSSINGS}
    for r in rows:
        stages[r.stage] += 1
        paths[r.crossing][r.stage] += 1
    return dict(
        slots=len(group),
        readable=len(rows),
        unpublished_readable=len(misses),
        stages=stages,
        by_crossing=paths,
        first_kind=dict(
            primary=sum(r.first_kind == 1 for r in rows),
            secondary=sum(r.first_kind == 5 for r in rows),
        ),
        unpublished_flags={
            k: sum(k in r.flags for r in misses)
            for k in (*_FLAGS, "ft97_eligible", "ft97_opportunity")
        },
        readable_signals=_signals(rows),
        unpublished_signals=_signals(misses),
        primary_sensitivity={k: _sensitivity(rows, v) for k, v in _GRID.items()},
    )


def report(slots, events, activities):
    """Consume the first three values of onset_evidence.verified for VD86."""
    try:
        require(
            type(slots) is type(events) is type(activities) is list
            and len(slots) == len(events) == len(activities) == detection.SLOTS,
            "wt129c_slots",
        )
        require(THRESHOLD == _GRID["p40"] and BANK_MIN == f32(0.55), "wt129c_recipe")
        grid = [(c, m, x) for c, x, m in slots]
        indices = detection._grid(grid)
        fresh_prefix._anchor(grid, indices, events)
        buckets = defaultdict(list)
        for slot, event, activity in zip(slots, events, activities, strict=True):
            case, _, marks = slot
            row = _observe(slot, event, activity)
            for name in fresh_prefix._groups(case, marks):
                buckets[name].append(row)
            kind = "requests" if case["request"] else "controls"
            buckets[f"profile/{marks['profile']}/{kind}"].append(row)
        require(
            [len(buckets[n]) for n in ("all", "requests", "controls", "off_literal")]
            == [1536, 768, 768, 24],
            "wt129c_population",
        )
        return dict(
            schema="nexa-synthetic-wt129c-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            functional_success_measured=False,
            independent_validation=False,
            production_authorized_by_report=False,
            slots=len(slots),
            readable=len(indices),
            matrix_sha256=detection.matrix.MATRIX_SHA256,
            primary_threshold=THRESHOLD,
            secondary_threshold=BANK_MIN,
            primary_grid=dict(_GRID),
            groups={k: _group(v) for k, v in buckets.items()},
        )
    except detection.capture.BAD:
        raise Invalid("wt129c_inputs") from None
