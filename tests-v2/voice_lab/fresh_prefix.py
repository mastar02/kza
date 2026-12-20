"""FT116-G. Paired VD86 first-publication geometry under the FT85-A prefix.

The caller authenticates the bank, the original VD86 baseline and each file.
Four streams are checked in acquisition order, then aligned to the 1,536
positions. Only a first primary solo start can move, by 1..3 earlier frames.
The original veto, endpoint, later clips, scores and traces must all survive.

Both geometries use half-open 16 kHz sample intervals. 'marked' spans the
principal synthesis, 'active' its annotated activity envelope, including any
internal gaps. Neither identifies a speaker or measures word recognition.
Transfers count paired first publications only. Scheduled holes and missing
publications stay separate. Strata overlap and replicas never add votes.
"""

from collections import defaultdict

import numpy as np

from experiment import Invalid, require
import fresh_detection as detection
import measure
import prefix_geometry as geometry

_PASSES = ("af", "bf", "br", "ar")
_COMMON = (
    "scheduled",
    "unavailable",
    "readable",
    "unpublished",
    "published",
    "multiple",
    "first_command",
    "first_multi_rate",
    "cut",
    "nonquiet",
    "changed",
    "added_frames",
    "added_samples",
)


def _anchor(slots, indices, baseline):
    # capture_keys sorts by ID, so first bind all positions, including holes.
    require(
        type(baseline) is list
        and len(baseline) == len(slots)
        and all(
            (row is None) == (pcm is None)
            for (_, _, pcm), row in zip(slots, baseline, strict=True)
        ),
        "ft116g_baseline_grid",
    )
    cases = {detection.label(i): slots[i][1] for i in indices}
    rows = [baseline[i] for i in indices]
    detection.capture.native._capture(cases, rows)
    require(
        all(row["max_wake_ms"] <= float(np.finfo(np.float32).max) for row in rows),
        "vd86m_clock",
    )
    return measure.capture_keys(dict(zip(cases, rows, strict=True)))


def _groups(case, marks):
    yield from detection._groups(case, marks)
    split = case["split"]
    for field in ("family", "cohort"):
        yield f"{split}/{field}/{case[field]}"
    if case["request"]:
        yield f"{split}/goal/{case['goal']}"
        if case["goal"] == "f02":
            group = (
                "off_literal" if case["cohort"] == "reference" else "off_local_variant"
            )
            yield f"{split}/{group}"


def _bounds(first, marks):
    a, b = (geometry._geometry(clip, marks) for clip in first)
    restored = b["covered_samples"] - a["covered_samples"]
    require(
        first[0]["end"] == first[1]["end"]
        and first[0]["start"] >= first[1]["start"]
        and a["lost_end_samples"] == b["lost_end_samples"]
        and restored == a["lost_start_samples"] - b["lost_start_samples"],
        "ft116g_span",
    )
    return (a, b), restored


def _interval(g):
    def transfers(field, gained):
        before, after = g["a"][field], g["b"][field]
        # An unchanged end and an earlier start preserve every previous
        # onset and complete interval. No gain can offset a loss.
        require(
            type(before) is type(after) is type(gained) is int
            and 0 <= before <= after <= g["published"]
            and gained == after - before,
            "ft116g_transfer",
        )
        return dict(neither=g["published"] - after, gained=gained, lost=0, both=before)

    return dict(
        a=g["a"],
        b=g["b"],
        restored_samples=g["restored_samples"],
        outside_marks_samples=g["outside_marks_samples"],
        restored_slots=len(g["restored_positions"]),
        onset=transfers("onset_covered", g["recovered_onset"]),
        complete=transfers("complete", g["gained_complete"]),
    )


def _aggregate(slots, runs, edits):
    """Rebuild numeric groups from aligned first clips and sample deltas."""
    groups = defaultdict(set)
    marked, active = {}, {}
    for i, (case, marks, pcm) in enumerate(slots):
        for group in _groups(case, marks):
            require(i not in groups[group], "ft116g_group")
            groups[group].add(i)
        if pcm is None:
            continue
        added = edits.get(i, 0)
        if runs["af"][i]["clips"]:
            first = [runs[p][i]["clips"][0] for p in ("af", "bf")]
            marked[i], recovered = _bounds(first, marks)
            active[i], signal = _bounds(
                first, dict(onset=marks["active_onset"], end=marks["active_end"])
            )
            # Active marks are nested. Extra context cannot restore more
            # active samples than marked ones, even on a disjoint interval.
            require(0 <= signal <= recovered <= added, "ft116g_accounting")

    def count(ids):
        g = geometry._group(ids, runs, marked, edits)
        return dict(
            **{k: g[k] for k in _COMMON},
            changed_cut=sum(
                runs["af"][i]["clips"][0]["leading_speech_cut"]
                for i in g["changed_positions"]
            ),
            marked=_interval(g),
            active=_interval(geometry._group(ids, runs, active, edits)),
        )

    return {name: count(ids) for name, ids in groups.items()}


def _summary(slots, runs):
    edits = {}
    for i, (_, _, pcm) in enumerate(slots):
        if pcm is not None:
            added = geometry._compare([runs[p][i] for p in _PASSES])
            if added:
                edits[i] = added
    return sorted(edits), _aggregate(slots, runs, edits)


def validated(slots, baseline, af: bytes, bf: bytes, br: bytes, ar: bytes):
    """Return (canonical runs including None, aggregate report). No I/O."""
    try:
        indices = detection._grid(slots)
        keys = _anchor(slots, indices, baseline)
        runs, captures = {}, {}
        for name, raw in zip(_PASSES, (af, bf, br, ar), strict=True):
            order = indices if name.endswith("f") else indices[::-1]
            runs[name], captures[name] = detection._stream(slots, order, raw)
        for field, code in (
            ("asr_input_sha256", "ft116g_baseline_clips"),
            ("capture_content_sha256", "ft116g_baseline_content"),
        ):
            require(keys[field] == captures["af"][field], code)
    except detection.capture.BAD:
        raise Invalid("ft116g_input") from None

    changed, groups = _summary(slots, runs)
    require(
        all(
            captures[left][field] == captures[right][field]
            for left, right in (("af", "ar"), ("bf", "br"))
            for field in keys
        ),
        "ft116g_repeats",
    )
    return runs, dict(
        schema="nexa-synthetic-ft116g-v1",
        synthetic_only=True,
        binary_identity_verified=False,
        independent_validation=False,
        functional_success_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        slots=len(slots),
        readable=len(indices),
        matrix_sha256=detection.matrix.MATRIX_SHA256,
        repeats_match=True if indices else None,
        baseline_match=True if indices else None,
        ignored_for_content=list(detection.capture.TIMER_FIELDS),
        baseline_keys=keys,
        captures=captures,
        changed_slots=changed,
        groups=groups,
    )
