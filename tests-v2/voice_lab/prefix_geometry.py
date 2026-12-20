"""FT85-M. Paired geometry of the first ordinary synthetic publication.

The caller authenticates inputs, native events, clip PCM and canonical slot
order. Only the three clocks ignored by measure.capture_keys may vary within
an arm. Across arms, undo exactly one permitted start edit before comparing.
All later publications must agree but cannot repair or replace the first.

Positions are zero-based scheduled slots, not case IDs (two VD54 profiles can
share a case). Marked intervals are half-open at 16 kHz and include pauses.
Added samples outside the marks are context, never restored coverage.
"""

import numpy as np

from bridge_proof_inputs import CLIP, EVENT, FRAME
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
from signal_views import pcm_units
from voice_design_intervals import _coverage

_RUNS = ("af", "bf", "br", "ar")


def _key(row):
    return measure.capture_keys({row["id"]: row})["capture_content_sha256"]


def _drift(left, right, pair):
    """Only on mismatches. Keep reasons closed even for extra input fields."""
    reason = "ft85m_" + pair + "_"
    a, b = left["clips"], right["clips"]
    require(len(a) == len(b), reason + "publications")
    for x, y in zip(a, b, strict=True):
        for k in (
            "kind",
            "start",
            "end",
            "leading_speech_cut",
            "command_tail",
            "solo",
            "shadow",
            "score",
            "rms",
        ):
            require(encode(x[k]) == encode(y[k]), reason + k)
    for k in ("sha256", "frames", "threshold", "peak", "secondary"):
        require(encode(left[k]) == encode(right[k]), reason + k)
    require(
        encode([p[:2] for p in left["trace"]])
        == encode([p[:2] for p in right["trace"]]),
        reason + "trace",
    )
    raise Invalid(reason + "counters")


def _compare(rows):
    a, b, br, ar = rows
    ka, kb = _key(a), _key(b)
    if ka != _key(ar):
        _drift(a, ar, "aa")
    if kb != _key(br):
        _drift(b, br, "bb")
    if ka == kb:
        return 0
    left, right = a["clips"], b["clips"]
    if len(left) != len(right) or not left or left[0]["start"] == right[0]["start"]:
        _drift(a, b, "ab")
    old, new = left[0], right[0]
    added = old["start"] - new["start"]
    require(old["kind"] == 1 and old["solo"], "ft85m_ineligible")
    require(added in (FRAME, 2 * FRAME, 3 * FRAME), "ft85m_prefix")
    # In particular do not clear the original cut. Leave both arms untouched.
    restored = dict(b, clips=[dict(new, start=old["start"]), *right[1:]])
    if _key(restored) != ka:
        _drift(a, restored, "ab")
    return added


def _bind(pcm, marks, rows, seen):
    if pcm is None:
        require(marks is None and all(x is None for x in rows), "ft85m_unavailable")
        return
    require(type(marks) is dict and all(type(e) is dict for e in rows), "ft85m_missing")
    units = pcm_units(pcm)
    require(
        pcm.size % FRAME == 0
        and not np.any(pcm.view("<u4") == 0x80000000)
        and marks.get("samples", pcm.size) == pcm.size
        and type(marks["onset"]) is type(marks["end"]) is int
        and 0 <= marks["onset"] < marks["end"] <= pcm.size,
        "ft85m_marks",
    )
    if "pcm_sha256" in marks:
        require(sha(units.astype("<i2")) == marks["pcm_sha256"], "ft85m_pcm")
    key = rows[0]["id"]
    require(
        type(key) is str
        and key
        and key not in seen
        and all(e["id"] == key for e in rows),
        "ft85m_alias",
    )
    seen.add(key)
    for e in rows:
        require(
            e.keys() == EVENT
            and e["frames"] * FRAME == pcm.size
            and len(e["trace"]) == e["frames"]
            and all(len(t) == 3 for t in e["trace"]),
            "ft85m_event",
        )
        for c in e["clips"]:
            require(
                c.keys() == CLIP
                and type(c["start"]) is type(c["end"]) is type(c["kind"]) is int
                and 0 <= c["start"] < c["end"] <= pcm.size
                and c["start"] % FRAME == 0
                and c["kind"] in (1, 5)
                and type(c["leading_speech_cut"]) is type(c["solo"]) is bool,
                "ft85m_clip",
            )
    require(marks.get("sha256", rows[0]["sha256"]) == rows[0]["sha256"], "ft85m_wave")


def _geometry(clip, marks):
    start, end = clip["start"], clip["end"]
    left, right = marks["onset"], marks["end"]
    span = _coverage(start, end, left, right)
    return dict(
        marked_samples=right - left,
        covered_samples=span["samples"],
        lost_start_samples=span["lost_start"],
        lost_end_samples=span["lost_end"],
        late=start > left,
        early_end=end < right,
        complete=start <= left and end >= right,
        onset_covered=start <= left < end,
        disjoint=span["samples"] == 0,
    )


def _group(ids, runs, spans, edits):
    readable = {i for i in ids if runs["af"][i] is not None}
    pubs = sorted(readable.intersection(spans))
    first = [runs["af"][i]["clips"][0] for i in pubs]
    changed = sorted(readable.intersection(edits))

    def column(index):
        return {
            k: sum(spans[i][index][k] for i in pubs)
            for k in (
                "marked_samples",
                "covered_samples",
                "lost_start_samples",
                "lost_end_samples",
                "late",
                "early_end",
                "complete",
                "onset_covered",
                "disjoint",
            )
        }

    def gains(key):
        return [i for i in changed if spans[i][1][key] > spans[i][0][key]]

    a, b = column(0), column(1)
    extra = sum(edits[i] for i in changed)
    recovered = b["covered_samples"] - a["covered_samples"]
    onset = gains("onset_covered")
    complete = gains("complete")
    lost = [
        i for i in changed if spans[i][0]["complete"] and not spans[i][1]["complete"]
    ]
    return dict(
        scheduled=len(ids),
        unavailable=len(ids) - len(readable),
        readable=len(readable),
        unpublished=len(readable) - len(pubs),
        published=len(pubs),
        multiple=sum(len(runs["af"][i]["clips"]) > 1 for i in pubs),
        first_command=sum(c["kind"] == 1 for c in first),
        first_multi_rate=sum(c["kind"] == 5 for c in first),
        cut=sum(c["leading_speech_cut"] for c in first),
        nonquiet=sum(c["command_tail"] != "quiet" for c in first),
        changed=len(changed),
        changed_positions=changed,
        added_frames={
            str(n): sum(edits[i] == n * FRAME for i in changed) for n in (1, 2, 3)
        },
        added_samples=extra,
        restored_samples=recovered,
        outside_marks_samples=extra - recovered,
        restored_positions=gains("covered_samples"),
        recovered_onset=len(onset),
        recovered_onset_positions=onset,
        gained_complete=len(complete),
        gained_complete_positions=complete,
        lost_complete=len(lost),
        lost_complete_positions=lost,
        a=a,
        b=b,
    )


def _report(slots, runs):
    require(
        type(slots) is list
        and slots
        and type(runs) is dict
        and tuple(runs) == _RUNS
        and all(type(run) is list and len(run) == len(slots) for run in runs.values()),
        "ft85m_grid",
    )
    seen, spans, edits = set(), {}, {}
    for i, (case, pcm, marks) in enumerate(slots):
        require(
            type(case) is dict
            and type(case["request"]) is bool
            and all(
                type(case[k]) is str and case[k]
                for k in ("id", "cohort", "expected", "split")
            )
            and case["request"] == (case["expected"] != "none")
            and (
                case["goal"] is None
                if not case["request"]
                else type(case["goal"]) is str
            ),
            "ft85m_case",
        )
        rows = [run[i] for run in runs.values()]
        _bind(pcm, marks, rows, seen)
        if pcm is None:
            continue
        added = _compare(rows)
        if added:
            edits[i] = added
        if rows[0]["clips"]:
            a, b = (_geometry(e["clips"][0], marks) for e in rows[:2])
            # Reject any per-slot coverage loss before aggregate gains can mask it.
            require(
                0 <= b["covered_samples"] - a["covered_samples"] <= added,
                "ft85m_accounting",
            )
            spans[i] = (a, b)

    ids = set(range(len(slots)))
    requests = {i for i in ids if slots[i][0]["request"]}
    off = {i for i in requests if slots[i][0]["goal"] == "f02"}
    scopes = dict(
        request=requests,
        control=ids - requests,
        f02=off,
        off_literal={i for i in off if slots[i][0]["cohort"] == "reference"},
    )
    cut = {i for i in spans if runs["af"][i]["clips"][0]["leading_speech_cut"]}
    strata = dict(
        evaluation={i for i in ids if slots[i][0]["split"] == "evaluation"},
        holdout={i for i in ids if slots[i][0]["split"] == "holdout"},
        cut=cut,
        uncut=set(spans) - cut,
    )
    groups = dict(all=ids, **scopes, **strata)
    for name, subset in scopes.items():
        for tag, part in strata.items():
            groups[f"{name}/{tag}"] = subset & part

    return dict(
        schema="nexa-synthetic-ft85m-v1",
        synthetic_only=True,
        independent_validation=False,
        functional_success_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        slots=len(slots),
        repeats_match=True,
        changed_slots=sorted(edits),
        groups={
            name: _group(subset, runs, spans, edits) for name, subset in groups.items()
        },
    )


def report(slots, runs):
    """Score ABBA in canonical slot order, one vote per scheduled position."""
    try:
        return _report(slots, runs)
    except (
        ValueError,
        TypeError,
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("ft85m_input") from None
