"""CV162-B. Geometry of a synthetic first-interval join at 16 kHz.

The caller authenticates FT97 slots, LP157 replays and causal decisions.
Only the first enabled publication participates. Marks include pauses and
serve only for scoring. An interval in shadow gives no native publication,
recognition, permission or evidence of an action.

Estimated wait counts samples from the frame ceiling of the native end to
the observed close when positive, including attached intervals that change
no samples. It cannot measure real delivery time or downstream latency.
"""

from collections import Counter, defaultdict

from bridge_proof_inputs import FRAME
from experiment import Invalid, require
import onset_evidence as ft97
from prefix_geometry import _geometry

_SPAN = """samples marked_samples covered_samples lost_start_samples lost_end_samples
late early_end complete onset_covered disjoint"""
_NATIVE = (
    _SPAN + """ published primary secondary veto complete_no_cut incomplete_no_cut"""
)
_FIELDS = {
    "population": "scheduled observed unavailable no_native multiple_publications",
    "routes": "none open shadow disjoint late attached",
    "native": _NATIVE,
    "joined": _NATIVE,
    "change": """changed moved_earlier extended_end gained_onset gained_end
    gained_complete gained_complete_no_cut gained_complete_veto
    restored_start_cases restored_end_cases restored_start_samples restored_end_samples
    added_start_samples added_end_samples added_samples restored_samples
    outside_marks_samples waited estimated_wait_samples""",
    "shadow": "closed " + _SPAN,
}


def _empty():
    return {k: Counter(dict.fromkeys(names.split(), 0)) for k, names in _FIELDS.items()}


def _first(row, i, pcm, marks):
    """Check the local binding and coordinates used here. Do not re-read PCM."""
    require(
        type(row) is dict
        and type(row["i"]) is int
        and row["i"] == i
        and type(row["frames"]) is int
        and row["frames"] > 0
        and type(marks) is dict
        and type(marks["onset"]) is type(marks["end"]) is type(marks["samples"]) is int
        and 0 <= marks["onset"] < marks["end"] <= marks["samples"]
        and marks["samples"] == pcm.size == row["frames"] * FRAME,
        "cv162_binding",
    )
    arms = row["arms"]
    require(
        type(arms) is list
        and len(arms) == 2
        and arms[0]["enabled"] is False
        and arms[1]["enabled"] is True,
        "cv162_arms",
    )
    clips = arms[1]["clips"]
    require(
        type(clips) is list
        and type(arms[1]["published"]) is int
        and len(clips) == arms[1]["published"],
        "cv162_publications",
    )
    if clips:
        c = clips[0]
        require(
            type(c) is dict
            and type(c["leading_speech_cut"]) is bool
            and type(c["start"]) is type(c["end"]) is type(c["kind"]) is int
            and c["kind"] in (1, 5)
            and 0 <= c["start"] < c["end"] <= pcm.size
            and c["start"] % FRAME == 0
            and c["end"] % (FRAME // 2) == 0,
            "cv162_clip",
        )
    return clips


def _ceiling(end):
    return (end + FRAME - 1) // FRAME * FRAME


def _route(d, first, samples):
    require(
        type(d) is dict
        and d.keys() == {"start", "end", "observed", "closed", "route"}
        and type(d["closed"]) is bool
        and type(d["route"]) is str,
        "cv162_decision",
    )
    start, end, observed = d["start"], d["end"], d["observed"]
    if start is end is observed is None:
        require(not d["closed"], "cv162_none")
        return "none"
    require(
        all(type(n) is int and n % FRAME == 0 for n in (start, end, observed))
        and 0 <= start < end <= observed <= samples
        and observed - start <= 80 * FRAME,
        "cv162_interval",
    )
    # First island only. Two opening votes and, away from sample zero,
    # six complete frames of lead must fit before the retained silence.
    keep = 4 if d["closed"] else 0
    require(end - start >= (2 + (6 if start else 0) + keep) * FRAME, "cv162_short")
    if not d["closed"]:
        require(
            observed == end and (end == samples or end - start == 80 * FRAME),
            "cv162_open",
        )
        return "open"
    require(observed == end + 10 * FRAME, "cv162_close")
    if first is None:
        return "shadow"
    if end <= first["start"] or start >= first["end"]:
        return "disjoint"
    if observed > _ceiling(first["end"]) + 14 * FRAME:
        return "late"
    return "attached"


def _span(c, marks):
    return dict(samples=c["end"] - c["start"], **_geometry(c, marks))


def _published(c, marks):
    g = _span(c, marks)
    veto = c["leading_speech_cut"]
    return dict(
        g,
        published=1,
        primary=c["kind"] == 1,
        secondary=c["kind"] == 5,
        veto=veto,
        complete_no_cut=g["complete"] and not veto,
        incomplete_no_cut=not g["complete"] and not veto,
    )


def _change(a, b, left, right, wait):
    start = a["lost_start_samples"] - b["lost_start_samples"]
    end = a["lost_end_samples"] - b["lost_end_samples"]
    gained = b["complete"] and not a["complete"]
    return dict(
        changed=left + right > 0,
        moved_earlier=left > 0,
        extended_end=right > 0,
        gained_onset=b["onset_covered"] and not a["onset_covered"],
        gained_end=a["early_end"] and not b["early_end"],
        gained_complete=gained,
        gained_complete_no_cut=gained and not b["veto"],
        gained_complete_veto=gained and b["veto"],
        restored_start_cases=start > 0,
        restored_end_cases=end > 0,
        restored_start_samples=start,
        restored_end_samples=end,
        added_start_samples=left,
        added_end_samples=right,
        added_samples=left + right,
        restored_samples=start + end,
        outside_marks_samples=left + right - start - end,
        waited=wait > 0,
        estimated_wait_samples=wait,
    )


def _case(i, slot, row, d):
    _, pcm, marks = slot
    if pcm is None:
        require(row is d is None, "cv162_hole")
        return {"population": {"scheduled": 1, "unavailable": 1}}
    clips = _first(row, i, pcm, marks)
    first = clips[0] if clips else None
    route = _route(d, first, pcm.size)
    require(route == d["route"], "cv162_route")
    cols = {
        "population": dict(
            scheduled=1,
            observed=1,
            no_native=not clips,
            multiple_publications=len(clips) > 1,
        ),
        "routes": {route: 1},
    }
    if first is None:
        if route == "shadow":
            cols["shadow"] = dict(closed=1, **_span(d, marks))
        return cols

    cols["native"] = cols["joined"] = _published(first, marks)
    if route == "attached":
        left = max(0, first["start"] - d["start"])
        right = max(0, d["end"] - first["end"])
        wait = max(0, d["observed"] - _ceiling(first["end"]))
        joined = dict(first, start=first["start"] - left, end=first["end"] + right)
        cols["joined"] = _published(joined, marks)
        cols["change"] = _change(cols["native"], cols["joined"], left, right, wait)
    return cols


def evaluate(suite, slots, rows, decisions):
    """Return closed, integer-only FT97 groups. Each slot counts once per group."""
    require(
        type(suite) is str
        and suite in ft97.COUNTS
        and all(
            type(v) is list and len(v) == ft97.COUNTS[suite]
            for v in (slots, rows, decisions)
        ),
        "cv162_length",
    )
    groups = defaultdict(_empty)
    try:
        for i, (slot, row, d) in enumerate(zip(slots, rows, decisions, strict=True)):
            require(
                type(slot) is tuple and len(slot) == 3 and type(slot[0]) is dict,
                "cv162_slot",
            )
            cols = _case(i, slot, row, d)
            for name in ft97._groups(suite, i, slot):
                cell = groups[name]
                for key, counts in cols.items():
                    cell[key].update(counts)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        raise Invalid("cv162_input") from None
    return {g: {k: dict(c) for k, c in cols.items()} for g, cols in groups.items()}
