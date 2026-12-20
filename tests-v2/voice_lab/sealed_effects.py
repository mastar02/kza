"""LP157. Paired synthetic interval changes on the same authenticated frames.

This reader receives the FT97 slots, events and replays from sealed_replay.
Counts refer to the first publication only unless explicitly labelled. A
change in an upstream decision is never ascribed to widening the prefix.
"""

from collections import Counter, defaultdict

from bridge_proof_inputs import COUNTERS
from experiment import require
from hybrid_run import encode
import onset_evidence as ft97
from prefix_geometry import _geometry

_COMMON = ("kind", "score", "rms", "solo", "start", "end", "leading_speech_cut")


def _old_event(row):
    # FT97 has no ambiguous flag, follow-up count or number of PCM matches.
    return {k: row[k] for k in COUNTERS} | {
        "clips": [{k: c[k] for k in _COMMON} for c in row["clips"]]
    }


def _delta(left, right):
    if encode(dict(left, enabled=False)) == encode(dict(right, enabled=False)):
        return "same"
    if any(left[k] != right[k] for k in COUNTERS):
        return "counter"
    before, after = left["clips"], right["clips"]
    if len(before) != len(after):
        return "publication"
    if (
        not before
        or encode(before[1:]) != encode(after[1:])
        or encode(left["replies"]) != encode(right["replies"])
    ):
        return "other"
    a, b = before[0], after[0]
    if any(a[k] != b[k] for k in a if k not in {"start", "leading_speech_cut"}):
        return "other"
    if a["leading_speech_cut"] != b["leading_speech_cut"] and a["start"] != b["start"]:
        return "combined"
    if a["leading_speech_cut"] and not b["leading_speech_cut"]:
        return "veto_cleared"
    if a["start"] < b["start"]:
        return "later"
    if a["start"] > b["start"]:
        return "earlier"
    if a["leading_speech_cut"] != b["leading_speech_cut"]:
        return "veto_added"
    return "other"


def _cell(row, marks):
    first = row["clips"][:1]
    c = Counter({k: row[k] for k in (*COUNTERS, "published", "followups")})
    c["detected_cases"] = int(row["detected"] > 0)
    c["multiple_publications"] = int(row["published"] > 1)
    c["delivered_cases"] = len(first)
    for clip in first:
        g = _geometry(clip, marks)
        for k in (
            "late",
            "early_end",
            "complete",
            "disjoint",
            "lost_start_samples",
            "lost_end_samples",
        ):
            c[k] += int(g[k])
        veto = clip["leading_speech_cut"]
        c["primary"] += clip["kind"] == 1
        c["secondary"] += clip["kind"] == 5
        c["veto"] += veto
        c["complete_no_cut"] += g["complete"] and not veto
        c["incomplete_no_cut"] += not g["complete"] and not veto
    return c


def _pair(left, right, marks):
    outcome = _delta(left, right)
    old, new = left["clips"], right["clips"]
    c = Counter({outcome: 1})
    c["followup_changed"] = int(encode(left["replies"]) != encode(right["replies"]))
    c["link_changed"] = int([x["parent"] for x in old] != [x["parent"] for x in new])
    c["first_gained"] = int(not old and bool(new))
    c["first_lost"] = int(bool(old) and not new)
    for a, b in zip(old[:1], new[:1]):
        x, y = _geometry(a, marks), _geometry(b, marks)
        delta = y["covered_samples"] - x["covered_samples"]
        c["moved_earlier"] += b["start"] < a["start"]
        c["moved_later"] += b["start"] > a["start"]
        c["overlap_gained_samples"] += max(0, delta)
        c["overlap_lost_samples"] += max(0, -delta)
        c["lost_complete"] += x["complete"] and not y["complete"]
        c["gained_complete"] += y["complete"] and not x["complete"]
        c["newly_cut"] += not a["leading_speech_cut"] and b["leading_speech_cut"]
        c["no_longer_cut"] += a["leading_speech_cut"] and not b["leading_speech_cut"]
        c["new_incomplete_no_cut"] += (
            not y["complete"]
            and not b["leading_speech_cut"]
            and (x["complete"] or a["leading_speech_cut"])
        )
    return c


def compare(suite, slots, events, first, second):
    """Compare dense lists (with explicit holes); require one common control."""
    require(
        type(suite) is str
        and suite in ft97.COUNTS
        and all(
            type(v) is list and len(v) == ft97.COUNTS[suite]
            for v in (slots, events, first, second)
        ),
        "lp157_length",
    )
    groups = defaultdict(lambda: defaultdict(Counter))
    changes = defaultdict(list)
    for i, (slot, e, r, s) in enumerate(zip(slots, events, first, second, strict=True)):
        cols = {"population": Counter(scheduled=1)}
        groups_i = list(ft97._groups(suite, i, slot))
        if slot[1] is None:
            require(r is s is e is None, "lp157_hole")
            cols["population"]["unavailable"] = 1
        else:
            require(
                e is not None
                and r is not None
                and s is not None
                and r["i"] == s["i"] == i
                and r["bytes_sha256"] == s["bytes_sha256"]
                and r["frames"] == s["frames"] == e["frames"],
                "lp157_binding",
            )
            base, a = r["arms"]
            repeat, b = s["arms"]
            require(encode(base) == encode(repeat), "lp157_control_drift")
            cols["population"]["observed"] = 1
            if encode(_old_event(e)) != encode(_old_event(base)):
                changes["historical_drift"].append(i)
                cols["population"]["historical_drift"] = 1
            for tag, arm in (("disabled", base), ("current", a), ("candidate", b)):
                cols[tag] = _cell(arm, slot[2])
            for tag, arm, other in (
                ("current_vs_disabled", base, a),
                ("candidate_vs_disabled", base, b),
                ("candidate_vs_current", a, b),
            ):
                diff = _pair(arm, other, slot[2])
                cols[tag] = diff
                if not diff["same"]:
                    changes[tag].append(i)
        for group in groups_i:
            for tag, v in cols.items():
                groups[group][tag].update(v)
    return dict(
        schema="nexa-synthetic-lp157-effects-v1",
        suite=suite,
        synthetic_only=True,
        independent_validation=False,
        verified_control_equal=True,
        matches_historical_projection=not bool(changes.get("historical_drift")),
        recognition_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        changes=dict(changes),
        groups={k: dict(v) for k, v in groups.items()},
    )
