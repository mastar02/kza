"""Score frozen CR192 cuts in samples. Only synthetic annotations enter here."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import causal_voice as voice
from experiment import require
import resume_cut as rule

VIEWS = ("pause", "retain", "resume")
EDGES = (("pause", "retain"), ("retain", "resume"), ("pause", "resume"))
F = voice.FRAME
GAPS = (4, 8, 24, 40, 96)


def _oracle(scores, keep):
    intervals = voice.intervals(scores, lead=6, quiet_frames=14, keep=keep)
    if not intervals:
        return None
    start, end, closed = intervals[0]
    return (start, end, closed, end + (14 - keep) * F if closed else end)


def _bounds(cuts, frames):
    require(type(cuts) is dict and tuple(cuts) == VIEWS, "cr192_views")
    for span in cuts.values():
        if span is None:
            continue
        require(type(span) is tuple and len(span) == 4, "cr192_span")
        a, b, closed, known = span
        require(
            all(type(n) is int and n % F == 0 for n in (a, b, known))
            and type(closed) is bool
            and 0 <= a < b <= known <= frames * F
            and known - a <= 80 * F,
            "cr192_bounds",
        )


def observe(scores):
    """Both first windows must agree exactly with the historical segmenter."""
    require(type(scores) is tuple and len(scores) > 0, "cr192_scores")
    cuts = rule.cuts(scores)
    _bounds(cuts, len(scores))
    pause, retain, resume = (cuts[k] for k in VIEWS)
    require(
        pause == _oracle(scores, 4) and retain == _oracle(scores, 6),
        "cr192_original",
    )
    if resume != retain:
        require(
            retain is not None
            and resume is not None
            and resume[0] == retain[0]
            and retain[2]
            and resume[2]
            and retain[3] < resume[3] == resume[1],
            "cr192_alternate",
        )
        # The extra decision must be final using only its observed prefix.
        observed = resume[3] // F
        require(
            rule.cuts(scores[:observed]) == cuts
            and rule.cuts(scores[: observed - 1])["resume"] == retain,
            "cr192_prefix",
        )
    return cuts


@dataclass(frozen=True)
class Trial:
    frames: int
    zones: tuple
    cuts: dict
    groups: tuple


def _annotation(trial):
    require(
        type(trial.frames) is int
        and trial.frames > 0
        and type(trial.zones) is tuple
        and len(trial.zones) in (1, 2)
        and type(trial.groups) is tuple
        and "all" in trial.groups
        and len(trial.groups) == len(set(trial.groups)),
        "cr192_trial",
    )
    floor = 0
    for zone in trial.zones:
        require(type(zone) is tuple and len(zone) == 3, "cr192_zone")
        start, end, request = zone
        require(
            type(start) is type(end) is int
            and type(request) is bool
            and floor <= start < end <= trial.frames * F,
            "cr192_zone",
        )
        floor = end


def _measure(span, zones):
    if span is None:
        return Counter(available=1), set(), set(), set()
    start, end, closed, decision = span
    contact, whole, controls = set(), set(), set()
    m = Counter(available=1, delivered=1, closed=int(closed))
    for i, (a, b, request) in enumerate(zones):
        if start < b and a < end:
            contact.add(i)
            if not request:
                controls.add(i)
            if start <= a and b <= end:
                whole.add(i)
    # A full zone with even a single sample of its neighbour is not isolated.
    unique = whole if len(contact) == 1 else set()
    m["mixed"] = int(len(contact) > 1)
    m["outside"] = int(not contact)
    m["control_contacts"] = len(controls)
    m["whole"] = int(bool(unique))
    m["closed_whole"] = int(closed and bool(unique))
    m["isolated_requests"] = len(unique - controls)
    m["samples"] = end - start
    m["wait_after_cut"] = decision - end
    for i in sorted(unique):
        m[f"whole_{i}"] = 1
    if len(zones) == 1:
        a, b, _ = zones[0]
        m["late"] = int(start > a)
        m["early"] = int(end < b)
    return m, unique, controls, unique - controls


def compare(trial):
    _annotation(trial)
    _bounds(trial.cuts, trial.frames)
    stats = {k: _measure(trial.cuts[k], trial.zones) for k in VIEWS}
    counters = {k: stats[k][0] for k in VIEWS}
    for left, right in EDGES:
        a, b = trial.cuts[left], trial.cuts[right]
        require((a is None) == (b is None), "cr192_disappeared")
        first, old, avoid, requests = stats[left]
        second, new, controls, kept = stats[right]
        gain = Counter(
            changed=int(a != b),
            gained=len(new - old),
            lost=len(old - new),
            new_mix=int(second["mixed"] > first["mixed"]),
            new_controls=len(controls - avoid),
            lost_requests=len(requests - kept),
            new_requests=len(kept - requests),
        )
        if a is not None:
            require(
                b[0] == a[0] and b[1] >= a[1] and b[2] is a[2] and b[3] >= a[3],
                "cr192_not_nested",
            )
            gain["extra_samples"] = b[1] - a[1]
            gain["extra_wait"] = b[3] - a[3]
        counters[f"{left}/{right}"] = gain
    return counters


def summarize(trials, holes=()):
    """Keep paired differences, including losses masked by a net improvement."""
    groups = defaultdict(lambda: defaultdict(Counter))
    adjustments = []
    for index, trial in trials:
        counts = compare(trial)
        if trial.cuts["retain"] != trial.cuts["resume"]:
            adjustments.append((index, trial.cuts["retain"], trial.cuts["resume"]))
        for group in trial.groups:
            for key, values in counts.items():
                groups[group][key].update(values)
    for tags in holes:
        for group in tags:
            for key in VIEWS:
                groups[group][key]["unavailable"] += 1
    require("all" in groups, "cr192_empty")
    return dict(groups=dict(groups), alternatives=adjustments)


def pairs(rows):
    require(
        type(rows) is tuple
        and len(rows) == 360
        and all(type(r) is tuple and len(r) == 4 for r in rows),
        "cr192_count",
    )
    counts, names = Counter(), set()
    decisions = [observe(scores) for _, scores, _, _ in rows]
    trials = []
    for i, ((label, scores, gap, zones), cuts) in enumerate(
        zip(rows, decisions, strict=True)
    ):
        require(
            type(label) is str
            and label
            and label not in names
            and type(gap) is int
            and gap in GAPS
            and type(zones) is tuple
            and len(zones) == 2,
            "cr192_identity",
        )
        names.add(label)
        _annotation(Trial(len(scores), zones, cuts, ("all",)))
        # Count only complete frames strictly between the two zones. Their
        # actual sample edges need not lie on frame boundaries.
        require(zones[1][0] // F - (zones[0][1] + F - 1) // F == gap, "cr192_gap")
        pair = "".join("R" if req else "C" for _, _, req in zones)
        counts[gap, pair] += 1
        trials.append(
            (
                i,
                Trial(
                    len(scores),
                    zones,
                    cuts,
                    ("all", f"gap/{gap}", f"pair/{pair}", f"gap/{gap}/{pair}"),
                ),
            )
        )
    require(
        counts == {(g, p): 24 for g in GAPS for p in ("RR", "CR", "RC")},
        "cr192_balance",
    )
    report = summarize(trials)
    report["veto"] = {
        edge: dict(
            (k, c[k]) for k in ("new_mix", "new_controls", "lost_requests") if c[k]
        )
        for edge, c in report["groups"]["all"].items()
        if "/" in edge
    }
    return report
