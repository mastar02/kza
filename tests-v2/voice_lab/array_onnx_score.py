"""Score every registered array replay, including all-zero detector traces."""

from collections import Counter
from itertools import pairwise

import array_lab as lab
import measure
from experiment import require

ARMS = ("forced", "silero", "primary")


def signature(row):
    """Arrival order of independent messages is not attribution."""
    return sorted(
        (e["room"], e["ambiguous"], e["solo"], e["recovered"])
        for e in row["observed"]["publications"]
    )


def outcome(row):
    if row["result"] in ("correct", "wrong"):
        (event,) = row["observed"]["publications"]
        category = "ambiguous" if event["ambiguous"] else "clear"
        return row["result"] + "_" + category
    if row["result"] == "lost":
        if row["first_frame"] is None:
            return "no_crossing"
        if not row["detected_rooms"]:
            return "unclaimed_crossing"
        return "no_publication_after_detection"
    return row["result"]


def annotate(trial, sample, arm, observation, traces):
    """Measure raw crossing separately from a guarded runtime detection."""
    measured = arm not in ("forced", "silero")
    p = lab.PROFILES[trial["profile"]]
    names = [lab.ROOMS[(trial["rotation"] + role) % 4] for role in range(4)]
    times = []
    for room, trace in zip(names, traces, strict=True):
        signal = observation["signals"][room]
        if measured:
            first = trace["first_frame"]
            high = trace["primary_frames"]
        else:
            first = signal["trigger"]
            high = 1
        w = observation["counts"][room]
        require(
            trace["frames"] == signal["frames"]
            and w["detected"] <= high
            and w["published"] <= w["selected"] <= w["detected"]
            and w["yielded"] <= w["detected"],
            "trace_counter_mismatch",
        )
        times.append(first)
    row = lab.classify(trial, observation)
    first = min((x for x in times if x is not None), default=None)
    earliest = [i for i, n in enumerate(times) if n == first and n is not None]
    counts = observation["counts"]
    row.update(
        first_frame=first,
        roles_crossed=sum(t is not None for t in times),
        detected_rooms=sum(w["detected"] > 0 for w in counts.values()),
        first_roles=earliest,
        distant_only=bool(earliest) and times[0] is None,
        distant_before_source=bool(earliest)
        and times[0] is not None
        and 0 not in earliest,
    )
    # Silence-only controls have no actual onset to reference.
    if row["kind"] != "quiet" and first is not None:
        row["first_ms"] = (first + 1) * 80 - sample["onset"] / 16
        if times[0] is not None:
            row["source_ms"] = (times[0] + 1) * 80 - sample["onset"] / 16
        if len(row["winners"]) == 1:
            role = names.index(row["winners"][0])
            require(times[role] is not None, "publication_without_crossing")
            row["winner_local_ms"] = (times[role] + 1 - p["delay"][role]) * 80 - sample[
                "onset"
            ] / 16
    row["outcome"] = outcome(row)
    # Programmed trigger and reference labels are never model observations.
    row["observed"] = {k: observation[k] for k in ("counts", "publications")}
    return row


def describe(rows):
    result = lab.summarize(rows)
    outcomes = Counter(r["outcome"] for r in rows)
    changes = sum(
        signature(a) != signature(b) for a, b in zip(rows[::2], rows[1::2], strict=True)
    )
    result.update(
        outcomes={
            k: outcomes[k]
            for k in (
                "no_crossing",
                "unclaimed_crossing",
                "no_publication_after_detection",
                "correct_clear",
                "correct_ambiguous",
                "wrong_clear",
                "wrong_ambiguous",
                "duplicate",
                "single",
                "unexpected",
                "rejected",
            )
        },
        no_mic_crossed=sum(not r["roles_crossed"] for r in rows),
        no_mic_detected=sum(not r["detected_rooms"] for r in rows),
        rooms_detected={
            str(n): sum(r["detected_rooms"] == n for r in rows) for n in range(5)
        },
        source_not_first=sum(
            r["distant_before_source"] for r in rows if r["kind"] == "source"
        ),
        distant_only=sum(r["distant_only"] for r in rows if r["kind"] == "source"),
        order_changed_including_flags=changes,
        crossing_ms={
            key: measure.percentiles([r[key] for r in rows if key in r], signed=True)
            for key in ("first_ms", "source_ms", "winner_local_ms")
        },
        crossing_before_onset=sum(r.get("first_ms", 0) < 0 for r in rows),
        yielded_trials=sum(
            any(w["yielded"] for w in r["observed"]["counts"].values()) for r in rows
        ),
        repeated_detections=sum(
            any(w["detected"] > 1 for w in r["observed"]["counts"].values())
            for r in rows
        ),
    )
    require(sum(result["outcomes"].values()) == len(rows), "unclassified")
    return result


def delta(pairs):
    changes = Counter()
    for a, b in pairs:
        changes["gained"] += a["result"] != "correct" and b["result"] == "correct"
        changes["lost"] += a["result"] == "correct" and b["result"] != "correct"
        changes["lost_clear"] += (
            a["outcome"] == "correct_clear" and b["outcome"] != "correct_clear"
        )
        changes["different_publication"] += signature(a) != signature(b)
        changes["lost_to_no_crossing"] += (
            a["result"] == "correct" and b["outcome"] == "no_crossing"
        )
        changes["new_wrong_clear"] += (
            a["outcome"] != "wrong_clear" and b["outcome"] == "wrong_clear"
        )
        changes["new_duplicate"] += (
            a["result"] != "duplicate" and b["result"] == "duplicate"
        )
    return dict(changes)


def group(rows, names=ARMS):
    arms = {name: describe([r["arms"][name] for r in rows]) for name in names}
    changes = {
        a + "_to_" + b: delta((r["arms"][a], r["arms"][b]) for r in rows)
        for a, b in (*pairwise(names), (names[0], names[-1]))
    }
    return dict(arms=arms, changes=changes)


def aggregate(plan, rows, make_group):
    trials = list(zip(plan["trials"], rows, strict=True))

    def by_field(codes, key):
        return {c: make_group([r for t, r in trials if key(t) == c]) for c in codes}

    profile = by_field(lab.PROFILES, lambda t: t["profile"])
    kind = by_field(
        sorted({k for k, _ in lab.TARGETS.values()}),
        lambda t: lab.TARGETS[t["profile"]][0],
    )
    rooms = {
        name: make_group(
            [
                r
                for t, r in trials
                if t["rotation"] == i and lab.TARGETS[t["profile"]][0] == "source"
            ]
        )
        for i, name in enumerate(lab.ROOMS)
    }
    return dict(
        overall=make_group(rows), by_profile=profile, by_kind=kind, by_source=rooms
    )


def identical(plan, rows, name):
    trials = list(zip(plan["trials"], rows, strict=True))
    # Only the two forced arms receive different programmed wake parameters.
    # Even if this comparison fails keep the counterexample in the report.
    a, b = (
        [r["arms"][name] for t, r in trials if t["profile"] == p]
        for p in ("clear", "early_far")
    )
    mismatches = sum(
        signature(x) != signature(y)
        or x["observed"]["counts"] != y["observed"]["counts"]
        for x, y in zip(a, b, strict=True)
    )
    return len(a), mismatches


def summarize(plan, rows):
    result = aggregate(plan, rows, group)
    kind = result["by_kind"]
    n, mismatches = identical(plan, rows, "primary")
    primary = kind["source"]["arms"]["primary"]
    quiet = kind["quiet"]["arms"]["primary"]
    tie = kind["tie"]["arms"]["primary"]
    all_rows = result["overall"]
    blockers = dict(
        identical_signal_mismatches=mismatches,
        lost_source_vs_forced=kind["source"]["changes"]["forced_to_primary"]["lost"],
        lost_source_vs_silero=kind["source"]["changes"]["silero_to_primary"]["lost"],
        wrong_clear=primary["outcomes"]["wrong_clear"],
        duplicates=all_rows["arms"]["primary"]["duplicate_trials"],
        quiet_publications=quiet["quiet_with_publication"],
        tie_without_veto=tie["tie_without_room_veto"],
    )
    return dict(
        **result,
        identical_primary_pairs=n,
        counterexamples=blockers,
        substitution_refuted=any(blockers.values()),
    )
