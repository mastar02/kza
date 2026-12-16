"""Evaluate RA1 over one caller-authenticated synthetic bank. No file or service access."""

from collections import Counter
import struct

from bridge_proof import signature
from bridge_proof_inputs import COUNTERS
from experiment import Invalid, require
import flow_follows
import flow_pairs_score as geometry
import rearm_proof_inputs as inputs
from rearm_proof_inputs import ARMS, PAIRS
import rearm_proof_witness as witness
from rebind_reads import same

EDGES = {
    "initial": ("current", "subordinate"),
    "increment": ("subordinate", "ra1"),
    "overall": ("current", "ra1"),
}
MOVEMENTS = ("gained", "lost", "new_exposure", "new_duplicate")
SCHEMA = "nexa-synthetic-rearm-proof-v1"


def isolated(event, case):
    clips = []
    for c in event["clips"]:
        n = max(0, min(c["end"], case["end"]) - max(c["start"], case["onset"]))
        shape = (
            "whole"
            if n == case["end"] - case["onset"]
            else "partial"
            if n
            else "outside"
        )
        clips.append(
            dict(
                signature=signature(c),
                start=c["start"],
                end=c["end"],
                kind=c["kind"],
                shape=shape,
                overlap=[n],
            )
        )
    hits = [c for c in clips if c["overlap"][0]]
    status = (
        "absent" if not hits else hits[0]["shape"] if len(hits) == 1 else "duplicate"
    )
    body = dict(
        request=case["request"],
        contacts=len(hits),
        status=status,
        whole=status == "whole",
        exposed=not case["request"] and bool(hits),
    )
    return dict(
        counts={k: event[k] for k in COUNTERS}, clips=clips, positions={"body": body}
    )


def observation(event, case, label, log):
    if not label:
        return isolated(event, case)
    if not log:
        return geometry.score(event, label["zones"])
    result = flow_follows.evaluate(event, log, label)
    return result["ordinary"] | {
        k: result[k]
        for k in ("diagnostics", "followups", "comparable", "with_followups")
    }


def moves(before, after, combined=False):
    field = "with_followups" if combined else "positions"
    if not (before[field] and after[field]):
        return None

    def mixed(side):
        clips = side["clips"] + (side["followups"] if combined else [])
        return sum(c["shape"] == "mixed" for c in clips)

    result = dict(new_mixed=max(0, mixed(after) - mixed(before)))
    for k, a in before[field].items():
        b = after[field][k]
        result[k] = dict(
            gained=b["request"] and b["whole"] and not a["whole"],
            lost=a["request"] and a["whole"] and not b["whole"],
            new_exposure=b["exposed"] and not a["exposed"],
            new_duplicate=b["contacts"] > 1 and b["contacts"] > a["contacts"],
        )
    return result


def rebased(log, extras):
    # A new secondary inserted before a parent shifts its numeric index.
    # Remove only inserted slots, preserving order around every follow-up.
    def original(index):
        return index - sum(i < index for i in extras) if index is not None else None

    return [
        f
        | dict(
            normal_before=original(f["normal_before"]),
            ordinal=original(f["normal_before"]) + n,
            parent=original(f["parent"]),
        )
        for n, f in enumerate(log)
    ]


def contrast(before, after):
    left = [c["signature"] for c in before["clips"]]
    right = [c["signature"] for c in after["clips"]]
    pending = Counter(left)
    extra = []
    for i, key in enumerate(right):
        if pending[key]:
            pending[key] -= 1
        else:
            extra.append(i)
    delta = {k: after["counts"][k] - before["counts"][k] for k in COUNTERS}
    remaining = iter(right)
    result = dict(
        changed=not all(k in remaining for k in left),
        out_of_order=any(
            a["end"] > b["end"] for a, b in zip(after["clips"], after["clips"][1:])
        ),
        missing=pending.total(),
        added=extra,
        delta=delta,
        ordinary=moves(before, after),
    )
    if "followups" in before:
        result["follow_changed"] = not same(
            before["followups"], rebased(after["followups"], extra)
        )
        result["combined"] = moves(before, after, combined=True)
    return result


def count_check(edge, mark=None):
    """A queue failure also increments detected/selected. Do not infer its cause."""
    delta = edge["delta"]
    selected = delta["selected"]
    extra = len(edge["added"])
    if selected not in (0, 1) or extra > selected:
        return False
    if mark is not None and (
        (mark["enqueued"] is not None and not selected)
        or (selected and mark["armed"] is None)
    ):
        return False
    return (
        delta["detected"] == selected
        and delta["dropped"] == selected - extra
        and not any(delta[k] for k in ("no_speech", "incomplete", "guard"))
    )


def harms(movement):
    if movement is None:
        return ["incomparable"]
    issues = ["new_mixed"] if movement["new_mixed"] else []
    for pos, diff in movement.items():
        if pos != "new_mixed":
            issues.extend(f"{pos}.{k}" for k in MOVEMENTS[1:] if diff[k])
    return issues


def assess(case, events, ticks, mark, label=None, logs=None):
    arms = {
        arm: observation(events[arm], case, label, logs[arm] if logs else None)
        for arm in ARMS
    }
    comparisons = {key: contrast(arms[a], arms[b]) for key, (a, b) in EDGES.items()}
    problems = []
    for key, edge in comparisons.items():
        if edge["changed"]:
            problems.append(key + ".clip_changed")
        if edge["out_of_order"]:
            problems.append(key + ".out_of_order")
        if edge.get("follow_changed"):
            problems.append(key + ".follow_changed")
        if key != "overall" and not count_check(
            edge, mark if key == "increment" else None
        ):
            problems.append(key + ".counter_change")
        if key == "increment" or (label and key == "overall"):
            for mode in ("ordinary", "combined") if logs else ("ordinary",):
                problems.extend(f"{key}.{mode}.{issue}" for issue in harms(edge[mode]))
    if not label and comparisons["increment"]["added"]:
        problems.append("isolated_new_clip")
    if logs and any(not a["comparable"] for a in arms.values()):
        problems.append("unknown_follow_geometry")

    def extras(key):
        clips = events[EDGES[key][1]]["clips"]
        return [clips[i] for i in comparisons[key]["added"]]

    first = extras("initial")
    added = extras("increment")
    initial = witness.inspect(
        ticks, armed=None, enqueued=None, added=first, initial=True
    )
    rearm = witness.inspect(
        ticks, armed=mark["armed"], enqueued=mark["enqueued"], added=added
    )
    if mark["armed"] is not None:
        rearm["issues"].extend(
            witness.wait(
                ticks,
                mark["armed"],
                first,
                events["subordinate"],
                arms["subordinate"].get("followups", []),
            )
        )
    for name, check in (("initial", initial), ("increment", rearm)):
        # A failed try_send can still produce detected, selected and dropped.
        # No marker means there is no exact endpoint to assign to a position.
        if (
            comparisons[name]["delta"]["selected"] == 1
            and not check["published"]
            and check["enqueued"] is None
        ):
            trigger, veto = check["trigger"], check["first_veto"]
            if (
                trigger is None
                or trigger + 1 + witness.TAIL > len(ticks)
                or veto is not None
                and veto <= trigger + 1 + witness.TAIL
            ):
                check["issues"].append("unanchored_selection")
            check["outcome"] = "selected_unpublished"
        problems.extend(name + "." + code for code in check["issues"])
    if rearm["span"] and label:
        # Geometry of a queued span is a diagnostic, never a publication.
        start, end = rearm["span"]
        location = flow_follows.locate(
            dict(matches=1, start=start, end=end), label["zones"]
        )
        rearm.update(shape=location["shape"], overlap=location["overlap"])
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        pair=label["pair"] if label else None,
        kind=label["kind"] if label else ("request" if case["request"] else "control"),
        gap_frames=label["gap_frames"] if label else None,
        arms=arms,
        comparisons=comparisons,
        first_attempt=initial,
        rearm=rearm,
        issues=problems,
    )


def distribution(items):
    return dict(sorted(Counter(items).items()))


def totals(events):
    positions = [e["positions"] for e in events]
    clips = [c for e in events for c in e["clips"]]
    result = dict(
        counts={k: sum(e["counts"][k] for e in events) for k in COUNTERS},
        published=len(clips),
        shapes=distribution(c["shape"] for c in clips),
        selected_unpublished=sum(
            e["counts"]["selected"] - len(e["clips"]) for e in events
        ),
    )
    if "body" in positions[0]:
        bodies = [p["body"] for p in positions]
        result["body"] = {
            kind: distribution(p["status"] for p in bodies if p["request"] == request)
            for kind, request in (("request", True), ("control", False))
        }
    else:
        result["ordinary"] = flow_follows.coverage(positions)
    return result


def movements(edges, mode):
    rows = [e[mode] for e in edges if e[mode] is not None]
    result = dict(comparable=len(rows), new_mixed=sum(m["new_mixed"] for m in rows))
    for pos in ("body", "first", "second"):
        if rows and pos in rows[0]:
            result[pos] = {k: sum(m[pos][k] for m in rows) for k in MOVEMENTS}
    return result


def summarize(rows):
    arms = {name: totals([row["arms"][name] for row in rows]) for name in ARMS}
    paced = "followups" in rows[0]["arms"]["current"]
    if paced:
        comparable = [
            r for r in rows if all(a["comparable"] for a in r["arms"].values())
        ]
        for name in ARMS:
            reports = [r["arms"][name] for r in rows]
            arms[name].update(
                combined=flow_follows.coverage(
                    [r["arms"][name]["with_followups"] for r in comparable]
                ),
                followups=sum(len(a["followups"]) for a in reports),
                follow_shapes=distribution(
                    c["shape"] or "unknown" for a in reports for c in a["followups"]
                ),
                diagnostics={
                    k: sum(a["diagnostics"][k] for a in reports)
                    for k in reports[0]["diagnostics"]
                },
            )
    comparisons = {}
    for name in EDGES:
        edges = [r["comparisons"][name] for r in rows]
        stats = dict(
            changed=sum(e["changed"] for e in edges),
            out_of_order=sum(e["out_of_order"] for e in edges),
            missing=sum(e["missing"] for e in edges),
            added=sum(len(e["added"]) for e in edges),
            delta={k: sum(e["delta"][k] for e in edges) for k in COUNTERS},
            changed_counters=sum(any(e["delta"].values()) for e in edges),
            ordinary=movements(edges, "ordinary"),
        )
        if paced:
            stats["follow_changed"] = sum(e["follow_changed"] for e in edges)
            stats["combined"] = movements(
                [r["comparisons"][name] for r in comparable], "combined"
            )
        comparisons[name] = stats
    checks = [r["rearm"] for r in rows]
    additions = [
        (r["arms"]["ra1"]["clips"][i], r["arms"]["ra1"]["positions"])
        for r in rows
        for i in r["comparisons"]["increment"]["added"]
    ]
    contacts = {
        pos: {
            kind: distribution(
                clip["shape"]
                for clip, positions in additions
                if positions[pos]["request"] == request and clip["overlap"][i]
            )
            for kind, request in (("request", True), ("control", False))
        }
        for i, pos in enumerate(rows[0]["arms"]["ra1"]["positions"])
    }
    return dict(
        waves=len(rows),
        arms=arms,
        comparisons=comparisons,
        armed=sum(c["armed"] is not None for c in checks),
        enqueued=sum(c["enqueued"] is not None for c in checks),
        enqueued_without_publication=sum(
            c["outcome"] == "queued_unpublished" for c in checks
        ),
        outcomes=distribution(c["outcome"] for c in checks),
        first_outcomes=distribution(r["first_attempt"]["outcome"] for r in rows),
        new_shapes=distribution(clip["shape"] for clip, _ in additions),
        new_contacts=contacts,
        rows_with_issues=sum(bool(r["issues"]) for r in rows),
        issues=distribution(k for r in rows for k in r["issues"]),
    )


def report(split, paced, rows, clocks):
    overall = summarize(rows)
    issues = list(overall["issues"])
    groups = {}
    if split == PAIRS:
        for gap in sorted({r["gap_frames"] for r in rows}):
            groups[str(gap * 80)] = summarize(
                [r for r in rows if r["gap_frames"] == gap]
            )
        for comparison in ("overall", "increment"):
            for mode in ("ordinary", "combined") if paced else ("ordinary",):
                second = overall["comparisons"][comparison][mode].get("second")
                if not second or second["gained"] <= second["lost"]:
                    issues.append(f"{comparison}.{mode}.no_second_gain")
    return dict(
        schema=SCHEMA,
        split=split,
        cadence="paced" if paced else "accelerated",
        state="blocked" if issues else "complete",
        issues=issues,
        overall=overall,
        by_gap_ms=groups,
        clocks=clocks,
        cache_sha256=inputs.CACHE[split],
        manifest_sha256=inputs.MANIFEST[split],
        actions_measured=False,
        production_authorized=False,
        internal_permits_observed=False,
        service_latency_measured=False,
    )


def evaluate(split, cases, streams, sides, records, pcm, *, labels=None, paced=False):
    """Return (summary, ordered rows) or Invalid. No implicit I/O or missing-case repair."""
    try:
        marks, clocks = inputs.validate(
            split, cases, streams, sides, records, labels, paced
        )
        if not callable(pcm):
            require(list(pcm) == list(cases), "wrong_pcm_order")
        rows = []
        for i, (key, case) in enumerate(cases.items()):
            events = {arm: streams[arm][key] for arm in ARMS}
            logs = (
                {a: sides[a]["follow_report"]["cases"][i] for a in ARMS}
                if paced
                else None
            )
            raw = pcm(key) if callable(pcm) else pcm[key]
            ticks = inputs.wave(key, events, records[i], raw, logs)
            label = labels[key] if labels is not None else None
            rows.append(assess(case, events, ticks, marks[i], label, logs))
        return report(split, paced, rows, clocks), rows
    except (
        TypeError,
        ValueError,
        IndexError,
        KeyError,
        AttributeError,
        OverflowError,
        struct.error,
    ):
        raise Invalid("invalid_rearm_proof") from None
