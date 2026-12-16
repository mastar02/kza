"""Preserve every publication. Never choose a contact by the decoded text."""

import struct
from collections import Counter
from itertools import zip_longest

import experiment as exp
import flow_pairs_inputs as flow
import flow_pairs_score as geometry
import paced_tail_score as tails
import recognize
from ablate_transcript import fingerprint
from bridge_proof_inputs import COUNTERS, FRAME
from experiment import require
from pair_failure_score import _cross
from rebind_reads import same

IDENTITY = ("kind", "score", "rms", "solo", "shadow", "leading_speech_cut")
CROP = ("start", "end", "kind")
EXPORT = (*CROP, "samples", "pcm_f32le_sha256", "early", "late")
CLOCK = ("early", "late")


def publication_signature(clip):
    """Bounds are checked separately. The verifier's text is never exported."""
    return fingerprint({k: clip[k] for k in IDENTITY})


def signal_signature(event):
    return fingerprint([t[:2] for t in event["trace"]])


def _detail(clip, zones):
    detail = geometry.locate(clip, zones)
    # FLOW_PAIRS expects two bodies. A lone body can never be a mix.
    if len(zones) == 1 and detail["overlap"][0]:
        z = zones[0]
        detail["shape"] = (
            "whole" if detail["overlap"][0] == z["end"] - z["onset"] else "partial"
        )
    return detail


def _publish(clip, detail, readings, pcm):
    start, end = clip["start"], clip["end"]
    try:
        flow.unique(pcm, clip)
        unique = True
    except exp.Invalid as error:
        require(str(error) == "ambiguous_clip_location", "bad_crop")
        unique = False
    data = pcm[2 * start : 2 * end]
    require(len(data) == 2 * (end - start), "short_crop")
    return dict(
        start=start,
        end=end,
        kind=clip["kind"],
        publication_sha256=publication_signature(clip),
        samples=end - start,
        pcm_f32le_sha256=recognize.pcm_digest(
            x / 32768 for (x,) in struct.iter_unpack("<h", data)
        ),
        shape=detail["shape"],
        flags=[k for k in geometry.FLAGS if detail[k]],
        unique=unique,
        early=readings[1]["state"] if readings else None,
        late=clip["command_tail"],
        conflict=bool(
            readings and {"continued", "quiet"} <= {r["state"] for r in readings}
        ),
        times_us={
            k: [readings[i]["started_us"], readings[i]["elapsed_us"]]
            for k, i in (("early", 1), ("late", -1))
        }
        if readings
        else None,
    )


def observe(event, zones, readings, pcm):
    clips = event["clips"]
    details = [_detail(c, zones) for c in clips]
    publications = [
        _publish(c, d, readings[i] if readings is not None else None, pcm)
        for i, (c, d) in enumerate(zip(clips, details, strict=True))
    ]
    positions = {}
    names = geometry.POSITIONS if len(zones) == 2 else ("only",)
    for i, (name, z) in enumerate(zip(names, zones, strict=True)):
        p = geometry.position(details, i, z)
        p["edges"] = [
            dict(
                ordinal=n,
                overlap_samples=d["overlap"][i],
                missing_start_samples=max(0, d["start"] - z["onset"]),
                missing_end_samples=max(0, z["end"] - d["end"]),
            )
            for n, d in enumerate(details)
            if d["overlap"][i]
        ]
        positions[name] = p
    return dict(
        counts={k: event[k] for k in COUNTERS},
        clips=publications,
        positions=positions,
        signal_sha256=signal_signature(event),
    )


def _slot(before, after, index, allow_extension):
    if before is None or after is None:
        issue = "added_clip" if before is None else "lost_clip"
        return dict(
            ordinal=index,
            changed=True,
            issues=[issue],
            different=[],
            start_delta=None,
            clock=[],
        )
    delta = after["start"] - before["start"]
    different = [k for k in IDENTITY if not same(before[k], after[k])]
    issues = ["changed_" + k for k in different]
    if before["end"] != after["end"]:
        issues.append("changed_end")
    if delta:
        if not allow_extension or delta != -FRAME:
            issues.append("unexpected_start")
        if before["kind"] != 1 or after["kind"] != 1:
            issues.append("nonprimary_extension")
        if before["leading_speech_cut"] or after["leading_speech_cut"]:
            issues.append("cut_boundary")
    if before["leading_speech_cut"] and not after["leading_speech_cut"]:
        issues.append("cut_removed")
    return dict(
        ordinal=index,
        changed=any(before[k] != after[k] for k in CROP),
        issues=issues,
        different=different,
        start_delta=delta,
        clock=[],
    )


def compare(old, new, base, variant, *, allow_extension):
    # Latencies are not signal identity. Compare exact primary and bank probabilities.
    require(
        base["signal_sha256"] == variant["signal_sha256"],
        "different_inference",
    )
    issues = ["counter_" + k for k in COUNTERS if old[k] != new[k]]
    slots = []
    for i, (a, b) in enumerate(zip_longest(old["clips"], new["clips"])):
        slot = _slot(a, b, i, allow_extension)
        details = [d["clips"][i] for d in (base, variant) if i < len(d["clips"])]
        if any(not c["unique"] for c in details):
            slot["issues"].append("ambiguous_location")
        if any(c["conflict"] for c in details):
            slot["issues"].append("tail_conflict")
        if a and b:
            first, second = details
            if second["shape"] == "mixed" and first["shape"] != "mixed":
                slot["issues"].append("new_mix")
            for k in CLOCK:
                x, y = first[k], second[k]
                if x is not None and y is not None and x != y:
                    slot["clock"].append(k)
                    if {x, y} == {"continued", "quiet"}:
                        slot["issues"].append("opposite_" + k)
            slot["verifier_time_changed"] = a["shadow_ms"] != b["shadow_ms"]
        issues.extend(slot["issues"])
        slots.append(slot)
    for key, p in base["positions"].items():
        q = variant["positions"][key]
        if p["whole"] and not q["whole"]:
            issues.append("lost_whole")
        if not p["exposed"] and q["exposed"]:
            issues.append("new_control_contact")
        if q["contacts"] > max(p["contacts"], 1):
            issues.append("new_duplicate")
    return dict(
        blockers=sorted(set(issues)),
        # A determined tail conflict is a safety finding, never a reason to
        # omit its transition from the table of otherwise comparable slots.
        aligned=not any(
            k not in ("opposite_early", "opposite_late", "tail_conflict")
            for k in issues
        ),
        slots=slots,
        trace_time_changed=any(
            x[2] != y[2] for x, y in zip(old["trace"], new["trace"], strict=True)
        ),
    )


def _export(arm, index):
    return (
        {k: arm["clips"][index][k] for k in EXPORT}
        if index < len(arm["clips"])
        else None
    )


def changes(rows):
    for r in rows:
        test = r["comparison"]
        for s in test["slots"]:
            if s["changed"]:
                i = s["ordinal"]
                yield dict(
                    split=r["split"],
                    id=r["id"],
                    ordinal=i,
                    sha256=r["sha256"],
                    attributable=not test["blockers"],
                    blockers=test["blockers"],
                    base=_export(r["arms"]["base"], i),
                    variant=_export(r["arms"]["variant"], i),
                )


def _body(pairs):
    return dict(
        observations=len(pairs),
        transitions=_cross((a["status"], b["status"]) for a, b in pairs),
        new_whole=sum(not a["whole"] and b["whole"] for a, b in pairs),
        lost_whole=sum(a["whole"] and not b["whole"] for a, b in pairs),
        new_exposure=sum(not a["exposed"] and b["exposed"] for a, b in pairs),
        contact_missing_samples={
            edge: dict(
                before=sum(e[edge] for a, _ in pairs for e in a["edges"]),
                after=sum(e[edge] for _, b in pairs for e in b["edges"]),
            )
            for edge in ("missing_start_samples", "missing_end_samples")
        },
        new_unflagged=sum(
            not a["unflagged_whole"] and b["unflagged_whole"] for a, b in pairs
        ),
        lost_unflagged=sum(
            a["unflagged_whole"] and not b["unflagged_whole"] for a, b in pairs
        ),
    )


def summarize(rows, reference=False):
    before, after, key = (
        ("reference", "base", "prior_comparison")
        if reference
        else ("base", "variant", "comparison")
    )
    pairs = [(r["arms"][before], r["arms"][after]) for r in rows]
    tests = [r[key] for r in rows]
    slots = [s for test in tests for s in test["slots"]]
    aligned = [
        (x, y)
        for (a, b), t in zip(pairs, tests, strict=True)
        if t["aligned"]
        for x, y in zip(a["clips"], b["clips"], strict=True)
    ]
    return dict(
        waves=len(rows),
        waves_with_blockers=sum(bool(t["blockers"]) for t in tests),
        blockers=dict(Counter(k for t in tests for k in t["blockers"])),
        clips={
            k: sum(len(r["arms"][k]["clips"]) for r in rows) for k in (before, after)
        },
        changed=sum(s["changed"] for s in slots),
        all_bodies_whole=_cross(
            tuple(
                "whole"
                if all(p["whole"] for p in side["positions"].values())
                else "other"
                for side in pair
            )
            for pair in pairs
        ),
        lengths_samples={
            name: tails.distribution(
                [c["samples"] for r in rows for c in r["arms"][name]["clips"]]
            )
            for name in (before, after)
        },
        counters={
            name: {k: sum(r["arms"][name]["counts"][k] for r in rows) for k in COUNTERS}
            for name in (before, after)
        },
        different_starts=dict(
            Counter(
                str(s["start_delta"]) for s in slots if s["start_delta"] is not None
            )
        ),
        attributable_changes=sum(
            s["changed"] for t in tests if not t["blockers"] for s in t["slots"]
        ),
        changed_verifier_times=sum(
            s.get("verifier_time_changed", False) for s in slots
        ),
        changed_trace_times=sum(t["trace_time_changed"] for t in tests),
        aligned_clips=len(aligned),
        tail={
            k: tails.matrix(
                (a[k], b[k])
                for a, b in aligned
                if a[k] is not None and b[k] is not None
            )
            for k in CLOCK
        },
        clock_changes_by_ordinal={
            k: sum(k in s["clock"] for s in slots) for k in CLOCK
        },
        positions={
            name: {
                label: _body(
                    [
                        (a["positions"][name], b["positions"][name])
                        for a, b in pairs
                        if a["positions"][name]["request"] == requested
                    ]
                )
                for label, requested in (("requests", True), ("controls", False))
            }
            for name in (pairs[0][0]["positions"] if pairs else [])
        },
    )
