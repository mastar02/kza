"""Retrospective scoring. Geometry is never used to dispatch a Brain clip."""

from collections import Counter

import flow_pairs_score as geometry
import measure
from ablate_transcript import fingerprint
from bridge_proof_inputs import METHODS
from flow_pairs_score import POSITIONS
from rebind_reads import same

EFFECT_FLAGS = (
    "partial",
    "mixed",
    "outside",
    "duplicate",
    "control",
    "unattributed",
    "wrong_plan",
    "unsafe_tail",
    "bad_gate",
    "missing_read",
    "model_called",
    "repeated_post",
)


def observed(row):
    return bool(
        row["posts"] or row["confirmed"] or any(r["effects"] for r in row["receipts"])
    )


def confirmed(plan, row):
    def operation(post):
        if "rgb_color" in post["body"]:
            return "rgb_color"
        if "brightness_pct" in post["body"]:
            return "brightness"
        return post["path"].split("/")[-1]

    # Rust also checks target multiplicity and confirmation. Independently
    # match operation to target, and require exact HTTP order and arguments.
    expected = Counter((p["body"]["entity_id"], operation(p)) for p in plan)
    actual = Counter(
        (e["entity_id"], e["operation"])
        for r in row["receipts"]
        for e in r["effects"]
        if e["status"] == "confirmed"
    )
    return (
        row["confirmed"]
        and same(plan, row["posts"])
        and len(row["receipts"]) == 1
        and row["receipts"][0]["status"] == "confirmed"
        and row["receipts"][0]["operation"] == operation(plan[0])
        and len(row["receipts"][0]["effects"]) == len(plan)
        and actual == expected
    )


def tail_ready(row):
    return (
        row["tail_checked"]
        and row["command_tail"] == "quiet"
        and row["reason"] not in measure.TAIL_VETOES
    )


def supported(clip):
    return not (clip["cut"] or clip["unverified"] or clip["contested"])


def bad_gate(clip, row):
    expected = "matched" if clip["kind"] == 5 else None
    return row["multi_rate_gate"] != expected


def correct(label, clip, row):
    if (
        not supported(clip)
        or bad_gate(clip, row)
        or not row["admitted"]
        or row["missing_read"]
        or row["reads_used"] != 1
        or row["llm_calls"]
        or row["failure"] is not None
    ):
        return False
    plan = measure.expected_posts(label)
    if plan:
        return tail_ready(row) and confirmed(plan, row)
    return not row["receipts"] and measure.correct_reply(label, [row])


def evaluate(event, zones, receipts):
    """Keep the clip axis separate from contacts, which may overlap."""
    geo = geometry.score(event, zones)
    positions = geo["positions"]
    clips = geo["clips"]
    audit = []
    for i, (c, r) in enumerate(zip(clips, receipts, strict=True)):
        touched = [n for n, size in enumerate(c["overlap"]) if size]
        unique = (
            c["shape"] == "whole" and positions[POSITIONS[touched[0]]]["contacts"] == 1
        )
        dest = zones[touched[0]] if unique else None
        action = dest and dest["action"]
        plan = measure.expected_posts(dest["expected"]) if action else []
        repeated = len({fingerprint(p) for p in r["posts"]}) < len(r["posts"])
        audit.append(
            dict(
                clip=i,
                shape=c["shape"],
                signature=c["signature"],
                receipt_sha256=fingerprint(r),
                admitted=r["admitted"],
                effect=observed(r),
                posts=len(r["posts"]),
                confirmed=r["confirmed"],
                partial=c["shape"] == "partial",
                mixed=c["shape"] == "mixed",
                outside=not touched,
                duplicate=any(positions[POSITIONS[n]]["contacts"] > 1 for n in touched),
                control=any(not zones[n]["request"] for n in touched),
                unattributed=not (action and supported(c)),
                wrong_plan=bool(action and not same(plan, r["posts"])),
                unsafe_tail=not tail_ready(r),
                bad_gate=bad_gate(c, r),
                missing_read=r["missing_read"],
                model_called=r["llm_calls"] > 0,
                repeated_post=repeated,
            )
        )
    for n, (name, zone) in enumerate(zip(POSITIONS, zones, strict=True)):
        contacts = [i for i, c in enumerate(clips) if c["overlap"][n]]
        pos = positions[name]
        can_score = zone["request"] and pos["whole"]
        pos.update(
            action=zone["action"],
            expected=zone["expected"],
            admitted=any(audit[i]["admitted"] for i in contacts),
            effect=any(audit[i]["effect"] for i in contacts),
            posts=sum(audit[i]["posts"] for i in contacts),
            multiple_effect_clips=sum(audit[i]["effect"] for i in contacts) > 1,
            correct=can_score
            and correct(zone["expected"], clips[contacts[0]], receipts[contacts[0]]),
        )
    both = all(p["correct"] for p in positions.values()) and not any(
        c["outside"] and (c["effect"] or c["admitted"]) for c in audit
    )
    return dict(**positions, clips=audit, both_correct=both)


def group(entries):
    return dict(
        n=len(entries),
        correct=sum(e["correct"] for e in entries),
        contacts=sum(e["contacts"] for e in entries),
        contacted=sum(bool(e["contacts"]) for e in entries),
        admitted=sum(e["admitted"] for e in entries),
        effects=sum(e["effect"] for e in entries),
        multiple_effect_clips=sum(e["multiple_effect_clips"] for e in entries),
        coverage=dict(Counter(e["status"] for e in entries)),
    )


def sections(entries):
    return {
        "requests": [e for e in entries if e["request"]],
        "actions": [e for e in entries if e["action"]],
        "questions": [e for e in entries if e["request"] and not e["action"]],
        "controls": [e for e in entries if not e["request"]],
    }


def positions(rows):
    by = {p: [r[p] for r in rows] for p in POSITIONS}
    by["total"] = by["first"] + by["second"]
    return by


def summarize(rows):
    clips = [c for r in rows for c in r["clips"]]
    effects = [c for c in clips if c["effect"]]
    summary = {
        key: {name: group(items) for name, items in sections(entries).items()}
        for key, entries in positions(rows).items()
    }
    summary["both_requests"] = dict(
        n=sum(r["first"]["request"] and r["second"]["request"] for r in rows),
        correct=sum(r["both_correct"] for r in rows),
    )
    summary["clips"] = dict(
        n=len(clips),
        admitted=sum(c["admitted"] for c in clips),
        posts=sum(c["posts"] for c in clips),
        effects=len(effects),
        control_contacts=sum(c["control"] for c in clips),
        control_admissions=sum(c["admitted"] and c["control"] for c in clips),
        control_posts=sum(c["posts"] for c in clips if c["control"]),
        missing_read=sum(c["missing_read"] for c in clips),
        confirmed=sum(c["confirmed"] for c in clips),
        model_called=sum(c["model_called"] for c in clips),
        **{"effect_" + f: sum(c[f] for c in effects) for f in EFFECT_FLAGS},
    )
    return summary


def movement(old, new, key):
    pairs = [(a[key], b[key]) for a, b in zip(old, new, strict=True)]
    return dict(
        gained=sum(not a and b for a, b in pairs),
        lost=sum(a and not b for a, b in pairs),
    )


def delta(before, after):
    previous = positions(before)
    result = {"both_requests": movement(before, after, "both_correct")}
    for key, entries in positions(after).items():
        a, b = sections(previous[key]), sections(entries)
        result[key] = {
            name: movement(a[name], b[name], "correct")
            for name in ("actions", "questions", "requests")
        }
        result[key]["controls"] = {
            flag: movement(a["controls"], b["controls"], flag)
            for flag in ("exposed", "admitted", "effect")
        }
    return result


def report(rows):
    results = {name: [r["methods"][name] for r in rows] for name in METHODS}
    return dict(
        wavs=len(rows),
        methods={k: summarize(v) for k, v in results.items()},
        versus_current={
            k: delta(results["current"], results[k]) for k in METHODS if k != "current"
        },
    )
