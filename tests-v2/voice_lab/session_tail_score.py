"""Only compare tail states inside the same acquisition, WAV and publication."""

from collections import Counter, defaultdict

import flow_pairs_bank as bank
import measure
import paced_tail_score as tail
import paired_brain_score as paired
import session_score as session
from ablate_transcript import fingerprint, semantic
from experiment import require
from flow_pairs_score import POSITIONS
from rebind_reads import same
from session_tail_inputs import ARMS


def timings(selected):
    return tail.moments([s for r in selected for s in r["samples"]])


def coverage(rows):
    selected = [r for r in rows if r["exclusion"] is None]
    excluded = [r for r in rows if r["exclusion"] is not None]

    def population(group):
        slots = [r["positions"][n] for r in group for n in POSITIONS]
        return dict(
            wavs=len(group),
            prior_clips=sum(r["prior_clips"] for r in group),
            current_clips=sum(r["current_clips"] for r in group),
            **{
                name: dict(
                    n=len(items),
                    prior=dict(Counter(i["prior_status"] for i in items)),
                    current=dict(Counter(i["status"] for i in items)),
                )
                for name, items in paired.sections(slots).items()
            },
        )

    return dict(
        wavs=len(rows),
        paired=population(selected),
        unpaired=population(excluded),
        excluded_by_reason=dict(Counter(r["exclusion"] for r in excluded)),
        paired_no_publication=sum(not r["current_clips"] for r in selected),
        observations=timings(selected),
    )


def behavior(r):
    # Compare decisions, playback, calls, effects and state. Request IDs are
    # fresh in each house, their count/uniqueness is checked on receipt load.
    info = {k: v for k, v in r["session"].items() if k != "request_ids"}
    return fingerprint(semantic(r) | {"session": info})


def view(zone, event, rows):
    v = session.evaluate(event, zone["zones"], rows, [None] * len(rows))
    for clip, r in zip(v["clips"], rows, strict=True):
        clip.update(
            wire_sha256=bytes(r["session"]["wire_sha256"]).hex(),
            behavior_sha256=behavior(r),
            command_tail=r["command_tail"],
            checked=r["tail_checked"],
            effect_denied=clip["effect"] and not r["admitted"],
            effect_unconfirmed=clip["effect"] and not r["confirmed"],
            effect_vetoed=clip["effect"] and r["reason"] in measure.TAIL_VETOES,
        )
    return v


def cases(method, profile, zones, arms, receipts):
    old, new = (arms[k][0] for k in ARMS)
    require(list(old) == list(new), "unpaired_session")
    for key in old:
        z = zones[key]
        views = {}
        for arm in ARMS:
            event = arms[arm][0][key]
            rows = [receipts[arm][key, i] for i in range(len(event["clips"]))]
            views[arm] = view(z, event, rows)
        equal = True
        invariant = changes = 0
        for a, b in zip(views["late"]["clips"], views["250"]["clips"], strict=True):
            require(a["wire_sha256"] == b["wire_sha256"], "changed_audio_packet")
            equal &= a["command_tail"] == b["command_tail"]
            invariant += equal
            changes += equal and a["behavior_sha256"] != b["behavior_sha256"]
        yield dict(
            id=key,
            sha256=z["sha256"],
            gap_frames=z["gap_frames"],
            pair=z["pair"],
            kind=z["kind"],
            method=method,
            profile=profile,
            identical_prefix_clips=invariant,
            changed_on_identical_prefix=changes,
            arms=views,
        )


def arm_summary(rows):
    result = paired.summarize(rows)
    clips = [c for row in rows for c in row["clips"]]
    result["clips"].update(
        {
            k: sum(c[k] for c in clips)
            for k in (
                "effect_denied",
                "effect_unconfirmed",
                "effect_vetoed",
                "post_state_mismatch",
                "same_post_different_id",
                "original_skipped",
                "multiple_tail_queries",
                "changed_state",
                "posts_without_state_change",
            )
        }
    )
    result["by_tail"] = {}
    for state in measure.TAIL_STATES:
        items = [c for c in clips if c["command_tail"] == state]
        result["by_tail"][state] = dict(
            n=len(items),
            checked=sum(c["checked"] for c in items),
            admitted=sum(c["admitted"] for c in items),
            effects=sum(c["effect"] for c in items),
            posts=sum(c["posts"] for c in items),
        )
    return result


def contrast(rows):
    # session_score.difference uses signatures containing command_tail. Here
    # that is the treatment itself. Pair by validated slot and wire instead.
    left, right = ([r["arms"][arm] for r in rows] for arm in ARMS)
    a, b = ([c for v in side for c in v["clips"]] for side in (left, right))
    diff = paired.delta(left, right)
    diff["clips"] = dict(
        n=len(a),
        identical_prefix=sum(r["identical_prefix_clips"] for r in rows),
        changed_on_identical_prefix=sum(r["changed_on_identical_prefix"] for r in rows),
        **{
            k + "_changed": sum(x[k] != y[k] for x, y in zip(a, b, strict=True))
            for k in ("reply_sha256", "plan_sha256", "verdict_sha256", "confirmed")
        },
        **{
            k: paired.movement(a, b, k)
            for k in ("admitted", "checked", "effect", "effect_denied")
        },
    )
    return diff


def first_change(samples):
    """Partition whole WAVs once, even if several observations differ."""
    for sample in samples:
        late = sample[ARMS["late"]]["state"]
        early = sample[ARMS["250"]]["state"]
        if late != early:
            change = f"{late}_to_{early}"
            time = tail.contrast([sample], ARMS["250"])
            return change + ("_compatible_expiry" if time["compatible_expiry"] else "")
    return "same"


def by_transition(rows, population):
    groups = defaultdict(list)
    for case, record in zip(rows, population, strict=True):
        groups[first_change(record["samples"])].append(case)
    result = {}
    for key, subset in groups.items():
        d = contrast(subset)
        result[key] = dict(
            wavs=len(subset),
            both_requests=d["both_requests"],
            effects=d["clips"]["effect"],
            **d["total"],
        )
    return result


def report(rows, population):
    selected = [r for r in population if r["exclusion"] is None]
    require(
        same([r["id"] for r in rows], [r["id"] for r in selected]),
        "wrong_scored_population",
    )
    arms = {k: arm_summary([r["arms"][k] for r in rows]) for k in ARMS}
    delta = contrast(rows)
    alerts = []
    if len(rows) != len(population):
        alerts.append("unpaired_wavs")
    if not delta["clips"]["n"]:
        alerts.append("no_paired_publications")
    if delta["clips"]["changed_on_identical_prefix"]:
        alerts.append("changed_on_identical_prefix")
    for key in ("actions", "questions", "requests"):
        if delta["total"][key]["lost"]:
            alerts.append("lost_" + key)
    if delta["both_requests"]["lost"]:
        alerts.append("lost_pairs")
    for key, changes in delta["total"]["controls"].items():
        if changes["gained"]:
            alerts.append("new_control_" + key)
    readings = timings(selected)["reads"]
    for arm, data in arms.items():
        if readings[arm]["over_budget"]:
            alerts.append(arm + "_read_over_budget")
        c = data["clips"]
        for key in (
            "control_admissions",
            "effect_denied",
            "effect_unconfirmed",
            "effect_vetoed",
            "post_state_mismatch",
            "multiple_tail_queries",
            *("effect_" + flag for flag in paired.EFFECT_FLAGS),
        ):
            if c[key]:
                alerts.append(arm + "_" + key)
    return dict(
        wavs=len(rows),
        arms=arms,
        late_to_250=delta,
        by_first_change=by_transition(rows, selected),
        alerts=alerts,
    )


def by_gap(summarize, *groups):
    return dict(
        overall=summarize(*groups),
        by_gap={
            str(g): summarize(
                *([r for r in rows if r["gap_frames"] == g] for rows in groups)
            )
            for g in bank.GAPS
        },
    )
