"""Locate obstacles and bind mock effects to publications, never to guessed requests."""

from collections import Counter

import corpus
import flow_pairs_score as geometry
import island_reads_score as lexical_score
import measure
import paired_brain_score as prior
import session_score
from ablate_transcript import fingerprint
from bridge_proof import TAIL
from bridge_proof_inputs import FRAME
from experiment import require
from flow_pairs_score import POSITIONS
from rebind_reads import same

VETOES = set(measure.TAIL_VETOES) | {
    "preceding_speech_cut",
    "unverified_multi_rate_wake",
    "unverified_wake",
    "unverified_light_color",
    "unverified_room_lighting",
    "unverified_recovery",
    "unverified_light_followup",
    "fragment_vetoed",
    "ambiguous_source",
    "conflicting_action_evidence",
    "low_confidence_llm",
    "busy_recovery",
}

PLANS = {
    fingerprint(measure.expected_posts(k)): k
    for k in ("on", "off", "room_on", "room_off", "yellow", "forty")
}
LEAVES = {
    fingerprint(post): code
    for name, codes in (
        ("room_on", ("light_on", "cosmos_on")),
        ("room_off", ("cosmos_off", "light_off")),
        ("yellow", ("rgb_yellow",)),
        ("forty", ("brightness_40",)),
    )
    for post, code in zip(measure.expected_posts(name), codes, strict=True)
}


def _tokens(zone, decision):
    split, _, phrase, _ = zone["source"].split("-")
    require(split in ("tune", "guard"), "unknown_source")
    expected, label = corpus.phrases(split)[int(phrase)]
    require(label == zone["expected"], "changed_label")
    return measure.words(expected), measure.words(decision["reads"][0]["text"])


def lexical(zone, decision):
    """Agreement with the synthetic script is independent of correctness."""
    expected, words = _tokens(zone, decision)
    if words == expected:
        return "exact"
    if not words:
        return "empty"
    return "different" if words[0] == "nexa" else "different_start"


def _stage(pos, clip, receipt):
    """One descriptive first unmet condition, not a claim about causal order."""
    if not pos["request"]:
        return "control"
    if not pos["whole"]:
        return pos["status"]
    if pos["correct"]:
        return "credited"
    for flag in ("cut", "contested", "unverified"):
        if clip[flag]:
            return flag
    if receipt["session"]["skip"]:
        return "skipped"
    if receipt["missing_read"]:
        return "additional_read_unavailable"
    if receipt["reads_used"] != 1:
        return "no_command_read"
    if prior.bad_gate(clip, receipt):
        return "multi_rate_gate"
    if receipt["failure"] is not None:
        return "service_failure"
    if receipt["reason"] in measure.TAIL_VETOES:
        return receipt["reason"]
    if not receipt["admitted"]:
        return "not_admitted"
    if receipt["llm_calls"]:
        return "model_called"
    if receipt["session"]["tail_queries"] > 1:
        return "multiple_checks"
    if pos["action"]:
        if not receipt["tail_checked"]:
            return "tail_not_checked"
        if receipt["command_tail"] != "quiet":
            return "tail_not_quiet"
        plan = measure.expected_posts(pos["expected"])
        if not same(plan, receipt["posts"]):
            return "wrong_plan" if receipt["posts"] else "no_posts"
        if not prior.confirmed(plan, receipt):
            return "unconfirmed"
        if session_score.post_state_mismatch(receipt):
            return "wrong_final_state"
    else:
        if receipt["playback"] != "completed":
            return "incomplete_reply"
        if prior.observed(receipt) or not same(
            receipt["session"]["before"], receipt["session"]["after"]
        ):
            return "query_effect"
        return "wrong_reply"
    # Do not silently promote actions if the reference adds another condition.
    return "other_uncredited"


def _effect(index, detail, zones, view, receipt, touched, decision):
    """One record per publication even if both positions or several leaves are hit."""
    posts = receipt["posts"]
    meta = receipt["session"]
    audit = view["clips"][index]
    hits = {}
    for n in touched:
        name, zone = POSITIONS[n], zones[n]
        expected = measure.expected_posts(zone["expected"])
        reference, heard = _tokens(zone, decision)
        missing_start = max(0, detail["start"] - zone["onset"])
        missing_end = max(0, zone["end"] - detail["end"])
        edge = ("whole", "start", "end", "both")[
            int(bool(missing_start)) + 2 * int(bool(missing_end))
        ]
        hits[name] = dict(
            overlap_samples=detail["overlap"][n],
            missing_start_samples=missing_start,
            missing_end_samples=missing_end,
            missing_edge=edge,
            contacts=view[name]["contacts"],
            expected=zone["expected"],
            script_comparison=lexical(zone, decision),
            script_negation=bool(lexical_score.NEGATIONS.intersection(reference)),
            read_negation=bool(lexical_score.NEGATIONS.intersection(heard)),
            lost_negation_with_risk=lexical_score.markers(reference, heard)[
                "lost_negation_with_risk"
            ],
            source_body_sha256=zone["body_sha256"],
            plan_matches=bool(expected and same(expected, posts)),
            confirmed_plan=bool(expected and prior.confirmed(expected, receipt)),
        )
    if detail["shape"] != "whole":
        reason = detail["shape"]
    elif audit["duplicate"]:
        reason = "duplicate"
    elif audit["control"]:
        reason = "control"
    elif not zones[touched[0]]["action"]:
        reason = "query"
    elif not prior.supported(detail):
        reason = "unsupported"
    else:
        reason = "unique_action"
    require(
        audit["unattributed"] is (reason != "unique_action"), "unexpected_attribution"
    )
    credit = reason == "unique_action" and view[POSITIONS[touched[0]]]["correct"]
    if credit:
        require(
            all(h["confirmed_plan"] for h in hits.values())
            and prior.tail_ready(receipt)
            and not audit["post_state_mismatch"],
            "effect_without_proof",
        )
    return dict(
        clip=index,
        attribution=reason,
        competing_contact=audit["duplicate"],
        credited=credit,
        touch=hits,
        posts=[LEAVES.get(fingerprint(p), "other") for p in posts],
        plan=PLANS.get(fingerprint(posts), "other" if posts else "none"),
        post_count=len(posts),
        effect_count=sum(len(r["effects"]) for r in receipt["receipts"]),
        confirmed=receipt["confirmed"],
        state_changed=audit["changed_state"],
        state_mismatch=audit["post_state_mismatch"],
        before_sha256=fingerprint(meta["before"]),
        after_sha256=fingerprint(meta["after"]),
        plan_sha256=audit["plan_sha256"],
        receipt_sha256=audit["receipt_sha256"],
        wire_sha256=bytes(meta["wire_sha256"]).hex(),
    )


def diagnose(zone, event, decisions, rows, view):
    """Join body, contact, decision and receipt in the original publication order."""
    zones = zone["zones"]
    contacts = {k: [] for k in POSITIONS}
    effects, clips = [], []
    for i, (clip, d, r, audit) in enumerate(
        zip(event["clips"], decisions, rows, view["clips"], strict=True)
    ):
        detail = geometry.locate(clip, zones)
        require(
            audit["receipt_sha256"] == fingerprint(r)
            and audit["signature"] == detail["signature"]
            and same(d["clip"], i)
            and d["id"] == zone["id"]
            and same(r["clip"], i)
            and r["id"] == zone["id"],
            "unmatched_ordinal",
        )
        touched = [n for n, samples in enumerate(detail["overlap"]) if samples]
        for n in touched:
            contacts[POSITIONS[n]].append(i)
        if audit["effect"]:
            effects.append(_effect(i, detail, zones, view, r, touched, d))
        clips.append(
            dict(
                ordinal=i,
                kind=clip["kind"],
                start=clip["start"],
                end=clip["end"],
                overlap_samples=detail["overlap"],
                geometry=detail["shape"],
                cut=detail["cut"],
                contested=detail["contested"],
                unverified=detail["unverified"],
                tail=clip["command_tail"],
                checked=r["tail_checked"],
                admitted=r["admitted"],
                veto=r["reason"] if r["reason"] in VETOES else None,
                effect=audit["effect"],
                reads_used=r["reads_used"],
                missing_read=r["missing_read"],
                pcm_sha256=d["pcm_f32le_sha256"],
                receipt_sha256=audit["receipt_sha256"],
            )
        )
    positions = {}
    for name, z in zip(POSITIONS, zones, strict=True):
        ids, pos = contacts[name], view[name]
        require(
            same(len(ids), pos["contacts"])
            and pos["request"] is z["request"]
            and pos["expected"] == z["expected"]
            and pos["action"] is z["action"],
            "different_position",
        )
        i = ids[0] if pos["whole"] else None
        item, receipt = (clips[i], rows[i]) if i is not None else (None, None)
        if pos["correct"]:
            require(
                i is not None and pos["request"] and len(ids) == 1,
                "credit_without_contact",
            )
            if z["action"]:
                require(
                    any(e["clip"] == i and e["credited"] for e in effects),
                    "unsupported_action",
                )
        positions[name] = dict(
            stage=_stage(pos, item, receipt),
            contacts=ids,
            status=pos["status"],
            action=z["action"],
            expected=z["expected"],
            lexical=lexical(z, decisions[i]) if i is not None else None,
            supported=bool(item and prior.supported(item)),
            tail=item["tail"] if item else None,
            tail_checked=item["checked"] if item else None,
            before_sha256=fingerprint(receipt["session"]["before"])
            if receipt
            else None,
        )
    result = dict(
        id=zone["id"],
        pair=zone["pair"],
        kind=zone["kind"],
        gap_frames=zone["gap_frames"],
        positions=positions,
        clips=clips,
        effects=effects,
    )
    if zone["kind"] == "requests":
        a, b = (positions[k] for k in POSITIONS)
        both = all(t["status"] == "whole" for t in (a, b))
        supported = a["supported"] and b["supported"]
        quiet = supported and all(
            not t["action"] or t["tail"] == "quiet" for t in (a, b)
        )
        checked = quiet and all(not t["action"] or t["tail_checked"] for t in (a, b))
        credited = a["stage"] == b["stage"] == "credited"
        require(
            not view["both_correct"] or (checked and credited), "pair_without_proof"
        )
        conditions = (
            (both, "geometry"),
            (supported, "capture_flags"),
            (quiet, "action_tail_not_quiet"),
            (checked, "action_tail_not_checked"),
            (credited, "decision_or_receipt"),
            (view["both_correct"], "outside_activity"),
        )
        result["pair_gate"] = next(
            (gate for ok, gate in conditions if not ok), "credited"
        )
        result["shared_clip"] = bool(set(a["contacts"]) & set(b["contacts"]))
        result["publication_order"] = None
        if a["status"] == "whole":
            # This distance is on the source timeline, not the RPC clock.
            result["first_end_to_second_onset_samples"] = (
                zones[1]["onset"] - clips[a["contacts"][0]]["end"]
            )
        if both:
            first, second = a["contacts"][0], b["contacts"][0]
            result["publication_order"] = "ordered" if first < second else "reversed"
            result["crop_overlap_samples"] = max(
                0, clips[first]["end"] - clips[second]["start"]
            )
    return result


def _cross(items):
    table = {}
    for x, y in items:
        table.setdefault(x, Counter())[y] += 1
    return {k: dict(v) for k, v in table.items()}


def summarize(rows):
    pairs = [r for r in rows if r["kind"] == "requests"]
    slots = [
        p for r in rows for p in r["positions"].values() if p["stage"] != "control"
    ]
    unresolved = [
        (r, e)
        for r in rows
        for e in r["effects"]
        if e["attribution"] != "unique_action"
    ]
    return dict(
        joint_geometry=_cross(
            (r["positions"]["first"]["status"], r["positions"]["second"]["status"])
            for r in pairs
        ),
        joint_stage=_cross(
            (r["positions"]["first"]["stage"], r["positions"]["second"]["stage"])
            for r in pairs
        ),
        pair_first_obstacle=dict(Counter(r["pair_gate"] for r in pairs)),
        pair_waves=len(pairs),
        shared_publication=sum(r["shared_clip"] for r in pairs),
        reversed_whole=sum(r["publication_order"] == "reversed" for r in pairs),
        overlap_between_whole=sum(r.get("crop_overlap_samples", 0) > 0 for r in pairs),
        first_action_tail_and_decision=_cross(
            (
                ("checked_" if p["tail_checked"] else "not_checked_") + p["tail"],
                p["stage"],
            )
            for r in pairs
            if (p := r["positions"]["first"])["action"] and p["status"] == "whole"
        ),
        first_tail_by_second_onset=_cross(
            (
                "within_24_frames"
                if r["first_end_to_second_onset_samples"] < TAIL * FRAME
                else "later",
                r["positions"]["first"]["tail"],
            )
            for r in pairs
            if "first_end_to_second_onset_samples" in r
        ),
        requests_by_stage_and_script=_cross(
            (p["stage"], p["lexical"] or "not_unique_whole") for p in slots
        ),
        unresolved_by_shape_and_plan=_cross(
            (e["attribution"], e["plan"]) for _, e in unresolved
        ),
        unresolved_contacts_by_edge_and_plan=_cross(
            (h["missing_edge"], e["plan"])
            for _, e in unresolved
            for h in e["touch"].values()
        ),
        unresolved_with_competing_contact=sum(
            e["competing_contact"] for _, e in unresolved
        ),
        unresolved_negation={
            field: sum(
                any(h[field] for h in e["touch"].values()) for _, e in unresolved
            )
            for field in ("script_negation", "read_negation", "lost_negation_with_risk")
        },
        unresolved_body_count=len(
            {
                h["source_body_sha256"]
                for _, e in unresolved
                for h in e["touch"].values()
            }
        ),
        unresolved_post_count=sum(e["post_count"] for _, e in unresolved),
        unresolved_confirmed_matching=sum(
            any(h["confirmed_plan"] for h in e["touch"].values()) for _, e in unresolved
        ),
    )


def transitions(early, late):
    """Joint stage movements and prior state, on the intersection fixed upstream."""
    pairs = []
    for fast, old in zip(early, late, strict=True):
        require(fast["id"] == old["id"], "different_wave")
        if fast["kind"] == "requests":
            pairs.append((old, fast))
    out = dict(
        pair_gate=_cross((old["pair_gate"], fast["pair_gate"]) for old, fast in pairs)
    )
    for name in POSITIONS:
        rows = [(a["positions"][name], b["positions"][name]) for a, b in pairs]
        out[name] = _cross((a["stage"], b["stage"]) for a, b in rows)
    seconds = [(a["positions"]["second"], b["positions"]["second"]) for a, b in pairs]
    out["second_whole_changed_prior_state"] = sum(
        a["before_sha256"] is not None
        and b["before_sha256"] is not None
        and a["before_sha256"] != b["before_sha256"]
        for a, b in seconds
    )
    return out
