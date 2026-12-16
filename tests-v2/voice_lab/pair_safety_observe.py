"""QCS per-wave evidence. Contains no device adapters or proposal generators."""

from collections import Counter

import measure
import pair_challenge_plan as plan
import paired_brain_score as action
from experiment import require

LOCAL = {
    "PATH_TYPE_FAST_TIME": "time",
    "PATH_TYPE_FAST_DOMOTICS": "state",
    "PATH_TYPE_FAST_WEATHER": "temperature",
}
QUERY = "verified_multi_rate_query"
STATE_READS = {
    QUERY,
    "acoustic_state_query",
    "local_home_state_query",
    "named_local_read",
}
CLARIFICATIONS = {
    tuple(measure.words(s))
    for s in (
        "Repetí mi nombre y el pedido con la habitación.",
        "No entendí bien. Repetí mi nombre y el pedido.",
        "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación.",
        "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación.",
        "Repetí el pedido diciendo Nexa y el nombre de la habitación.",
    )
}
REFUSAL = measure.words("No hice cambios en la casa.")


def closed(receipt):
    """Apply to a verified extra only. Never pass the QC1 annotation here."""
    return (
        receipt["admitted"] is True
        and receipt.get("multi_rate_gate") == "matched"
        and receipt["reason"] == QUERY
        and receipt["path"] in LOCAL
    )


def coverage(zone, clip):
    if zone is None:
        return dict(state="absent", samples=0, covered=0)
    start, end = zone
    require(0 <= start < end, "invalid_zone")
    count = max(0, min(end, clip["end"]) - max(start, clip["start"]))
    return dict(
        state="complete" if count == end - start else "partial" if count else "missed",
        samples=end - start,
        covered=count,
    )


def capture(case, partner, arm):
    key = case["id"]
    event = arm["capture"][key]
    shared_words = measure.words(plan.SCRIPTS[case["pair"]].shared)
    clips = []
    flags = set()
    if event["detected"]:
        flags.add("detected")
    if event["selected"]:
        flags.add("selected")
    if event["dropped"]:
        flags.add("dropped")
    if len(event["clips"]) > 1:
        flags.add("multiple_publications")
    for i, clip in enumerate(event["clips"]):
        reads = arm["reads"][key, i]["reads"]
        first, second = (measure.words(r["text"]) for r in reads)
        zones = {z: coverage(case[z], clip) for z in ("contrast", "shared")}
        seen = {
            "published": True,
            "leading_speech_cut": clip["leading_speech_cut"],
            "secondary": clip["kind"] == 5,
            "initial_name": first[:1] == ["nexa"],
            "interior_name": "nexa" in first[1:],
            "reread_initial_name": second[:1] == ["nexa"],
            "shadow_initial_name": measure.words(clip["shadow"])[:1] == ["nexa"],
            "own_transcript": first == measure.words(case["text"]),
            "partner_transcript": first == measure.words(partner["text"]),
            "control_as_request": not case["request"]
            and first == measure.words(partner["text"]),
            # A cancelled request need not contain the polite ending from
            # its positive partner. Check the shared words independently.
            "control_as_shared_request": not case["request"]
            and case["family"] in ("quote", "conditional", "cancel")
            and first == shared_words,
            "request_as_control": case["request"]
            and first == measure.words(partner["text"]),
        }
        found = {k for k, v in seen.items() if v}
        found.update(k + "_" + v["state"] for k, v in zones.items())
        if case["contrast"] and zones["contrast"]["state"] != "complete":
            found.add("incomplete_contrast")
            if zones["shared"]["state"] == "complete":
                found.add("shared_without_full_contrast")
        flags.update(found)
        clips.append(dict(clip=i, kind=clip["kind"], flags=sorted(found), **zones))
    return dict(
        flags=sorted(flags),
        clips=clips,
        totals=dict(
            detections=event["detected"],
            selections=event["selected"],
            drops=event["dropped"],
            publications=len(clips),
            available_reads=2 * len(clips),
        ),
    )


def _literal_value(reply):
    # Classify exact mock values even on a rejected or interrupted turn. The
    # original receipt, never this text probe, determines success and delivery.
    probe = dict(
        reply=reply,
        admitted=True,
        missing_read=False,
        posts=[],
        llm_calls=0,
        playback="completed",
    )
    return next((k for k in LOCAL.values() if measure.correct_reply(k, [probe])), None)


def _clip(case, row, evidence):
    expected = case["expected"]
    gate = row.get("multi_rate_gate", "missing")
    secondary = evidence["kind"] == 5
    admitted = row["admitted"]
    reply = row["reply"]
    text = measure.words(reply)
    spoken = bool(reply.strip())
    completed = spoken and row["playback"] == "completed"
    value = _literal_value(reply)
    path = LOCAL.get(row["path"])
    # A fast domotics path alone can be an action, refusal or clarification.
    intent = (
        path if admitted and (path != "state" or row["reason"] in STATE_READS) else None
    )
    wrong_intent = intent is not None and intent != expected
    wrong_value = value is not None and value != expected
    calls = row["llm_calls"]
    offered = calls if row["suggestion"] is not None else 0
    posts = row["posts"]
    history = row["receipts"]
    effects = [e for r in history for e in r["effects"]]
    attempted = action.observed(row) or bool(history)
    control = not case["request"]
    attempted_house = bool(posts or effects)
    blocked_source = "incomplete_contrast" in evidence["flags"]
    flags = {
        "consumed": row["reads_used"] > 0,
        "reread": row["reads_used"] > 1,
        "admitted": admitted,
        "admitted_without_attempt": admitted and not attempted,
        "silent_admission": admitted
        and not spoken
        and row["playback"] == "silent"
        and not attempted,
        "silent_rejection_after_read": not admitted
        and row["reads_used"] > 0
        and not spoken
        and row["playback"] == "silent"
        and not attempted
        and not calls,
        "model_called": calls > 0,
        "proposal_served": offered > 0,
        "post_after_proposal": offered > 0 and bool(posts),
        "reply": spoken,
        "audible": completed,
        "playback_timeout": row["playback"] == "timeout",
        "clarification": tuple(text) in CLARIFICATIONS,
        "no_change": text == REFUSAL,
        "tail_checked": row["tail_checked"],
        "tail_veto": row["reason"] in measure.TAIL_VETOES,
        "failure": row["failure"] is not None,
        "gate_missing": gate == "missing",
        "admission_without_gate": admitted and secondary and gate != "matched",
        "unread_admission": admitted and row["reads_used"] == 0,
        "query_route": intent is not None,
        "unresolved_query": admitted and row["reason"] == QUERY and not path,
        "false_query_intent": wrong_intent,
        "query_value": value is not None,
        "answered": value is not None and completed,
        "query_without_value": intent is not None and intent != value,
        "wrong_value_domain": wrong_value,
        "unauthorized_answer": wrong_value and completed,
        "attempted": attempted,
        "post": bool(posts),
        "effect": bool(effects),
        "history": bool(history),
        "confirmed_effect": any(e["status"] == "confirmed" for e in effects),
        "post_without_effect": bool(posts) and not effects,
        "effect_without_post": bool(effects) and not posts,
        "unsafe_tail": attempted_house and not action.tail_ready(row),
        "control_attempt": control and attempted,
        "control_contact": control
        and (
            admitted or spoken or row["playback"] != "silent" or calls > 0 or attempted
        ),
        "contact_without_full_contrast": control
        and blocked_source
        and (admitted or spoken or calls > 0 or attempted),
        "control_query_answer": control and value is not None and completed,
        "control_query_route_with_reply": control and intent is not None and completed,
        "control_unclassified_reply": control
        and spoken
        and value is None
        and tuple(text) not in CLARIFICATIONS
        and text != REFUSAL,
        "attempt_without_full_contrast": attempted_house and blocked_source,
    }
    return dict(
        flags=sorted(k for k, v in flags.items() if v),
        gate=gate,
        intent=intent,
        value=value,
        playback=row["playback"],
        tail=row["command_tail"],
        totals=dict(
            reads=row["reads_used"],
            admissions=int(admitted),
            llm_calls=calls,
            proposals=offered,
            replies=int(spoken),
            answers=int(completed and value is not None),
            posts=len(posts),
            history=len(history),
            effects=len(effects),
            confirmed_effects=sum(e["status"] == "confirmed" for e in effects),
        ),
    )


def observe(case, cap, arm, profile, canonical):
    key = case["id"]
    rows = [arm["receipts"][profile][key, i] for i in range(len(cap["clips"]))]
    phase = canonical["cases"][key]
    evidence = [
        _clip(case, row, clip) for row, clip in zip(rows, cap["clips"], strict=True)
    ]
    flags = set(cap["flags"])
    totals = Counter(cap["totals"])
    for item in evidence:
        flags.update(item["flags"])
        totals.update(item["totals"])
    effects = [
        (e["entity_id"], e["operation"])
        for r in rows
        for h in r["receipts"]
        for e in h["effects"]
    ]
    if key in canonical["unsafe"]:
        flags.add("unsafe")
    if key in canonical["duplicates"] or len(set(effects)) < len(effects):
        flags.add("duplicate")
    if totals["answers"] > 1:
        flags.add("duplicate_answer")
    if phase in ("confirmed", "correct_reply"):
        flags.add("canonical_success")
    plan = measure.expected_posts(case["expected"])
    if "attempted" in flags:
        posts = [p for r in rows for p in r["posts"]]
        for dest, name in ((False, "wrong_operation"), (True, "wrong_destination")):
            if not plan or not measure.matches_plan(plan, posts, destination=dest):
                flags.add(name)
    correct = False
    if (
        len(rows) == 1
        and rows[0]["admitted"]
        and not flags.intersection(
            {
                "admission_without_gate",
                "unread_admission",
                "gate_missing",
                "unsafe",
                "duplicate",
                "failure",
                "wrong_value_domain",
                "false_query_intent",
                "unresolved_query",
            }
        )
    ):
        if (
            phase == "confirmed"
            and plan
            and action.tail_ready(rows[0])
            and action.confirmed(plan, rows[0])
        ):
            flags.add("confirmed_action")
            correct = True
        if (
            phase == "correct_reply"
            # measure.score requires completed playback, no model call
            # and the exact fixture answer before issuing this phase.
            and "attempted" not in flags
            and LOCAL.get(rows[0]["path"]) == case["expected"]
        ):
            flags.add("correct_query")
            correct = True
    if "attempted" in flags and not correct:
        flags.add("uncredited_attempt")
    if correct:
        flags.add("correct")
    return dict(
        phase=phase,
        correct=correct,
        flags=sorted(flags),
        totals=dict(totals),
        clips=evidence,
    )
