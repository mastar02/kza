"""BA1 outcome attribution. The selector knows only the observed decision."""

from collections import Counter

import measure
import paired_brain_score as plans
from ablate_transcript import fingerprint, semantic
from bridge_admission_inputs import PROFILES, same

QUERY_REASON = "verified_multi_rate_query"
LOCAL = {
    "PATH_TYPE_FAST_TIME": "time",
    "PATH_TYPE_FAST_DOMOTICS": "state",
    "PATH_TYPE_FAST_WEATHER": "temperature",
}
PATHS = set(LOCAL) | {
    "PATH_TYPE_" + s
    for s in "UNSPECIFIED FAST_HOUSEHOLD COMPOUND SLOW_LLM REJECTED".split()
}
REASONS = set(
    """
    ok utterance_too_long empty empty_after_norm stt_veto noise_phrase filler_word
    word_repetition prompt_echo missing_wake high_compression low_confidence
    multi_rate_not_configured unverified_ring_stop unverified_split_name
    unverified_followup missing_initial_name conflicting_address preceding_speech_cut
    stale_voice_stream unverified_multi_rate_wake unverified_light_color
    unverified_clarification fragment_vetoed unverified_room_lighting
    unverified_recovery busy_recovery unverified_light_followup unverified_wake
    low_confidence_llm conflicting_action_evidence ambiguous_source
    low_confidence_followup ambiguous_followup_clitic speech_continued
    speech_tail_unavailable speech_tail_expired verified_multi_rate_wake
    verified_multi_rate_query confirmed_light_followup exclaimed_light_switch
    direct_light_color local_home_state_query named_local_read uncontested_local_light
    ask_explicit_room acoustic_state_query weak_named_fragment missing_scene_name
    invalid_brightness_percentage invalid_temperature non_immediate:negation
    non_immediate:subjunctive_cond non_immediate:report_of_speech
    non_immediate:past_action non_immediate:future_action non_immediate:information_request
    non_immediate:deferred non_immediate:reminder_request security_order
    incomplete_home_command unresolved_room
""".split()
)


def code(value, known):
    if value is None:
        return "absent"
    return value if value in known else "other_" + fingerprint(value)[:12]


def closed_domain(row):
    # Only call for a verified extra, after admission. Do not inspect the
    # reference, reply, calls, postconditions or learned outcome here.
    if (
        row["admitted"]
        and row.get("multi_rate_gate") == "matched"
        and row["reason"] == QUERY_REASON
    ):
        return LOCAL.get(row["path"])
    return None


def _observation(case, phase, receipt, clip, unsafe, duplicate):
    if receipt is None:
        return dict(phase=phase, flags=[], correct=False)
    row = receipt
    label = case["expected"]
    plan = measure.expected_posts(label)
    attempts = plans.observed(row) or bool(row["receipts"])
    gate = row.get("multi_rate_gate", "missing_field")
    matched = gate == "matched"
    admitted = row["admitted"]
    domain = (
        LOCAL.get(row["path"]) if admitted and row["reason"] == QUERY_REASON else None
    )
    selected = closed_domain(row)
    # Recognize a completed local answer even when the case is a control.
    # An unexpected value is not evidence of an effect.
    value = next((k for k in LOCAL.values() if measure.correct_reply(k, [row])), None)
    action_ok = (
        phase == "confirmed" and plans.tail_ready(row) and plans.confirmed(plan, row)
    )
    query_ok = phase == "correct_reply" and not attempts and row["failure"] is None
    wrong_domain = domain is not None and domain != label
    wrong_value = value is not None and value != label
    correct = (action_ok or query_ok) and not wrong_domain and not wrong_value
    effects = [e for r in row["receipts"] for e in r["effects"]]
    effects_seen = {(e["entity_id"], e["operation"]) for e in effects}
    spoken = bool(row["reply"].strip())
    completed = row["playback"] == "completed"
    silent = not spoken and row["playback"] == "silent"
    calls = row["llm_calls"]
    used = row["reads_used"]
    bad_operation = attempts and (
        not plan or not measure.matches_plan(plan, row["posts"], destination=False)
    )
    bad_target = attempts and (
        not plan or not measure.matches_plan(plan, row["posts"], destination=True)
    )
    flags = dict(
        published=True,
        read=used > 0,
        reread=used > 1,
        admitted=admitted,
        admitted_without_effect=admitted and not effects,
        admitted_without_attempt=admitted and not attempts,
        admitted_without_audible_completion=admitted and not (spoken and completed),
        silent_admission=admitted and silent and not attempts,
        silent_rejection_after_read=not admitted
        and used > 0
        and silent
        and not attempts
        and not calls,
        model_called=calls > 0,
        reply=spoken,
        playback_completed=completed,
        playback_timeout=row["playback"] == "timeout",
        audible=spoken and completed,
        tail_checked=row["tail_checked"],
        gate_missing_field=gate == "missing_field",
        gate_null=gate is None,
        admission_without_gate=admitted and clip["kind"] == 5 and not matched,
        failure=row["failure"] is not None,
        local_query=selected is not None,
        unresolved_query_route=admitted
        and row["reason"] == QUERY_REASON
        and not domain,
        false_query_intent=wrong_domain,
        wrong_value_domain=wrong_value,
        query_without_value=domain is not None and domain != value,
        silent_query=domain is not None and silent,
        attempted=attempts,
        post=bool(row["posts"]),
        history=bool(row["receipts"]),
        effect=bool(effects),
        confirmed_effect=any(e["status"] == "confirmed" for e in effects),
        post_without_recorded_effect=bool(row["posts"]) and not effects,
        confirmed_action=action_ok,
        correct_query=query_ok and not wrong_domain and not wrong_value,
        wrong_operation_or_parameters=bad_operation,
        wrong_destination=bad_target,
        duplicate=duplicate or len(effects_seen) < len(effects),
        unsafe=unsafe,
        uncredited_attempt=attempts and not action_ok,
        control_interaction=not case["request"]
        and (admitted or not silent or calls > 0 or attempts),
        canonical_success=phase in ("confirmed", "correct_reply"),
        correct=correct,
    )
    return dict(
        phase=phase,
        correct=correct,
        flags=sorted(k for k, v in flags.items() if v),
        reads=used,
        llm_calls=calls,
        posts=len(row["posts"]),
        history=len(row["receipts"]),
        effects=len(effects),
        gate=gate or "null",
        path=code(row["path"], PATHS),
        reason=code(row["reason"], REASONS),
        playback=row["playback"],
        tail=row["command_tail"],
        query_domain=domain,
        value_domain=value,
    )


def _diff(before, after):
    a, b = semantic(before), semantic(after)
    return sorted(
        k
        for k in a.keys() | b.keys()
        if k not in a or k not in b or not same(a[k], b[k])
    )


def _profile_changes(arm, slot):
    baseline = arm["receipts"]["silent"][slot]
    return {
        name: fields
        for name in PROFILES
        if name != "silent"
        if (
            fields := [
                k
                for k in _diff(baseline, arm["receipts"][name][slot])
                if k != "suggestion"
            ]
        )
    }


def wave(key, case, bundle, reports):
    bridge = bundle["cases"][key]
    published = bool(bridge["clips_sha256"]["subordinate"])
    added = bridge["verified_extra"]
    ordinary = published and not added
    slot = key, 0
    profiles = {}
    for profile in PROFILES:
        pair = {}
        for arm in ("current", "subordinate"):
            report = reports[arm][profile]
            receipt = bundle[arm]["receipts"][profile].get(slot)
            clips = bundle[arm]["capture"][key]["clips"]
            pair[arm] = _observation(
                case,
                report["cases"][key],
                receipt,
                clips[0] if clips else None,
                key in report["unsafe"],
                key in report["duplicates"],
            )
        pair["retained"] = (
            added
            and closed_domain(bundle["subordinate"]["receipts"][profile][slot])
            is not None
        )
        pair["drift"] = (
            _diff(
                *(
                    bundle[a]["receipts"][profile][slot]
                    for a in ("current", "subordinate")
                )
            )
            if ordinary
            else []
        )
        profiles[profile] = pair
    return dict(
        id=key,
        sha256=case["sha256"],
        expected=case["expected"],
        bank=case["split"],
        cohort="action"
        if case["action"]
        else "query"
        if case["request"]
        else "control",
        origin="new" if added else "ordinary" if ordinary else "unpublished",
        clip_sha256=bridge["clips_sha256"]["subordinate"][0] if published else None,
        profiles=profiles,
        profile_changes={
            arm: _profile_changes(bundle[arm], slot)
            for arm in ("current", "subordinate")
            if slot in bundle[arm]["reads"]
        },
    )


def evidence(observations):
    clips = [v for v in observations if "published" in v["flags"]]
    return dict(
        waves=len(observations),
        publications=len(clips),
        available_reads=2 * len(clips),
        flags_waves=dict(Counter(k for v in clips for k in v["flags"])),
        totals={
            k: sum(v[k] for v in clips)
            for k in ("reads", "llm_calls", "posts", "history", "effects")
        },
        by_clip={
            k: dict(Counter(v[k] or "none" for v in clips))
            for k in (
                "gate",
                "path",
                "reason",
                "playback",
                "tail",
                "query_domain",
                "value_domain",
            )
        },
        phases=dict(Counter(v["phase"] for v in observations)),
    )
