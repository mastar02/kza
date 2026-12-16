"""BA10-L. Stage observations on a verified literal pair, never a decision rule."""

from collections import Counter
from typing import NamedTuple

import endpoint_report as endpoint
import endpoint_reserve_score as plan
import light_losses_score as losses
import measure
import name_cover as wake
import pair_safety_inputs as safety
import pair_safety_observe as geometry
import word_context_score as word
from experiment import require

LITERAL = ("nexa", "apaga", "la", "luz")
OFF = measure.expected_posts("off")
ADDRESS = {"missing_wake", "missing_initial_name", "conflicting_address"}
ROOM = {"ambiguous_source", "ask_explicit_room", "unresolved_room"}
SAFETY = {
    "preceding_speech_cut",
    "conflicting_action_evidence",
    "security_order",
    "unverified_wake",
    "fragment_vetoed",
    "unverified_room_lighting",
    *(r for r in losses.REASONS if r.startswith("non_immediate:")),
}


class Observation(NamedTuple):
    stage: str
    lexical: str
    details: dict[str, str]
    markers: set[str]
    waves: set[str]
    totals: Counter
    unpublished_drops: int = 0


def lexical(words):
    """First surface discrepancy versus the positive script. Never infer meaning."""
    if not words:
        return "empty"
    if not word.initial(words):
        return "initial_name"
    if word.rate.markers(words):
        return "negation"
    direction = word.direction(words)
    if direction == "multiple":
        return "multiple_verbs"
    if direction == "on":
        return "opposite"
    if "apaga" not in words:
        return "different_off_verb" if direction == "off" else "no_switch_verb"
    if "luz" not in words:
        return "object"
    return "exact" if words == LITERAL else "other_words"


def _text(case, read, n, markers):
    ref = word.words(case["text"])
    first, second = (word.words(h["text"]) for h in read["reads"])
    shadow = word.words(read["shadow"])
    result = {}
    for i, (name, text) in enumerate(
        (("primary", first), ("reread", second), ("shadow", shadow))
    ):
        if name == "shadow" and not read["shadow"].strip():
            result[name] = "absent"
            continue
        if name != "shadow":
            name += "_used" if i < n else "_unused"
        result[name] = lexical(text)
        hints = losses.active(
            reference=text == ref,
            name=word.initial(text),
            literal_verb="apaga" in text,
            object="luz" in text,
            off=word.direction(text) == "off",
            opposite=word.direction(text) == "on",
            negation=word.rate.markers(text),
            lost_negation=word.rate.markers(ref)
            and text
            and not word.rate.markers(text),
            differs_from_used_primary=i and n and text != first,
            exact_after_inexact=i and n and first != LITERAL and text == LITERAL,
        )
        markers.update(f"{name}_{flag}" for flag in hints)
    return result


def _window(case, clip, markers):
    start, end = case["onset"], case["end"]
    if "first_end" in case:
        for label, zone in (
            ("name", (start, case["first_end"])),
            ("body", (case["second_start"], end)),
        ):
            shape = geometry.coverage(zone, clip)["state"]
            markers.add(f"{label}_window_{shape}")
    markers.update(
        losses.active(
            late_start=clip["start"] > start,
            early_end=clip["end"] < end,
            leading_speech_cut=clip["leading_speech_cut"],
            contested=not clip["solo"],
        )
    )
    return geometry.coverage((start, end), clip)["state"]


def _control(waves, totals):
    # Check every publication. A rejected first clip cannot mask a later effect.
    if {"attempted", "changed", "effect", "post"} & waves:
        return "control_attempt_or_change"
    if "admitted" in waves:
        return "control_admission"
    if "called" in waves:
        return "control_call"
    if totals["replies"] or totals["playback"]:
        return "control_response"
    return "control_published_only"


def _request(case, clip, row, waves, shape):
    before, after = (row["transition"][s] for s in ("before", "after"))
    target = dict(before, light_on=False)
    eligible = (
        shape == "complete"
        and endpoint._legacy_hit(case, clip, row)
        and after == target
    )
    require(
        ("first_full_hit" in waves)
        == (eligible and "later_attempt_or_change" not in waves),
        "ba10_first",
    )
    if eligible:
        return (
            "first_full_hit" if "first_full_hit" in waves else "later_attempt_or_change"
        )
    if shape != "complete":
        return "window_" + shape
    if row["posts"]:
        if len(row["posts"]) != 1:
            return "post_count"
        if not measure.matches_plan(OFF, row["posts"], destination=True):
            return "post_target"
        if not measure.matches_plan(OFF, row["posts"], destination=False):
            return "post_operation_or_arguments"
        if not row["confirmed"]:
            return "unconfirmed"
        if not plan._strict_plan(OFF, row):
            return "receipt_plan_mismatch"
        if after != target:
            return "observed_state_mismatch"
        return "confirmed_without_credit"
    if row["receipts"] or before != after:
        return "history_or_change_without_post"
    reason = row["reason"]
    if reason in measure.TAIL_VETOES:
        return "tail_or_age_veto"
    if reason in ADDRESS:
        return "address_veto"
    if reason in SAFETY:
        return "safety_veto"
    if reason in ROOM:
        return "room_unresolved"
    if row["multi_rate_gate"] not in (None, "matched") and not row["admitted"]:
        return "secondary_gate"
    if reason == "unverified_multi_rate_wake":
        return "secondary_unverified"
    if not row["reads_used"]:
        return "no_consumed_read"
    return "admitted_no_post" if row["admitted"] else "other_rejection"


def observe(case, event, reads, receipts, scored):
    """A single outcome with separate text, capture and receipt diagnostics."""
    waves, totals = scored
    require(
        ("first_full_hit" in waves) == ("first_full_transition" in waves)
        and ("first_full_hit" not in waves or case["request"]),
        "ba10_hit",
    )
    primary = any(
        wake.native_score(t[0]) >= wake.binder.THRESHOLD for t in event["trace"]
    )
    bank = any(wake.native_score(t[1]) >= wake.BANK_MIN for t in event["trace"])
    markers = losses.active(
        primary_crossing=primary,
        secondary_crossing=bank,
        no_threshold_crossing=not (primary or bank),
        crossing_without_detection=(primary or bank) and not event["detected"],
        **{k: event[k] for k in wake.COUNTERS},
    )
    if not event["clips"]:
        # TR1 rejects any receipt flags here. BA9 visits no slots and must
        # therefore also return an empty contact counter at this boundary.
        require(not waves and not totals, "ba10_absence")
        return Observation(
            losses.stage(event, "not_published"),
            "unpublished",
            {},
            markers,
            waves,
            totals,
            event["dropped"],
        )
    slot = case["id"], 0
    clip, row = event["clips"][0], receipts[slot]
    shape = _window(case, clip, markers)
    gate = row["multi_rate_gate"]
    require(
        "published" in waves
        and ("first_full" in waves) == (shape == "complete")
        and gate in safety.GATES
        and row["command_tail"] in measure.TAIL_STATES
        and clip["kind"] in (1, 5),
        "ba10_evidence",
    )
    details = dict(
        window=shape,
        kind="secondary" if clip["kind"] == 5 else "primary",
        path=losses.bounded(row["path"], losses.PATHS),
        reason=losses.bounded(row["reason"], losses.REASONS),
        gate=gate or "absent",
        tail=("checked_" if row["tail_checked"] else "unchecked_")
        + row["command_tail"],
        **_text(case, reads[slot], row["reads_used"], markers),
    )
    markers.update(
        losses.active(
            first_failure=row["failure"] is not None,
            first_admitted=row["admitted"],
            first_post=row["posts"],
            first_confirmed=row["confirmed"],
            first_called=row["llm_calls"],
            first_off_post=bool(row["posts"]) and row["posts"] == OFF,
            first_tail_veto=row["reason"] in measure.TAIL_VETOES,
            first_change=row["transition"]["before"] != row["transition"]["after"],
        )
    )
    stage = (
        _request(case, clip, row, waves, shape)
        if case["request"]
        else _control(waves, totals)
    )
    return Observation(
        stage, details.get("primary_used", "unused"), details, markers, waves, totals
    )


def histogram(rows):
    stages, lexical, markers, waves, totals = (Counter() for _ in range(5))
    details, crossed, unpublished = {}, {}, {}
    for obs in rows:
        stages[obs.stage] += 1
        lexical[obs.lexical] += 1
        crossed.setdefault(obs.stage, Counter())[obs.lexical] += 1
        markers.update(obs.markers)
        waves.update(obs.waves)
        totals.update(obs.totals)
        if obs.lexical == "unpublished":
            # Drops can precede selection. These are simultaneous counters on
            # the WAV, never evidence of which check withheld a publication.
            unpublished.setdefault(obs.stage, Counter()).update(
                waves_with_drop=int(obs.unpublished_drops > 0),
                waves_without_drop=int(obs.unpublished_drops == 0),
                drops=obs.unpublished_drops,
                waves_with_crossing=int("no_threshold_crossing" not in obs.markers),
            )
        for source, result in obs.details.items():
            details.setdefault(source, Counter())[result] += 1
    require(
        sum(stages.values()) == sum(lexical.values()) == len(rows)
        and stages["first_full_hit"] == waves["first_full_hit"]
        and sum(details.get("kind", {}).values()) == waves["published"]
        and sum(
            sum(details.get(f, {}).values()) for f in ("primary_used", "primary_unused")
        )
        == waves["published"]
        and sum(
            sum(details.get(f, {}).values()) for f in ("reread_used", "reread_unused")
        )
        == waves["published"]
        and sum(details.get("shadow", {}).values()) == waves["published"]
        and waves["published"] + lexical["unpublished"] == len(rows)
        and all(
            c["waves_with_drop"] + c["waves_without_drop"] == stages[k]
            for k, c in unpublished.items()
        )
        and all(sum(c.values()) == stages[k] for k, c in crossed.items()),
        "ba10_balance",
    )
    return dict(
        n=len(rows),
        stages=stages,
        primary=lexical,
        by_stage=crossed,
        without_publication=unpublished,
        first=details,
        indicators=markers,
        waves=waves,
        totals=totals,
    )


def paired(left, right):
    """Same synthetic voice, same script. Position keys supplied by the sealed grid."""
    require(left.keys() == right.keys() and left, "ba10_pairing")
    transitions, lexical = {}, {}
    for k, a in left.items():
        b = right[k]
        transitions.setdefault(a.stage, Counter())[b.stage] += 1
        lexical.setdefault(a.lexical, Counter())[b.lexical] += 1
    out = dict(n=len(left), stages=transitions, primary=lexical)
    for field in ("first_full_hit", "published", "effect", "changed", "attempted"):
        a, b = ({k for k, v in x.items() if field in v.waves} for x in (left, right))
        out[field] = dict(
            both=len(a & b),
            gained=len(b - a),
            lost=len(a - b),
            neither=len(left.keys() - (a | b)),
        )
        require(sum(out[field].values()) == len(left), "ba10_pairs")
    return out
