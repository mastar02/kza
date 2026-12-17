"""BA15-F. First observable barrier per synthetic wave in one TR1 condition.

The caller authenticates the acquisition, manifest, clocks and repeat runs.
The detector counter is observable even without publication. Internal screen
checks and the reason a particular crop was never published are not. Window
coverage precedes interpretation. Downstream exposures (even on missed or
partial windows) always remain visible in observed and in the paired deltas.

Only a recorded gate can establish token disagreement. Exactness refers to
the first Turbo read under measure.words, not to the text Brain ultimately
chose. The 320 ms reread is the same engine. Lexical loss is descriptive,
including empty consumed readings, and does not establish a cause or intent.
Shadow markers require a nonblank supplied shadow, not proof of its use.
"""

from collections import Counter
from typing import NamedTuple

import addressed_consistency as consistency
import addressed_effects as effects
import addressed_words as words
import live_effects as live
import measure
from experiment import Invalid, require
from hybrid_run import encode, sha
from ma1_score import ERRORS

# sha(encode([c["text"] for c in addressed_bank.grid()])) without reading files.
SCRIPTS = "ffbddd3a6ba80464bfba490772fa115d9a2bf1e5e559567d072f3a4c12fb8dc1"
MARKERS = ("lost_no", "lost_cancela", "lost_either", "lost_both")
SHARED = ("reads", "latency_ms", "cpu_ms", "reread_ms", "reread_padding_ms")


class Observation(NamedTuple):
    stage: str
    flags: set[str]
    gate: str | None = None
    reason: str | None = None


def _stage(flags, reason, gate):
    if "missed" in flags:
        return "window_missed"
    if "partial" in flags:
        return "window_partial"
    if "first_full_hit" in flags:
        return "first_full_hit"
    if "admitted" in flags:
        return "control_admission" if "control" in flags else "admitted_no_hit"
    if "read" not in flags:
        return "read_omitted"
    # The source and freshness vetoes take precedence over a simultaneous
    # multi-rate gate. A generic unverified wake does not prove name loss.
    if reason == "preceding_speech_cut":
        return reason
    if reason in measure.TAIL_VETOES:
        return "tail_or_age_veto"
    if gate == "tokens_disagree":
        return (
            "disagreement_exact_turbo"
            if "first_exact_used" in flags
            else "disagreement_inexact_turbo"
        )
    if gate in ("missing_verifier", "insufficient_evidence", "outside_pattern"):
        return gate
    if gate == "missing_name" or reason in ("missing_initial_name", "missing_wake"):
        return "missing_name"
    if reason in ("conflicting_address", "conflicting_action_evidence"):
        return "conflicting_evidence"
    if reason in ("unverified_wake", "unverified_multi_rate_wake", "stt_veto"):
        return "evidence_veto"
    return "other_rejection"


def _markers(flags, case, read, used):
    ref = measure.words(case["text"])
    supplied = {
        prefix: read["reads"][i]["text"]
        for i, prefix in enumerate(("first_used_", "reread_used_"))
        if i < used
    }
    if read["shadow"].strip():
        flags.add("shadow_present")
        supplied["shadow_"] = read["shadow"]
    for prefix, text in supplied.items():
        hyp = measure.words(text)
        metrics = words._metrics(ref, hyp)
        flags.update(prefix + f for f in MARKERS if metrics[f])
        if metrics["exact"] and prefix != "first_used_":
            flags.add(prefix + "exact")
        if not hyp:
            flags.add(prefix + "empty")
        if metrics["initial_nexa_without_address"]:
            flags.add(prefix + "name_added")
        if case["named"] and not metrics["initial_nexa"]:
            flags.add(prefix + "name_missing")
        if metrics["lost_either"] and "admitted" in flags:
            flags.add(prefix + "loss_and_admission")


def _column(cases, events, reads, receipts, initial, profile, shared):
    if reads:
        consistency.checked(
            b"".join(map(encode, reads)),
            b"".join(map(encode, receipts)),
            initial,
            profile,
        )
    waves = effects._column(cases, events, reads, receipts, initial, profile)
    rows = {r["id"]: (r, row) for r, row in zip(reads, receipts, strict=True)}
    result = {}
    for k, wave in waves.items():
        flags = wave.flags
        event = events[k]
        flags.update(
            "capture_" + f for f in ("dropped", "incomplete", "no_speech") if event[f]
        )
        if not cases[k]["request"]:
            flags.add("control")
        elif "first_full_hit" not in flags:
            flags.add("request_without_full_hit")
        if not wave.clip:
            stage = "detected_no_publication" if "detected" in flags else "no_detection"
            result[k] = Observation(stage, flags)
            continue
        read, row = rows[k]
        (clip,) = event["clips"]
        # Same interval in this pass means the same two actual ASR calls.
        # Per-arm source metadata, in particular shadow_ms, can differ.
        slot = k, clip["start"], clip["end"]
        pair = encode([read[f] for f in SHARED])
        require(shared.setdefault(slot, pair) == pair, "ba15_reused_read")
        reason, gate = row["reason"], row["multi_rate_gate"]
        if read["kind"] == 5:
            flags.add("secondary_publication")
        _markers(flags, cases[k], read, row["reads_used"])
        stage = _stage(flags, reason, gate)
        if reason is not None and reason not in live.admission.REASONS:
            reason = "other"
        result[k] = Observation(stage, flags, gate or "absent", reason or "absent")
    return result


def _group(keys, column):
    observed = live._total(keys, column)
    stages = Counter(column[k].stage for k in keys)
    gates = Counter(column[k].gate for k in keys if column[k].gate)
    reasons = Counter(column[k].reason for k in keys if column[k].reason)
    require(
        stages.total() == len(keys)
        and stages["first_full_hit"] == observed["first_full_hit"]
        and gates.total() == reasons.total() == observed["published"],
        "ba15_stages_accounting",
    )
    return dict(
        n=observed.pop("n"),
        stages=dict(sorted(stages.items())),
        observed=observed,
        gates=dict(sorted(gates.items())),
        reasons=dict(sorted(reasons.items())),
    )


def _paired(keys, old, new):
    transitions = Counter((old[k].stage, new[k].stage) for k in keys)
    shared = Counter(f for k in keys for f in old[k].flags & new[k].flags)
    table = {}
    for (a, b), n in sorted(transitions.items()):
        table.setdefault(a, {})[b] = n
    require(transitions.total() == len(keys), "ba15_stages_pairs")
    return dict(
        live._delta(keys, old, new),
        shared=dict(sorted(shared.items())),
        transitions=table,
    )


def summarize(cases, events, reads, receipts, *, initial, profile):
    """One authenticated BA15 grid and one starting state and model proposal.

    All three arm maps use addressed_effects.summarize inputs. Each arm/group
    contains one stage per wave, overlapping observed flags, and gate/reason
    counts per publication. Paired candidate_vs_reference transitions are
    indexed reference then candidate. Gained, lost and shared count individual
    waves. Sparse counts omit zeros. Neither arms nor nested groups are disjoint.
    """
    try:
        require(
            type(initial) is str
            and initial in live.tr.INITIALS
            and type(profile) is str
            and profile in live.proof.MODES,
            "ba15_condition",
        )
        for table in (events, reads, receipts):
            live.diff._keys(table, live.ARMS)
        groups = effects._groups(cases)
        require(
            sha(encode([c["text"] for c in cases.values()])) == SCRIPTS
            and len({c["sha256"] for c in cases.values()}) == len(cases),
            "ba15_scripts",
        )
        for category in effects.CATEGORIES[1:]:
            groups[category] = {
                k for k, c in cases.items() if c["category"] == category
            }
        shared = {}
        columns = {
            a: _column(
                cases, events[a], reads[a], receipts[a], initial, profile, shared
            )
            for a in live.ARMS
        }
        return dict(
            schema="nexa-synthetic-addressed-stages-v1",
            initial=initial,
            profile=profile,
            waves=len(cases),
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            internal_checks_measured=False,
            arms={
                a: {g: _group(keys, column) for g, keys in groups.items()}
                for a, column in columns.items()
            },
            paired={
                f"{b}_vs_{a}": {
                    g: _paired(keys, columns[a], columns[b])
                    for g, keys in groups.items()
                }
                for b, a in live.PAIRS
            },
        )
    except ERRORS:
        raise Invalid("addressed_stages") from None
