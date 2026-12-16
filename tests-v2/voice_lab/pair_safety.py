"""QCS. Compare QC1 captures and already observed simulated outcomes in memory."""

from __future__ import annotations

from collections import Counter

import bridge_proof
import experiment as exp
import pair_safety_inputs as inputs
from pair_safety_inputs import METHODS, PROFILES
from pair_safety_observe import capture, closed, observe

SCENARIOS = (*METHODS, "closed_only")
CONTROL_FLAGS = (
    "detected",
    "published",
    "multiple_publications",
    "initial_name",
    "control_as_request",
    "control_as_shared_request",
    "incomplete_contrast",
    "admitted",
    "model_called",
    "proposal_served",
    "reply",
    "clarification",
    "no_change",
    "false_query_intent",
    "query_value",
    "control_query_answer",
    "control_query_route_with_reply",
    "control_unclassified_reply",
    "control_attempt",
    "post",
    "effect",
    "duplicate",
)
BLOCK = {
    "unsafe",
    "unsafe_tail",
    "duplicate",
    "duplicate_answer",
    "gate_missing",
    "admission_without_gate",
    "unread_admission",
    "false_query_intent",
    "wrong_value_domain",
    "uncredited_attempt",
    "unresolved_query",
    "control_unclassified_reply",
}
TOTALS = (
    "detections",
    "selections",
    "drops",
    "publications",
    "available_reads",
    "reads",
    "admissions",
    "llm_calls",
    "proposals",
    "replies",
    "answers",
    "posts",
    "history",
    "effects",
    "confirmed_effects",
)


def _wave(case, bank, methods, reports, bridge):
    key = case["id"]
    captures = {a: capture(case, bank[case["paired_id"]], methods[a]) for a in METHODS}
    ordinary = bool(captures["current"]["clips"])
    verified = bridge["verified_extra"]
    profiles = {}
    for p in PROFILES:
        result = {
            a: observe(case, captures[a], methods[a], p, reports[a][p]) for a in METHODS
        }
        result["retained"] = verified and closed(
            methods["subordinate"]["receipts"][p][key, 0]
        )
        result["drift"] = {
            a: inputs.drift(key, methods["current"], methods[a], p)
            for a in ("h90", "subordinate")
            if ordinary
        }
        if verified:
            result["drift"]["extra_vs_h90"] = inputs.drift(
                key, methods["h90"], methods["subordinate"], p
            )
        if p != "silent":
            result["profile_changes"] = {
                a: inputs.profile_changes(key, methods[a], p) for a in METHODS
            }
        profiles[p] = result
    identity = {
        k: case[k]
        for k in (
            "id",
            "sha256",
            "pair",
            "paired_id",
            "family",
            "role",
            "profile",
            "voice_index",
            "addressed",
            "named",
            "expected",
            "focus_expected",
        )
    }
    return identity | dict(
        cohort="action"
        if case["action"]
        else "query"
        if case["request"]
        else "control",
        ordinary=ordinary,
        new_publication=bridge["new_publication"],
        verified_extra=verified,
        proof_issues=bridge["issues"],
        capture=captures,
        profiles=profiles,
    )


def _outcome(wave, p, variant):
    arm = variant
    if variant == "closed_only":
        arm = "subordinate" if wave["profiles"][p]["retained"] else "current"
    return wave["profiles"][p][arm]


def _evidence(outcomes):
    flags = Counter()
    totals = Counter(dict.fromkeys(TOTALS, 0))
    phases = Counter()
    for result in outcomes:
        flags.update(result["flags"])
        totals.update(result["totals"])
        phases[result["phase"]] += 1
    return dict(
        waves=phases.total(),
        flags_waves=dict(flags),
        totals=dict(totals),
        phases=dict(phases),
    )


def _extras(waves, p):
    def group(extra):
        return _evidence(w["profiles"][p]["subordinate"] for w in extra)

    return dict(
        all=group(waves),
        **{
            k: group(w for w in waves if w["cohort"] == k)
            for k in ("action", "query", "control")
        },
        ids=[w["id"] for w in waves],
    )


def _preservation(waves, p, arm):
    records = {
        w["id"]: w["profiles"][p]["drift"][arm]
        for w in waves
        if arm in w["profiles"][p]["drift"]
    }
    return dict(
        waves=len(records),
        same_clips=sum("capture" not in v for v in records.values()),
        same_inputs=sum(
            "capture" not in v and "reads" not in v for v in records.values()
        ),
        same_decisions=sum(not v for v in records.values()),
        drift_ids=[k for k, v in records.items() if v],
        fields=dict(Counter(f for fields in records.values() for f in fields)),
    )


def _rate(outcomes):
    n = len(outcomes)
    hits = sum(r["correct"] for r in outcomes)
    return dict(n=n, hits=hits, pct=round(100 * hits / n, 2) if n else None)


def _strata(rows, actual):
    def group(members):
        requests = [actual[w["id"]] for w in members if w["role"] == "request"]
        controls = [actual[w["id"]] for w in members if w["role"] == "control"]
        return dict(
            requests=_rate(requests),
            controls=len(controls),
            published_requests=sum("published" in r["flags"] for r in requests),
            control_flags={
                f: n
                for f, n in Counter(
                    f for r in controls for f in r["flags"] if f in CONTROL_FLAGS
                ).items()
            },
        )

    return {
        field: {
            str(k): group([w for w in rows if w[field] == k])
            for k in sorted({w[field] for w in rows})
        }
        for field in ("family", "voice_index", "profile", "focus_expected")
    }


def _paired(requests, baseline, actual):
    transitions = {name: Counter() for name in CONTROL_FLAGS}
    # Keep the conditioning direction explicit: the denominator of each
    # transition is the set of controls paired to that request stratum.
    for w in requests:
        key = w["paired_id"]
        before = set(baseline[key]["flags"])
        after = set(actual[key]["flags"])
        for flag, counts in transitions.items():
            if flag in before:
                counts["both" if flag in after else "lost"] += 1
            elif flag in after:
                counts["gained"] += 1
            else:
                counts["neither"] += 1
    return dict(
        pairs=len(requests),
        controls={
            flag: {k: c[k] for k in ("neither", "lost", "gained", "both")}
            for flag, c in transitions.items()
        },
    )


def _scenario(waves, p, variant):
    rows = list(waves.values())
    baseline = {key: _outcome(w, p, "current") for key, w in waves.items()}
    actual = {key: _outcome(w, p, variant) for key, w in waves.items()}
    requests = [w for w in rows if w["role"] == "request"]
    controls = [w for w in rows if w["role"] == "control"]
    gained = [
        w
        for w in requests
        if not baseline[w["id"]]["correct"] and actual[w["id"]]["correct"]
    ]
    lost = [
        w
        for w in requests
        if baseline[w["id"]]["correct"] and not actual[w["id"]]["correct"]
    ]
    recovered = []
    for w in gained:
        key = w["paired_id"]
        before = set(baseline[key]["flags"])
        after = set(actual[key]["flags"])
        recovered.append(
            dict(
                request=w["id"],
                control=key,
                gained=sorted(after - before),
                lost=sorted(before - after),
                kept=sorted(before & after),
            )
        )
    return dict(
        projected=variant == "closed_only",
        requests=_rate([actual[w["id"]] for w in requests]),
        actions=_rate([actual[w["id"]] for w in requests if w["cohort"] == "action"]),
        queries=_rate([actual[w["id"]] for w in requests if w["cohort"] == "query"]),
        gained_ids=[w["id"] for w in gained],
        lost_ids=[w["id"] for w in lost],
        gained_pairs=recovered,
        all=_evidence(actual.values()),
        controls=_evidence(actual[w["id"]] for w in controls),
        addressed_controls=_evidence(
            actual[w["id"]] for w in controls if w["addressed"]
        ),
        third_party_controls=_evidence(
            actual[w["id"]] for w in controls if not w["addressed"]
        ),
        paired=dict(
            all=_paired(requests, baseline, actual),
            gained=_paired(gained, baseline, actual),
            lost=_paired(lost, baseline, actual),
        ),
        strata=_strata(rows, actual),
    )


def _profile(waves, p):
    rows = list(waves.values())
    extras = [w for w in rows if w["verified_extra"]]
    return dict(
        **{variant: _scenario(waves, p, variant) for variant in SCENARIOS},
        new=_extras(extras, p),
        retained=_extras([w for w in extras if w["profiles"][p]["retained"]], p),
        excluded=_extras([w for w in extras if not w["profiles"][p]["retained"]], p),
        unverified=_extras(
            [w for w in rows if w["new_publication"] and not w["verified_extra"]], p
        ),
        preservation={
            name: _preservation(rows, p, name)
            for name in ("h90", "subordinate", "extra_vs_h90")
        },
        profile_drift_ids={
            m: [
                w["id"]
                for w in rows
                if w["profiles"][p].get("profile_changes", {}).get(m)
            ]
            for m in METHODS
        },
    )


def _blockers(profile, method, proof):
    # Excluding an extra after seeing its admission cannot undo anything
    # observed in the full subordinate arm, including a failed operation.
    observed = "subordinate" if method == "closed_only" else method
    reasons = set()
    for name in ("current", observed, method):
        reasons.update(BLOCK.intersection(profile[name]["all"]["flags_waves"]))
    if not profile[method]["gained_ids"]:
        reasons.add("no_gain")
    if profile[method]["lost_ids"]:
        reasons.add("lost_success")
    if observed == "h90" and {
        "h90_primary_or_time_changed",
        "incompatible_h90_bank",
    }.intersection(proof["issues"]):
        reasons.add("capture_proof")
    if observed == "subordinate":
        if proof["blocked_entries"]:
            reasons.add("capture_proof")
        if profile["preservation"]["subordinate"]["drift_ids"]:
            reasons.add("ordinary_drift")
        if profile["preservation"]["extra_vs_h90"]["drift_ids"]:
            reasons.add("extra_drift")
        if profile["new"]["all"]["totals"]["llm_calls"]:
            reasons.add("model_on_extra")
    if method == "closed_only":
        kept = profile["retained"]["all"]
        if kept["flags_waves"].get("correct_query", 0) != kept["waves"]:
            reasons.add("invalid_closed_query")
    return sorted(reasons)


def _run(bank, methods):
    reports, bridges = inputs.validate(bank, methods)
    proof = bridge_proof.summarize(list(bridges.values()))
    waves = {
        k: _wave(case, bank, methods, reports, bridges[k]) for k, case in bank.items()
    }
    profiles = {p: _profile(waves, p) for p in PROFILES}
    return dict(
        schema="nexa-synthetic-pair-safety-v1",
        production_authorized_by_report=False,
        manifest_sha256=inputs.MANIFEST,
        inputs={
            name: dict(
                reads_sha256=methods[name]["reads_sha256"],
                **{
                    field: reports[name]["silent"]["diagnostics"][field]
                    for field in ("asr_input_sha256", "capture_content_sha256")
                },
            )
            for name in METHODS
        },
        pairs=len(waves) // 2,
        proof=proof,
        profiles=profiles,
        blockers={
            method: {
                p: _blockers(profile, method, proof) for p, profile in profiles.items()
            }
            for method in SCENARIOS
            if method != "current"
        },
        waves=waves,
    )


def report(bank, methods):
    """Score authenticated in-memory QC1 evidence, without reading files or running Brain."""
    try:
        return _run(bank, methods)
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise exp.Invalid("invalid_qcs_evidence") from None
