"""WK414-S. Conditional verifier budgets for the sealed WK366 simulations.

The caller authenticates the WK366 receipts. All 117 measured rows were
selected with Parakeet present. No rival, revocation, queue, or actual
publication is reconstructed here. One witness time is reused in both
passes. Each hypothetical wait consumes part of the same 1,800 ms budget.
Contact and exposure are unconditional. Their available_* subsets count
which of those observations also had a witness within this time bound.

The original veto compares against base-parakeet and remains unconditional.
Every vs_parakeet count instead changes the witness at fixed primary, on
the same positions. A gain means a flag appeared, including adverse flags.
Stages measure lexical overlap, FT63 gate, admission, plan and playback
separately. They cannot establish permission or identify a denial reason.
both_exact starts a nested count through exact_read, exact_gate and
exact_admitted. The plan and playback branch concerns actions only.
exact_timely_* retains the WK366 request criteria including queries.
"""

import lost_effects as wk
import measure
import secondary_outcomes as original

ARMS = original.ARMS
GROUPS = (
    "all",
    "requests",
    "references",
    "variants",
    "f02",
    "f02_variants",
    "actions",
    "queries",
    "clarifications",
    "controls",
    "cancelled",
)
WAITS_MS = (0, 100, 300, 800, 1500, 1800)
_DENOMINATORS = ("n", "closed", "measured", *wk._OUTCOMES)
# Risks are the union of both passes. For affirmative stages require both.
_RECORDED = (
    "primary_empty witness_empty text_disagreement wk352_both wk352_correct "
    "bad_gate denied skipped failed wrong_route contact read_drift score_drift "
    "conditional_hit conditional_complete timely_hit timely_complete"
).split() + original._VETO
_BOTH = ("admitted", "plan_confirmed", "playback_complete")
_STAGES = (
    "primary_exact",
    "witness_exact",
    "words_agree",
    "both_exact",
    "exact_read",
    "exact_gate",
    "exact_admitted",
    "exact_plan",
    "exact_plan_played",
    "exact_timely_hit",
    "exact_timely_complete",
    "reads_used",
    "gate_passed",
    "admitted_any",
    *_BOTH,
    *_RECORDED,
)
_WAIT = (
    "available",
    "timeout",
    "missing",
    "opened_available",
    "common_available",
    *_BOTH,
    "contact",
    "exposure",
    "available_contact",
    "available_exposure",
    "hit",
    "complete",
    "common_hit",
    "common_complete",
)


def _column(cases, selected, reads, evidence, scores, arm):
    engine, name = arm.split("-")
    column = {}
    for e in selected:
        k = e["key"]
        witness = evidence[k]["witnesses"][name]
        primary = [reads[o][engine][e["clip"]] for o in original.ORDERS]
        results = [scores[o][arm][k] for o in original.ORDERS]
        recorded = original._position(
            cases[k], e, evidence[k], primary, witness, results
        )
        reference = measure.words(cases[k]["text"])
        words = [measure.words(p["text"]) for p in primary]
        shadow = measure.words(witness["text"])
        stages = dict(
            primary_exact=bool(reference) and all(w == reference for w in words),
            witness_exact=bool(shadow) and shadow == reference,
            words_agree=bool(shadow) and all(w == shadow for w in words),
            reads_used=all(r["reads_used"] > 0 for r in results),
            gate_passed=all(
                r["turn"] and r["reads_used"] > 0 and not r["bad_gate"] for r in results
            ),
            admitted_any=recorded["admitted"],
            **{f: all(r[f] for r in results) for f in _BOTH},
            **{f: recorded[f] for f in _RECORDED},
        )
        exact = stages["primary_exact"] and stages["witness_exact"]
        read = exact and stages["reads_used"]
        gate = read and stages["gate_passed"]
        admitted = gate and stages["admitted"]
        plan = admitted and cases[k]["action"] and stages["plan_confirmed"]
        stages.update(
            both_exact=exact,
            exact_read=read,
            exact_gate=gate,
            exact_admitted=admitted,
            exact_plan=plan,
            exact_plan_played=plan and stages["playback_complete"],
            exact_timely_hit=exact and stages["timely_hit"],
            exact_timely_complete=exact and stages["timely_complete"],
        )
        column[k] = stages
    return column


def _budget(stages, witness, timely, wait):
    # audiod rejects empty trimmed text. Punctuation alone may clear this
    # check but supplies no words to WK366. Missing takes census precedence.
    missing = not witness["text"].strip()
    available = not missing and witness["latency_ms"] < 1800 - wait
    return dict(
        missing=missing,
        available=available,
        timeout=not missing and not available,
        opened_available=available and timely,
        **{f: available and stages[f] for f in _BOTH},
        **{f: stages[f] for f in ("contact", "exposure")},
        **{"available_" + f: available and stages[f] for f in ("contact", "exposure")},
        hit=available and stages["timely_hit"],
        complete=available and stages["timely_complete"],
    )


def _contrast(pairs, fields):
    counts, changes = {}, {}
    for field in fields:
        counts[field] = sum(current[field] for current, _ in pairs)
        changes[field] = dict(
            gained=sum(current[field] and not prior[field] for current, prior in pairs),
            lost=sum(prior[field] and not current[field] for current, prior in pairs),
        )
    return counts, changes


def _waiting(pairs, batch, evidence, name, wait):
    observations = []
    for (current, prior), e in zip(pairs, batch, strict=True):
        witnesses = evidence[e["key"]]["witnesses"]
        timely = e["outcome"] == "timely"
        a = _budget(current, witnesses[name], timely, wait)
        b = _budget(prior, witnesses["parakeet"], timely, wait)
        common = a["available"] and b["available"]
        for row in (a, b):
            row.update(
                common_available=common,
                common_hit=common and row["hit"],
                common_complete=common and row["complete"],
            )
        observations.append((a, b))
    counts, changes = _contrast(observations, _WAIT)
    return dict(**counts, vs_parakeet=changes)


def report(cases, entries, reads, evidence, scores):
    """Count once per wave. Wait panels partition measured into available,
    missing and timeout. opened_available also requires full WK314 coverage
    and closure within 1,600 ms. hit and complete retain all WK366 safeguards.
    common_* compares only where both witnesses fit the same waiting budget.
    No timing mask removes an incident from stages or from the original veto.
    """
    prior = original.report(cases, entries, reads, evidence, scores)
    batches = {
        group: [e for e in batch if e["origin"] == "new"]
        for group, batch in wk._groups(cases, entries)
        if group in GROUPS
    }
    columns = {
        arm: _column(cases, batches["all"], reads, evidence, scores, arm)
        for arm in ARMS
    }
    arms = {}
    for arm, column in columns.items():
        engine, name = arm.split("-")
        old = prior["arms"][arm]
        baseline = columns[engine + "-parakeet"]
        groups = {}
        for group in GROUPS:
            batch = batches[group]
            pairs = [(column[e["key"]], baseline[e["key"]]) for e in batch]
            counts, changes = _contrast(pairs, _STAGES)
            groups[group] = dict(
                **{k: old["groups"][group][k] for k in _DENOMINATORS},
                stages=counts,
                vs_parakeet=changes,
                wait_ms={
                    str(wait): _waiting(pairs, batch, evidence, name, wait)
                    for wait in WAITS_MS
                },
            )
        arms[arm] = dict(veto=old["veto"], groups=groups)
    return dict(arms=arms)
