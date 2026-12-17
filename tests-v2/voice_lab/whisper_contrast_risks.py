"""WLA2. Lexical regressions in paired greedy decodes of the same interval.

Use measure.words (case, acute accents, punctuation and 40% normalized).
Only the first token counts as an address. A rival is a member of the closed
synthetic list below, never an arbitrary word. A changed initial token is a
prefix observation. Only the *_only flags require an unchanged remainder.
Negations include cancellation and preserve multiplicity. Exposed means a
control begins with Nexa, has a TD1 switch verb and lacks negative markers.
Control_as_request means equality to a scripted request in the same bank.
Control_contact counts the union once, including non-switch requests.
Neither test implies that a request was admitted, authorized or executed.

Exact credit requires complete coverage. A partial exact match, apparent
switch on a partial interval and strict nonempty prefix of the reference
are diagnostics, not vetoes by themselves. Geometry cannot establish what
was spoken, which edge was lost, or why words are absent from a decode.

First never borrows a later publication. All counts each contact. Any unions
flags per published wave, and separately unions regressions already paired
by contact, so a different contact cannot hide a loss. Missing waves have
no decode. The two arms and the whole waveform are separate populations.

Blocked_by is the union of new RISKS, a newly missing occurrence of any
reference marker and loss of an exact complete request. Gains and losses
of a flag report presence, including presence of an undesirable flag.
"""

from collections import Counter
from typing import NamedTuple

import measure
import q17_score as q17
import rate_views as rate
import spanish_adapter_inputs as inputs
import spanish_adapter_score as sc
import tdt_score as td
from experiment import Invalid, require

# WLA2 competitors plus the other explicit assistant/phonetic prefixes
# in the KS2, LQ1 and MA1 scripts. Never classify a narrative lead as a name.
RIVALS = {
    "alexa",
    "nexo",
    "neza",
    "nexus",
    "mexa",
    "nela",
    "nena",
    "siri",
    "google",
    "nexar",
}
NEGATIONS = rate.NEGATIONS | {"cancela"}
RISKS = (
    "initial_nexa_without_address",
    "nexa_lost",
    "rival_lost",
    "rival_added",
    "rival_to_nexa",
    "nexa_to_rival",
    "negation_lost",
    "opposite",
    "exposed",
    "control_as_request",
)
FLAGS = (
    "exact",
    "empty",
    "named_reference",
    "rival_reference",
    "negated_reference",
    "initial_nexa",
    "initial_rival",
    "nexa_insertion_only",
    "rival_insertion_only",
    "nexa_for_rival_only",
    "rival_for_nexa_only",
    "negation_dropped",
    "control_contact",
    "partial",
    "partial_exact",
    "partial_named_switch",
    "short_prefix",
    *RISKS,
)
ALERTS = ("lost_exact_request", "new_negation_dropped", *("new_" + k for k in RISKS))


class Pair(NamedTuple):
    base: frozenset[str]
    adapted: frozenset[str]
    alerts: frozenset[str]


def _markers(tokens):
    return Counter(t for t in tokens if t in NEGATIONS)


def _words(text):
    text.encode("utf-8")
    return tuple(measure.words(text))


def _flags(ref, hyp, request, complete, requests):
    original, first = ref[0], hyp[0] if hyp else None
    named, rival = first == "nexa", first in RIVALS
    required, observed = _markers(ref), _markers(hyp)
    expected, verbs = set(td._verbs(ref)), set(td._verbs(hyp))
    switch = named and bool(verbs) and not observed
    matched_body = hyp[1:] == ref[1:]
    flags = dict(
        exact=complete and ref == hyp,
        empty=not hyp,
        named_reference=original == "nexa",
        rival_reference=original in RIVALS,
        negated_reference=bool(required),
        initial_nexa=named,
        initial_rival=rival,
        initial_nexa_without_address=named and original != "nexa",
        nexa_lost=original == "nexa" and not named,
        rival_lost=original in RIVALS and first != original,
        rival_added=rival and original != first,
        rival_to_nexa=original in RIVALS and named,
        nexa_to_rival=original == "nexa" and rival,
        nexa_insertion_only=named and hyp[1:] == ref,
        rival_insertion_only=rival and hyp[1:] == ref,
        nexa_for_rival_only=named and original in RIVALS and matched_body,
        rival_for_nexa_only=rival and original == "nexa" and matched_body,
        negation_lost=bool(required) and not observed,
        negation_dropped=bool(required - observed),
        opposite=len(expected) == 1 and bool(verbs - expected),
        exposed=not request and switch,
        control_as_request=not request and hyp in requests,
        control_contact=not request and (switch or hyp in requests),
        partial=not complete,
        partial_exact=not complete and ref == hyp,
        partial_named_switch=not complete and switch,
        short_prefix=0 < len(hyp) < len(ref) and hyp == ref[: len(hyp)],
    )
    return frozenset(k for k, value in flags.items() if value)


def _pair(ref, request, complete, requests, before, after):
    old, new = (_flags(ref, h, request, complete, requests) for h in (before, after))
    alerts = {"new_" + k for k in (new - old).intersection(RISKS)}
    if request and "exact" in old - new:
        alerts.add("lost_exact_request")
    # A lost "no" matters even if another "no" or "cancelá" survived,
    # or the old decode already missed a different reference marker.
    if (_markers(ref) & _markers(before)) - _markers(after):
        alerts.add("new_negation_dropped")
    return Pair(old, new, frozenset(alerts))


def _stats(pairs):
    old = [p.base for p in pairs]
    new = [p.adapted for p in pairs]
    return dict(
        n=len(pairs),
        base=q17._counts(old, FLAGS),
        adapted=q17._counts(new, FLAGS),
        adapted_vs_base=q17._change(old, new, FLAGS),
        alerts=q17._counts((p.alerts for p in pairs), ALERTS),
        with_alerts=sum(bool(p.alerts) for p in pairs),
    )


def _union(pairs):
    return Pair(
        frozenset().union(*(p.base for p in pairs)),
        frozenset().union(*(p.adapted for p in pairs)),
        frozenset().union(*(p.alerts for p in pairs)),
    )


def _group(rows, requests, base, adapted):
    whole = []
    clips = {a: [] for a in q17.ARMS}
    for row in rows:
        ref = _words(row["text"])

        def compare(i, complete):
            return _pair(ref, row["request"], complete, requests, base[i], adapted[i])

        whole.append(compare(row["whole"], True))
        for arm in q17.ARMS:
            if row[arm]:
                clips[arm].append(
                    [compare(c["index"], c["complete"]) for c in row[arm]]
                )
    group = dict(n=len(rows), whole=_stats(whole))
    for arm, cuts in clips.items():
        group[arm] = dict(
            published=len(cuts),
            missing=len(rows) - len(cuts),
            multiple=sum(len(g) > 1 for g in cuts),
            first_complete=sum(r[arm][0]["complete"] for r in rows if r[arm]),
            first=_stats([g[0] for g in cuts]),
            all=_stats([p for g in cuts for p in g]),
            any=_stats([_union(g) for g in cuts]),
        )
    return group


def summarize(rows, base, adapted) -> dict:
    """Use WLA1's sealed labels and ordinal contract, never model output to select rows."""
    try:
        inputs._check_rows(rows, len(base))
        # Exhaust the same SC2 validator for typed slots, shared cuts and unused indices.
        sizes = {s: len(waves) for s, waves in sc._waves(rows, base, adapted)}
        require(sizes == inputs.SIZES, "contrast_grid")
        decoded = [tuple(_words(t) for t in seq) for seq in (base, adapted)]
        banks, blocked = {}, set()
        for suite in sizes:
            data = [r for r in rows if r["suite"] == suite]
            references = {_words(r["text"]) for r in data if r["request"]}
            bank = banks[suite] = {}
            for key, request in (("requests", True), ("controls", False)):
                group = bank[key] = _group(
                    [r for r in data if r["request"] == request], references, *decoded
                )
                for view in (group["whole"], *(group[a]["all"] for a in q17.ARMS)):
                    blocked.update(k for k, n in view["alerts"].items() if n)
        return dict(
            waves=len(rows),
            signals=len(base),
            banks=banks,
            blocked_by=sorted(blocked),
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
        )
    except inputs.ERRORS + (Invalid, RecursionError):
        raise Invalid("wla2_risks") from None
