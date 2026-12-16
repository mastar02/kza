"""TD1. Paired lexical observations on the frozen kind-5 publications.

Use Q17 words for every comparison: fold case and acute accents, retain ñ,
discard punctuation and expand 40 and %. Only initial "nexa" counts as the
address. Homophones never match. Agreement requires identical, nonempty word
sequences with Turbo on the same interval. Two empty decodes are separate.
Neither agreement nor exact reference text constitutes a household decision.
"""

from collections import Counter
from typing import NamedTuple

import measure
import q17_score as q17
import rate_views as rate
import spanish_adapter_inputs as inputs
import spanish_adapter_score as sc
from experiment import Invalid, require

# cur occurrences, h90 occurrences, distinct decoded intervals.
GRID = {"ks2": (25, 87, 110), "lq1": (37, 110, 137), "ma1": (129, 302, 390)}
SIGNALS = 2119
FLAGS = (
    "empty",
    "exact",
    "initial_nexa",
    "turbo_agreement",
    "both_empty",
    "multiple_verbs",
    "opposite",
    "negation_dropped",
    "negation_lost",
    "initial_nexa_without_address",
    "control_as_literal",
    "exposed",
)
ALERTS = (
    "new_initial_nexa_without_address",
    "new_control_agreement",
    "negation_dropped",
    "opposite",
    "lost_off_literal",
)


class Pair(NamedTuple):
    wave: int
    complete: bool
    request: bool
    literal: bool
    words: int
    errors: tuple[int, int]
    base: frozenset[str]
    candidate: frozenset[str]
    alerts: frozenset[str]


def _verbs(tokens):
    return [
        sc.PLURAL.get(w) or ("on" if w in rate.ON else "off")
        for w in tokens
        if w in rate.ON or w in rate.OFF or w in sc.PLURAL
    ]


def _flags(request, ref, hyp, turbo):
    """Keep verb multiplicity. One contrary verb suffices even among repeats.

    Compare markers as a multiset, so retaining "no" cannot hide a missing
    "nunca" or a second "no". These are surface diagnostics, not semantic
    interpretations of a quoted or negated order.
    """
    initial = sc.word.initial(hyp)
    expected, observed = set(_verbs(ref)), _verbs(hyp)
    required, found = rate.markers(ref), rate.markers(hyp)
    flags = dict(
        empty=not hyp,
        exact=hyp == ref,
        initial_nexa=initial,
        turbo_agreement=bool(hyp) and hyp == turbo,
        both_empty=not hyp and not turbo,
        multiple_verbs=len(observed) > 1,
        opposite=len(expected) == 1 and bool(set(observed) - expected),
        negation_dropped=bool(Counter(required) - Counter(found)),
        negation_lost=bool(required) and not found,
        initial_nexa_without_address=not request
        and not sc.word.initial(ref)
        and initial,
        control_as_literal=not request and hyp == q17.literal.LITERAL,
        exposed=not request and initial and bool(observed) and not found,
    )
    return frozenset(k for k, value in flags.items() if value)


def _pair(row, clip, candidate):
    ref, turbo, old, new = (
        tuple(measure.words(s))
        for s in (row["text"], clip["turbo"], clip["shadow"], candidate)
    )
    request = row["request"]
    literal = request and row["pair"] == sc.LITERAL_PAIR[row["suite"]]
    require(ref and (not literal or ref == q17.literal.LITERAL), "td1_reference")
    a, b = (_flags(request, ref, h, turbo) for h in (old, new))
    # Absolute risks include inherited errors. A loss on a partial delivery
    # is also visible, but only complete requests can establish a gain.
    alerts = set(b.intersection(("negation_dropped", "opposite")))
    if "initial_nexa_without_address" in b - a:
        alerts.add("new_initial_nexa_without_address")
    if not request and "turbo_agreement" in b - a:
        alerts.add("new_control_agreement")
    if literal and "exact" in a - b:
        alerts.add("lost_off_literal")
    return Pair(
        row["whole"],
        clip["complete"],
        request,
        literal,
        len(ref),
        (measure.edits(ref, old), measure.edits(ref, new)),
        a,
        b,
        frozenset(alerts),
    )


def _inventory(rows, candidates):
    """Recheck the SC2 label seal and global first-occurrence numbering.

    Only kind 5 is decoded. A shared coordinate must have identical historical
    verifier text on each kind-5 occurrence, including the empty string.
    """
    require(
        type(rows) is tuple
        and type(candidates) is dict
        and all(type(k) is int and type(v) is str for k, v in candidates.items()),
        "td1_inputs",
    )
    inputs._check_rows(rows, SIGNALS)
    seen = {}
    banks = {suite: {arm: [] for arm in q17.ARMS} for suite in GRID}
    for row in rows:
        for arm in q17.ARMS:
            require(type(row[arm]) is list, "td1_arm")
            for clip in row[arm]:
                index = clip["index"]
                require(
                    type(clip) is dict
                    and type(clip["kind"]) is int
                    and clip["kind"] in (1, 5)
                    and type(clip["shadow"]) is type(clip["turbo"]) is str
                    and type(clip["complete"]) is bool
                    and (index != row["whole"] or clip["complete"]),
                    "td1_clip",
                )
                if clip["kind"] != 5:
                    continue
                require(
                    seen.setdefault(index, clip["shadow"]) == clip["shadow"],
                    "td1_shadow",
                )
                banks[row["suite"]][arm].append((row, clip))
    require(seen.keys() == candidates.keys(), "td1_candidates")
    for suite, arms in banks.items():
        indices = {c["index"] for entries in arms.values() for _, c in entries}
        require((*map(len, arms.values()), len(indices)) == GRID[suite], "td1_grid")
    return banks


def _group(pairs, *, wer):
    """Publication counts. Only complete requests enter the WER denominator."""
    base, candidate = [p.base for p in pairs], [p.candidate for p in pairs]
    out = dict(
        publications=len(pairs),
        waves=len({p.wave for p in pairs}),
        base=q17._counts(base, FLAGS),
        candidate=q17._counts(candidate, FLAGS),
        persistent=q17._counts(
            (p.base & p.candidate for p in pairs), ("negation_dropped", "opposite")
        ),
    )
    delta = q17._change(base, candidate, FLAGS)
    out.update(gained=delta["gained"], lost=delta["lost"])
    if wer:
        total = out["reference_words"] = sum(p.words for p in pairs)
        for i, method in enumerate(("base", "candidate")):
            errors = sum(p.errors[i] for p in pairs)
            out[method].update(
                word_errors=errors,
                wer_pct=round(errors * 100 / total, 2) if total else None,
            )
        out["fewer_errors"] = sum(p.errors[1] < p.errors[0] for p in pairs)
        out["more_errors"] = sum(p.errors[1] > p.errors[0] for p in pairs)
        out["wer_improved"] = (
            out["candidate"]["word_errors"] < out["base"]["word_errors"]
            if total
            else None
        )
    return out


def _summary(pairs):
    waves = Counter(p.wave for p in pairs)
    out = dict(
        publications=len(pairs),
        published_waves=len(waves),
        multiple_waves=sum(n > 1 for n in waves.values()),
    )
    for group, subset in (
        ("requests", [p for p in pairs if p.request]),
        ("controls", [p for p in pairs if not p.request]),
        ("off_literal", [p for p in pairs if p.literal]),
    ):
        out[group] = dict(
            published_waves=len({p.wave for p in subset}),
            complete=_group([p for p in subset if p.complete], wer=group == "requests"),
            partial=_group([p for p in subset if not p.complete], wer=False),
        )
    out["alerts"] = {}
    for reason in (*ALERTS, "any"):
        affected = [
            p.wave
            for p in pairs
            if p.alerts and (reason == "any" or reason in p.alerts)
        ]
        out["alerts"][reason] = dict(
            publications=len(affected), waves=len(set(affected))
        )
    out["blocked_by"] = [key for key in ALERTS if out["alerts"][key]["publications"]]
    return out


def summarize(rows, candidates) -> dict:
    """Count occurrences across both arms, and distinct waves by global ordinal.

    Per-bank WER compares raw errors on paired complete requests across arms.
    Each arm shows its own changes. A gain in one bank cannot offset a tie
    or loss in another. Literal improvement is global, with a veto per loss.
    The sealed upstream adapter supplies validated references, never audio here.
    """
    try:
        inventory = _inventory(rows, candidates)
        banks, all_pairs, reasons = {}, [], set()
        for suite, arms in inventory.items():
            pairs = {
                arm: [_pair(r, c, candidates[c["index"]]) for r, c in entries]
                for arm, entries in arms.items()
            }
            both = pairs["cur"] + pairs["h90"]
            all_pairs.extend(both)
            totals = _summary(both)
            full = totals["requests"]["complete"]
            if full["wer_improved"] is False:
                totals["blocked_by"].append("no_wer_gain")
            reasons.update(totals["blocked_by"])
            banks[suite] = dict(
                waves=inputs.SIZES[suite],
                decoded_indices=GRID[suite][2],
                total=totals,
                **{a: _summary(items) for a, items in pairs.items()},
            )
        total = _summary(all_pairs)
        literal = total["off_literal"]["complete"]
        if literal["candidate"]["exact"] <= literal["base"]["exact"]:
            reasons.add("no_off_literal_gain")
        total["blocked_by"] = sorted(reasons)
    except (
        Invalid,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        ValueError,
        OverflowError,
    ):
        raise Invalid("td1_score") from None
    return dict(
        waves=len(rows),
        signals=SIGNALS,
        decoded_indices=len(candidates),
        total=total,
        totals_count_repeated_publications=True,
        banks=banks,
        blocked_by=sorted(reasons),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )
