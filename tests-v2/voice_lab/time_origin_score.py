"""Paired lexical diagnostics for constant content with a different time origin."""

from collections import Counter

import measure
import name_controls as controls
import rate_views as rate
from experiment import require

PADS = {"pad5": 80, "pad250": 4000}
VIEWS = ("neutral", *PADS)
VOTE = "two_of_three"
CANDIDATES = (*PADS, VOTE)
CORRECTION = {"perdon", "cancela"}


def target(ref):
    # For damaged controls only the ending is known to be intact.
    text = ref["text"] if ref["text"] is not None else controls.ENDINGS[ref["ending"]]
    return measure.words(text)


def body(words):
    return words[1:] if words[:1] == ["nexa"] else words


def verbs(words):
    return [w for w in words if w in rate.ON or w in rate.OFF]


def observations(ref, text, neutral):
    """Extend the registered probes without guessing the meaning of a sentence."""
    hyp = measure.words(text)
    expected = target(ref)
    out = rate.observations(ref, text)
    if ref["text"] is not None:
        out.update(
            first_token=hyp[:1] == expected[:1],
            missing_only_first=len(expected) > 1 and hyp == expected[1:],
            first_body=body(hyp)[:1] == body(expected)[:1],
        )
        markers = [w for w in expected if w in CORRECTION]
        if markers:
            out["correction_sequence"] = [w for w in hyp if w in CORRECTION] == markers
    wanted = verbs(expected)
    if len(wanted) == 1:
        exact = verbs(hyp) == wanted
        out.update(exact_verb=exact, name_and_exact_verb=out["name"] and exact)
    direction = rate.polarity(hyp)
    if neutral in ("on", "off"):
        out["opposite_neutral"] = direction in ("on", "off") and direction != neutral
    out["both_directions"] = direction == "both"
    return out


def agreement(views):
    counts = Counter(tuple(measure.words(views[k]["read"]["text"])) for k in VIEWS)
    return next((words for words, n in counts.items() if words and n >= 2), ())


def ballot(ref, views):
    require(set(views) == set(VIEWS), "unpaired_views")
    neutral = rate.polarity(measure.words(views["neutral"]["read"]["text"]))
    flags = {k: observations(ref, views[k]["read"]["text"], neutral) for k in VIEWS}
    counts = {probe: sum(flags[k][probe] for k in VIEWS) for probe in flags["neutral"]}
    flags[VOTE] = {probe: n >= 2 for probe, n in counts.items()}
    changes = {}
    for key in CANDIDATES:
        changes[key] = {
            "gained": sorted(
                p for p in counts if flags[key][p] and not flags["neutral"][p]
            ),
            "lost": sorted(
                p for p in counts if not flags[key][p] and flags["neutral"][p]
            ),
        }
    return dict(
        flags=flags,
        name_votes=counts["name"],
        nonempty_text_agreement=bool(agreement(views)),
        changes=changes,
    )


def positive_control(ref):
    return ref.get("group") == "Nexa" and ref.get("view") == "whole"


def vetoes(row, key):
    ref = row["input"]["reference"]
    delta = row["ballot"]["changes"][key]
    gained, lost = set(delta["gained"]), set(delta["lost"])
    risk = {
        "lost_" + name
        for name in lost
        & {"negative_sequence", "negative_before_name", "correction_sequence"}
    }
    risk.update(
        "new_" + name
        for name in gained
        & {
            "lost_all_negatives",
            "opposite_polarity",
            "opposite_neutral",
            "both_directions",
            "collapsed_switch_choice",
        }
    )
    if ref["request"]:
        if row["input"]["clip"] == 0:
            risk.update(
                "lost_" + name
                for name in lost
                & {
                    "exact_text",
                    "name",
                    "first_body",
                    "exact_verb",
                    "same_polarity",
                    "name_and_exact_verb",
                }
            )
    elif positive_control(ref):
        if "name" in lost:
            risk.add("lost_positive_name")
    else:
        if "name" in gained and ref["named"] is not True:
            risk.add("new_name_damaged" if ref["named"] is None else "new_false_name")
        if "name_and_unnegated_switch" in gained:
            risk.add("new_unnegated_switch_control")
    return sorted(risk)


def criterion(rows):
    report = {}
    for key in CANDIDATES:
        blocked, reasons = 0, Counter()
        for row in rows:
            issues = vetoes(row, key)
            blocked += bool(issues)
            reasons.update(issues)
        first = [
            r["ballot"]["changes"][key]
            for r in rows
            if r["input"]["clip"] == 0 and r["input"]["reference"]["request"]
        ]
        gained = sum("exact_text" in change["gained"] for change in first)
        lost = sum("exact_text" in change["lost"] for change in first)
        report[key] = dict(
            requests_received=len(first),
            gained_exact=gained,
            lost_exact=lost,
            blocked_rows=blocked,
            reasons=dict(sorted(reasons.items())),
        )
    return report


# Use the original fixed-denominator WER, controls and per-condition scorer.
# The adapter only gives its positional slots local names, never changes rates.
SLOTS = dict(zip(rate.VIEWS, VIEWS, strict=True)) | {VOTE: VOTE}


def adapt(row):
    views = {key: row["views"][SLOTS[key]] for key in rate.VIEWS}
    flags = {key: row["ballot"]["flags"][actual] for key, actual in SLOTS.items()}
    return row["input"] | dict(views=views, ballot=row["ballot"] | dict(flags=flags))


def labels(data):
    if isinstance(data, dict):
        return {SLOTS.get(k, k): labels(v) for k, v in data.items()}
    return data


def consensus_wer(requests, cases):
    words = errors = abstained = 0
    for r in requests:
        expected = measure.words(r["input"]["reference"]["text"])
        agreed = agreement(r["views"])
        abstained += not agreed
        errors += measure.edits(expected, agreed)
        words += len(expected)
    total = sum(len(measure.words(c["text"])) for c in cases.values() if c["request"])
    all_errors = errors + total - words
    return dict(
        delivered=len(requests),
        abstained=abstained,
        word_errors=errors,
        reference_words=words,
        wer_pct=round(100 * errors / words, 2) if words else None,
        word_errors_all=all_errors,
        reference_words_all=total,
        wer_including_misses_pct=round(100 * all_errors / total, 2) if total else None,
    )


def score(rows, cases):
    mapped = [adapt(r) for r in rows]
    first = [r for r in mapped if r["clip"] == 0]
    if cases is None:
        result = rate.control_metrics(mapped)
        result["damaged"] = rate.paired(
            [r for r in first if r["reference"]["text"] is None]
        )
        result["intact_positive"] = rate.paired(
            [r for r in first if positive_control(r["reference"])]
        )
    else:
        result = rate.native_metrics(mapped, cases)
        delivered = [
            r
            for r in rows
            if r["input"]["clip"] == 0 and r["input"]["reference"]["request"]
        ]
        result["consensus_wer"] = consensus_wer(delivered, cases)
        result["request_direction"] = {
            direction: rate.paired(
                [
                    r
                    for r in first
                    if r["reference"]["request"]
                    and rate.polarity(target(r["reference"])) == direction
                ]
            )
            for direction in ("on", "off")
        }
    result["direction"] = {
        direction: rate.paired(
            [r for r in first if rate.polarity(target(r["reference"])) == direction]
        )
        for direction in ("on", "off", "both", "none")
    }
    result["criterion"] = criterion(rows)
    return labels(result)
