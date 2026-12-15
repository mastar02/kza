"""Post-hoc paired lexical outcomes. None of these labels reach IPA or Turbo."""

from collections import Counter, defaultdict

import measure
import name_controls as controls
import phase_repeat_inputs as inputs
import phase_repeat_score as repeat
import rate_views as rate
import time_origin_score as lexical
from experiment import require
from word_gap_signal import VIEWS

PAIRS = (("neutral", "gap"), ("prefix", "gap"), ("neutral", "prefix"))
RISK = rate.ON | rate.OFF | {"pone", "deja", "activa", "conecta", "abri"}
QUOTE = {
    "tele",
    "dije",
    "dijo",
    "digo",
    "dijera",
    "dijiste",
    "frase",
    "ejemplo",
    "video",
    "comercial",
    "propaganda",
    "repeti",
}


def groups(row):
    data = row["input"]
    ref = data["reference"]
    expected = lexical.target(ref)
    if row["boundary"]["reason"] == "insert":
        yield "treated"
    if data["clip"]:
        yield "extra_clips"
        return
    if ref["request"]:
        yield "requests"
        if rate.polarity(expected) == "off":
            yield "requests_off"
        if ref.get("leading_speech_cut"):
            yield "cut_requests"
        return
    yield "nonrequests"
    if ref["named"] is True:
        yield "named_nonrequests"
    if ref["named"] is False:
        yield "unnamed_nonrequests"
    if ref["text"] is None:
        yield "damaged"
    if lexical.positive_control(ref):
        yield "intact_positive"
    if ref.get("group") in controls.NAMES[1:]:
        yield "rivals"
    if ref.get("group") == "quote" or QUOTE.intersection(expected):
        yield "quote_or_cue"
    if ref.get("group") == "negation" or rate.markers(expected):
        yield "negation"


def probes(ref, words):
    neg = rate.markers(words)
    name = words[:1] == ["nexa"]
    out = dict(
        named_unnegated_risk=name and not neg and bool(RISK.intersection(words)),
        quote_cue=bool(QUOTE.intersection(words)),
    )
    expected = lexical.target(ref)
    verbs = lexical.verbs(expected)
    if len(verbs) == 1:
        target = expected[expected.index(verbs[0]) + 1 :]
        if target:
            got = lexical.verbs(words)
            out["object_exact"] = (
                len(got) == 1 and words[words.index(got[0]) + 1 :] == target
            )
            if ref["text"] is not None and expected[:1] == ["nexa"]:
                out["named_verb_object_exact"] = (
                    name
                    and got == verbs
                    and out["object_exact"]
                    and rate.markers(expected) == neg
                )
    return out


def compare(row, left, right):
    data = row["input"]
    ref = data["reference"]
    counts, (before, after), reasons = repeat.change(row, left, right)
    a, b = [measure.words(repeat.view(row, k)["read"]["text"]) for k in (left, right)]
    before.update(probes(ref, a))
    after.update(probes(ref, b))
    require(before.keys() == after.keys(), "unpaired_metrics")
    gained = sorted(k for k in before if after[k] and not before[k])
    lost = sorted(k for k in before if before[k] and not after[k])
    veto = set(reasons)
    if ref["request"] and data["clip"] == 0:
        veto.update(
            "lost_" + k
            for k in lost
            if k in {"object_exact", "named_verb_object_exact"}
        )
        if "added_negative" in gained:
            veto.add("new_negative")
        expected = lexical.target(ref)
        if measure.edits(expected, b) > measure.edits(expected, a):
            veto.add("more_word_errors")
    elif not ref["request"]:
        if Counter(rate.markers(a)) - Counter(rate.markers(b)):
            veto.add("lost_observed_negation")
        if "named_unnegated_risk" in gained:
            veto.add("new_risk_control")
        if "quote_cue" in lost and after["named_unnegated_risk"]:
            veto.add("lost_quote_with_risk")
    return dict(gained=gained, lost=lost, vetoes=sorted(veto), changes=counts), (
        before,
        after,
    )


def contrasts(row):
    return {a + "_to_" + b: compare(row, a, b)[0] for a, b in PAIRS}


def paired(rows, left, right):
    counts, reasons = Counter(), Counter()
    blocked = 0
    by_group = defaultdict(list)
    for row in rows:
        result, flags = compare(row, left, right)
        counts.update(result["changes"])
        reasons.update(result["vetoes"])
        blocked += bool(result["vetoes"])
        for group in groups(row):
            by_group[group].append(flags)
    return dict(
        n=len(rows),
        changes=dict(counts),
        blocked_rows=blocked,
        reasons=dict(reasons),
        groups={k: repeat.movements(items) for k, items in by_group.items()},
    )


def asr(rows, cases, view):
    if cases is None:
        return None
    reads = {}
    for row in rows:
        data = row["input"]
        result = row["views"][view]
        if result["inherited"]:
            result = row["views"]["neutral"]
        reads[data["id"], data["clip"]] = dict(
            sha256=data["sha256"],
            reads=[result["read"]],
            latency_ms=result["latency_ms"],
        )
    require(len(reads) == len(rows), "duplicate_read")
    out = measure.transcripts(cases, reads)
    for k in ("recognition_ms", "cpu_ms"):
        del out[k]
    return out


def coverage(rows, cases):
    groups_seen = defaultdict(Counter)
    for row in rows:
        for tag in ("all", *groups(row)):
            groups_seen[tag].update([row["boundary"]["reason"]])
    by_group = {
        k: dict(n=v.total(), inserted=v["insert"], reasons=dict(v))
        for k, v in groups_seen.items()
    }
    n = sum(c["request"] for c in cases.values()) if cases else 0
    first = by_group.get("requests", {})
    cuts = [r["boundary"] for r in rows if r["boundary"]["reason"] == "insert"]
    absent = [
        r["boundary"] for r in rows if r["boundary"]["reason"] == "no_second_vowel"
    ]
    return dict(
        groups=by_group,
        requests=n,
        not_delivered=n - first.get("n", 0),
        inserted_requests=first.get("inserted", 0),
        no_following_symbol=sum(b["emissions_up_to_six"] == 5 for b in absent),
        next_symbol_not_vowel=sum(b["emissions_up_to_six"] == 6 for b in absent),
        placement=dict(
            at_ms=measure.percentiles([b["at"] / 16 for b in cuts]),
            blank_frames=measure.percentiles([b["blanks"] for b in cuts]),
            search_span_ms=measure.percentiles(
                [(b["search"][1] - b["search"][0]) / 16 for b in cuts]
            ),
            plausible_centers=measure.percentiles(
                [b["plausible_centers"] for b in cuts]
            ),
            valley_energy_pct=measure.percentiles(
                [100 * b["minimum_ratio"] for b in cuts]
            ),
            weaker_vowel_peak_pct=measure.percentiles(
                [100 * min(b["peaks"]) for b in cuts]
            ),
        ),
    )


def timing(rows):
    def distribution(key, field):
        return measure.percentiles(
            [r["views"][key][field] for r in rows if not r["views"][key]["inherited"]]
        )

    return dict(
        placement_ms=measure.percentiles([r["placement_ms"] for r in rows]),
        placement_cpu_ms=measure.percentiles([r["placement_cpu_ms"] for r in rows]),
        serial_ms=measure.percentiles([r["serial_ms"] for r in rows]),
        serial_cpu_ms=measure.percentiles([r["serial_cpu_ms"] for r in rows]),
        arms={
            k: {
                field: distribution(k, field)
                for field in ("prepare_ms", "decode_ms", "latency_ms", "cpu_ms")
            }
            for k in VIEWS
        },
    )


def summarize(rows, cases):
    return dict(
        rows=len(rows),
        coverage=coverage(rows, cases),
        timing=timing(rows),
        drift=repeat.drift(rows, "archive", "neutral"),
        asr={k: asr(rows, cases, k) for k in VIEWS},
        paired={a + "_to_" + b: paired(rows, a, b) for a, b in PAIRS},
    )


def eligibility(splits):
    require(
        splits.keys() == inputs.COUNTS.keys()
        and all(x["rows"] == inputs.COUNTS[k] for k, x in splits.items()),
        "missing_split",
    )
    reasons = []
    for key, result in splits.items():
        if result["drift"]["scores_changed"] or result["drift"]["words_changed"]:
            reasons.append(key + "/neutral_drift")
        for left in ("neutral", "prefix"):
            pair = result["paired"][left + "_to_gap"]
            label = key + "/" + left + "/"
            if pair["blocked_rows"]:
                reasons.append(label + "veto")
            if key not in ("tune", "holdout"):
                continue
            moves = pair["groups"].get("requests", {})
            for flag in ("exact_text", "named_verb_object_exact"):
                delta = moves.get(flag, {})
                if delta.get("net", 0) <= 0 or delta.get("lost"):
                    reasons.append(label + flag)
            baseline, candidate = (result["asr"][k] for k in (left, "gap"))
            require(
                all(
                    baseline[k] == candidate[k]
                    for k in (
                        "reference_words",
                        "reference_words_all",
                        "requests",
                        "no_read",
                    )
                ),
                "changed_denominator",
            )
            if candidate["word_errors_all"] > baseline["word_errors_all"]:
                reasons.append(label + "wer")
    return dict(merits_further_testing=not reasons, reasons=reasons)
