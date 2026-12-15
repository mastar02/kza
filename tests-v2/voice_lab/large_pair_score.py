"""Paired lexical evidence on complete readings. Never select or route a result."""

from collections import Counter, defaultdict

import measure
import name_controls
import phase_repeat_inputs as inventory
import phase_repeat_score as paired
import rate_views
import third_vote_report
import word_gap_score as probes
from experiment import require

ARMS = ("turbo", "large")
OFF = {"off", "room_off"}


def _lead(words: list[str]) -> list[str]:
    return words[: words.index("nexa")] if "nexa" in words else []


def _groups(data: dict, native: dict | None, label: str | None):
    ref = data["reference"]
    if data["clip"]:
        yield "extra_clips"
        return
    if ref["request"]:
        kind = str(native["kind"])
        yield "requests"
        yield "kind_" + kind
        yield "type_" + label
        yield "type_" + label + "_kind_" + kind
        if label in OFF:
            yield "requests_off"
            yield "requests_off_kind_" + kind
        if ref["leading_speech_cut"]:
            yield "requests_cut"
        if not native["solo"]:
            yield "requests_contested"
        return
    yield "nonrequests"
    if native:
        yield "nonrequests_kind_" + str(native["kind"])
    if ref["text"] is None:
        yield "damaged"
    elif ref["named"]:
        yield "named_nonrequests"
    else:
        yield "unnamed_nonrequests"
    if "group" in ref:
        yield "group_" + ref["group"]
        yield "view_" + ref["view"]
        if ref["group"] in name_controls.NAMES[1:]:
            yield "rivals"
            yield "rivals_" + ref["view"]
        if ref["group"] in ("negation", "quote"):
            yield ref["group"] + "_" + ref["view"]
        if ref["group"] == "Nexa" and ref["view"] == "whole":
            yield "intact_positive"
    words = measure.words(ref["text"] or "")
    if ref.get("group") == "quote" or probes.QUOTE.intersection(words):
        yield "quote_or_cue"
    if ref.get("group") == "negation" or rate_views.markers(words):
        yield "negation"
    if _lead(words):
        yield "context_before_name"


def _agreement(text: str, shadow: str, flags: dict) -> None:
    raw = third_vote_report.words(shadow)
    folded = measure.words(shadow)
    agree = bool(raw) and raw == third_vote_report.words(text)
    flags.update(
        shadow_present=bool(raw),
        agrees=agree,
        agrees_measure=bool(folded) and folded == measure.words(text),
        agrees_exact=agree and flags["exact_text"],
        agrees_wrong=agree and not flags["exact_text"],
        agrees_risk=agree and flags["named_unnegated_risk"],
    )


def contrast(row: dict) -> dict:
    """Keep production-style agreement distinct from text accuracy and safety cues."""
    data, native = row["input"], row["native"]
    first_request = data["reference"]["request"] and not data["clip"]
    delta, flags = probes.compare(row, *ARMS)
    risks = set(delta["vetoes"])
    tokens = []
    for arm, side in zip(ARMS, flags, strict=True):
        text = row["views"][arm]["read"]["text"]
        words = measure.words(text)
        side["context_before_name"] = bool(_lead(words))
        tokens.append(words)
        if native is not None:
            _agreement(text, native["shadow"], side)
    a, b = flags
    gain = sorted(k for k in a if not a[k] and b[k])
    loss = sorted(k for k in a if a[k] and not b[k])
    if first_request:
        if "agrees_exact" in loss:
            risks.add("lost_corroborated_exact")
        if "agrees_wrong" in gain:
            risks.add("new_wrong_agreement")
    else:
        if "agrees_risk" in gain:
            risks.add("new_corroborated_exposure")
        if "named_unnegated_risk" in gain:
            risks.add("new_risk_control")
        x, y = tokens
        if Counter(_lead(x)) - Counter(_lead(y)):
            risks.add("lost_observed_context")
        if (set(x) & probes.QUOTE) - set(y):
            risks.add("lost_observed_quote")
    return dict(
        flags=dict(zip(ARMS, flags, strict=True)),
        gained=gain,
        lost=loss,
        vetoes=sorted(risks),
    )


def _summary(rows: list[dict]) -> dict:
    pairs = [tuple(r["contrast"]["flags"][k] for k in ARMS) for r in rows]
    moves = paired.movements(pairs)
    for metric in ("exact_text", "agrees_exact"):
        if metric in moves:
            x = moves[metric]
            x["union_ceiling"] = x["base"] + x["gained"]
    return dict(
        n=len(rows),
        metrics=moves,
        recovered_exact_with_agreement=(
            sum(not a["exact_text"] and b["agrees_exact"] for a, b in pairs)
            if rows
            and rows[0]["input"]["reference"]["request"]
            and not rows[0]["input"]["clip"]
            else None
        ),
        blocked_rows=sum(bool(r["contrast"]["vetoes"]) for r in rows),
    )


def _asr(rows: list[dict], cases: dict, arm: str) -> dict:
    reads = {}
    for row in rows:
        item = row["input"]
        view = row["views"][arm]
        reads[item["id"], item["clip"]] = dict(
            sha256=item["sha256"],
            reads=[view["read"]],
            latency_ms=view["latency_ms"],
            cpu_ms=view["cpu_ms"],
        )
    require(len(rows) == len(reads), "duplicate_crop")
    return measure.transcripts(cases, reads)


def summarize(rows: list[dict], cases: dict | None) -> dict:
    """Retain undelivered requests by label and never count later clips as wins."""
    groups, reasons = defaultdict(list), Counter()
    for row in rows:
        reasons.update(row["contrast"]["vetoes"])
        for key in _groups(row["input"], row["native"], row["expected"]):
            groups[key].append(row)
    total = Counter(c["expected"] for c in (cases or {}).values() if c["request"])
    if total:
        total["requests"] = total.total()
        total["requests_off"] = sum(total[k] for k in OFF)
    coverage = {}
    for label, n in total.items():
        tag = label if label in ("requests", "requests_off") else "type_" + label
        delivered = len(groups[tag])
        require(delivered <= n, "invalid_delivery_count")
        coverage[tag] = dict(total=n, delivered=delivered, no_read=n - delivered)
    return dict(
        rows=len(rows),
        coverage=coverage,
        shadow_measured=cases is not None,
        groups={k: _summary(group) for k, group in groups.items()},
        reasons=dict(reasons),
        blocked_rows=sum(bool(r["contrast"]["vetoes"]) for r in rows),
        asr=None if cases is None else {k: _asr(rows, cases, k) for k in ARMS},
        timing={
            k: {
                q: measure.percentiles([r["views"][k][q] for r in rows])
                for q in ("latency_ms", "cpu_ms")
            }
            for k in ARMS
        },
    )


def eligibility(splits: dict) -> dict:
    """Decide whether to study further, never whether to execute anything."""
    require(splits.keys() == inventory.COUNTS.keys(), "missing_split")
    reasons, paired_reasons = [], []
    for split, n in inventory.COUNTS.items():
        report = splits[split]
        require(report["rows"] == n, "wrong_count")
        if report["blocked_rows"]:
            reasons.append(split + "_vetoes")
        if split not in ("tune", "holdout"):
            continue
        a, b = (report["asr"][k] for k in ARMS)
        require(
            all(a[k] == b[k] for k in ("requests", "no_read", "reference_words_all")),
            "different_denominators",
        )
        if b["word_errors_all"] > a["word_errors_all"]:
            reasons.append(split + "_wer")
        for key in ("requests", "requests_off"):
            group = report["groups"][key]
            if not group["n"] or group["metrics"]["exact_text"]["net"] <= 0:
                reasons.append(split + "_no_gain_" + key)
        if not report["groups"]["requests_off"]["recovered_exact_with_agreement"]:
            paired_reasons.append(split + "_no_corroborated_off_recovery")
    return dict(
        primary_merits_further_testing=not reasons,
        corroborated_merits_further_testing=not reasons and not paired_reasons,
        primary_blockers=reasons,
        additional_corroboration_blockers=paired_reasons,
    )
