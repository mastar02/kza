"""Paired DT1 diagnostics, separate from decoding and any permission to act."""

from collections import Counter, defaultdict

import measure
import phase_repeat_inputs as inventory
import phase_repeat_score as paired
import rate_views as rate
import time_origin_score as lexical
import word_gap_score as probes
from decoder_time_inputs import ARMS, repeats
from experiment import require

TIMES = ("prepare_ms", "decode_ms", "latency_ms", "cpu_ms")


def groups(item: dict):
    # Reuse the lexical strata. No boundary was inserted in either condition.
    yield from probes.groups({"input": item, "boundary": {"reason": "unchanged"}})
    if item["clip"]:
        return
    ref = item["reference"]
    expected = lexical.target(ref)
    if not ref["request"]:
        if "group" in ref:
            yield "view_" + ref["view"]
            yield "group_" + ref["group"]
        if "nexa" in expected[1:]:
            yield "context_before_name"
        return
    if rate.polarity(expected) == "on":
        yield "requests_on"
    if lexical.body(expected)[:1] == ["apaga"]:
        yield "requests_apaga"


def contrast(row: dict) -> tuple:
    """Extend existing paired flags without crediting a truncated target."""
    data = row["input"]
    ref = data["reference"]
    delta, pair = probes.compare(row, "A", "B")
    expected = lexical.target(ref)
    tokens = [measure.words(row["views"][k]["read"]["text"]) for k in ARMS]
    for words, flags in zip(tokens, pair, strict=True):
        if ref["text"] is not None:
            flags["exact_body"] = lexical.body(words) == lexical.body(expected)
            if lexical.body(expected)[:1] == ["apaga"]:
                flags["name_and_apaga"] = words[:2] == ["nexa", "apaga"]
    veto = set(delta["vetoes"])
    a, b = pair
    x, y = tokens
    if ref["request"] and not data["clip"]:
        for key in ("exact_body", "name_and_apaga"):
            if a.get(key) and not b[key]:
                veto.add("lost_" + key)
    else:
        if not lexical.positive_control(ref):
            if b["name"] and not a["name"]:
                veto.add("new_initial_name")
            if b["named_unnegated_risk"] and not a["named_unnegated_risk"]:
                veto.add("new_risk_control")
        lead_a, lead_b = (w[: w.index("nexa")] if "nexa" in w else [] for w in tokens)
        if Counter(lead_a) - Counter(lead_b):
            veto.add("lost_observed_context")
    if Counter(rate.markers(x)) - Counter(rate.markers(y)):
        veto.add("lost_observed_negation")
    if any(w in probes.QUOTE for w in Counter(x) - Counter(y)):
        veto.add("lost_observed_quote")
    return pair, sorted(veto), (rate.polarity(x), rate.polarity(y))


def paired_summary(rows: list[dict]) -> dict:
    reasons, matrix = Counter(), Counter()
    by_group = defaultdict(list)
    blocked = Counter()
    for row in rows:
        pair, vetoes, direction = contrast(row)
        reasons.update(vetoes)
        matrix["_to_".join(direction)] += 1
        for tag in ("all", *groups(row["input"])):
            by_group[tag].append(pair)
            blocked[tag] += bool(vetoes)
    return dict(
        blocked_rows=blocked["all"],
        reasons=dict(reasons),
        direction_matrix=dict(matrix),
        groups={
            tag: dict(
                n=len(pairs), blocked_rows=blocked[tag], metrics=paired.movements(pairs)
            )
            for tag, pairs in by_group.items()
        },
    )


def asr(rows: list[dict], cases: dict, arm: str) -> dict:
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
    require(len(rows) == len(reads), "duplicate_read")
    return measure.transcripts(cases, reads)


def coverage(cases: dict, summaries: dict) -> dict:
    """Use the original request denominator, including complete ASR misses."""
    totals = Counter(
        tag
        for ref in cases.values()
        if ref["request"]
        for tag in groups({"clip": 0, "reference": ref})
        if tag != "cut_requests"
    )
    result = {}
    for tag, total in totals.items():
        delivered = summaries.get(tag, {}).get("n", 0)
        require(delivered <= total, "invalid_coverage")
        result[tag] = dict(total=total, delivered=delivered, no_read=total - delivered)
    return result


def timing(rows: list[dict]) -> dict:
    primary = {
        k: {
            rank: {
                t: measure.percentiles(
                    [
                        r["views"][k][t]
                        for r in rows
                        if pos is None or r["order"][pos] == k
                    ]
                )
                for t in TIMES
            }
            for rank, pos in (("all", None), ("first", 0), ("second", 1))
        }
        for k in ARMS
    }
    primary["B_minus_A"] = {
        t: measure.percentiles(
            [r["views"]["B"][t] - r["views"]["A"][t] for r in rows], signed=True
        )
        for t in TIMES
    }
    return primary


def summarize(split: str, rows: list[dict], cases: dict | None) -> dict:
    repeated = [r for r in rows if "A2" in r["views"]]
    require(
        len(rows) == inventory.COUNTS[split]
        and [r["index"] for r in repeated] == repeats(split)
        and (cases is None) == (split == "controls"),
        "incomplete_block",
    )
    gpu = [r["gpu_mib"] for r in rows if r["index"] % 10 == 0]
    measured = [n for n in gpu if n is not None and n > 0]
    paired_result = paired_summary(rows)
    return dict(
        rows=len(rows),
        readings=sum(len(r["views"]) for r in rows),
        gpu=dict(
            planned=len(gpu),
            measured=len(measured),
            max_mib=max(measured, default=None),
        ),
        timing=timing(rows),
        drift=dict(
            archive_to_A=paired.drift(rows, "archive", "A"),
            A_to_A2=paired.drift(repeated, "A", "A2"),
            B_to_B2=paired.drift(repeated, "B", "B2"),
            A_to_B=paired.drift(rows, "A", "B"),
        ),
        asr={k: asr(rows, cases, k) for k in ARMS} if cases is not None else None,
        coverage=coverage(cases, paired_result["groups"])
        if cases is not None
        else None,
        **paired_result,
    )


def eligibility(splits: dict) -> dict:
    """No subset, however promising, can satisfy the full four-bank criterion."""
    require(splits and splits.keys() <= inventory.COUNTS.keys(), "wrong_scope")
    reasons = []
    for split, report in splits.items():
        require(report["rows"] == inventory.COUNTS[split], "wrong_count")
        if report["blocked_rows"]:
            reasons.append(split + "_vetoes")
        for name, metric in (
            ("archive_to_A", "words_changed"),
            ("A_to_A2", "raw_text_changed"),
            ("B_to_B2", "raw_text_changed"),
        ):
            drift = report["drift"][name]
            if drift[metric] or drift["scores_changed"]:
                reasons.append(split + "_unstable_" + name)
        if split not in ("tune", "holdout"):
            continue
        a, b = (report["asr"][arm] for arm in ARMS)
        require(
            all(a[k] == b[k] for k in ("requests", "no_read", "reference_words_all")),
            "different_denominators",
        )
        if b["word_errors_all"] > a["word_errors_all"]:
            reasons.append(split + "_wer")
        for tag in ("requests", "requests_off"):
            group = report["groups"].get(tag)
            if not group or group["metrics"]["exact_text"]["net"] <= 0:
                reasons.append(split + "_no_gain_" + tag)
    missing = sorted(inventory.COUNTS.keys() - splits.keys())
    return dict(
        missing=missing,
        blockers=sorted(reasons),
        merits_further_testing=None if missing else not reasons,
    )
