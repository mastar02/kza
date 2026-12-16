"""DN1 paired lexical outcomes. Keep extra clips out of request numerators."""

from collections import Counter, defaultdict

import measure
import name_controls
import phase_repeat_inputs as inputs
import phase_repeat_score as paired
import rate_views as rate
import time_origin_score as lexical
from experiment import require

VIEWS = ("archive", "neutral", "dn1")
BASES = ("archive", "neutral")
PAIRS = {base: (base, "dn1") for base in BASES} | {"drift": BASES}
PRIMARY = "name_and_exact_verb"


def apaga(ref):
    return ref["request"] and lexical.verbs(lexical.target(ref)) == ["apaga"]


def groups(item):
    ref = item["reference"]
    if item["clip"]:
        yield "extra_clips"
        return
    if ref.get("leading_speech_cut"):
        yield "leading_cut"
    if ref["request"]:
        yield "requests"
        direction = rate.polarity(lexical.target(ref))
        if direction in ("on", "off"):
            yield "requests_" + direction
        if apaga(ref):
            yield "requests_apaga"
    elif "group" in ref:
        if lexical.positive_control(ref):
            yield "positive"
        if ref["text"] is None:
            yield "damaged"
        if ref["group"] in name_controls.NAMES[1:]:
            yield "rivals"
        if ref["group"] in ("quote", "negation"):
            yield "context"
            yield ref["group"] + "_" + ref["view"]
    else:
        yield "named_nonorders" if ref["named"] else "unnamed"


def comparison(row, left, right):
    changes, flags, risks = paired.change(row, left, right)
    a, b = flags
    gained = sorted(k for k in a if b[k] and not a[k])
    lost = sorted(k for k in a if a[k] and not b[k])
    ref = row["input"]["reference"]
    if ref["request"] and "added_negative" in gained:
        risks.append("new_negative_request")
    if "opposite_addressed_switch" in gained:
        risks.append("new_opposite_addressed_switch")
    if right == "dn1" and row["views"][right]["signal"]["overflow_samples"]:
        risks.append("saturation")
    return dict(gained=gained, lost=lost, vetoes=sorted(risks)), changes, flags


def deltas(row):
    return {k: comparison(row, *pair)[0] for k, pair in PAIRS.items()}


def contrast(rows, left, right):
    reasons, changes = Counter(), Counter()
    blocked = 0
    cohorts = defaultdict(list)
    for row in rows:
        delta, diff, flags = comparison(row, left, right)
        blocked += bool(delta["vetoes"])
        reasons.update(delta["vetoes"])
        changes.update(diff)
        for group in groups(row["input"]):
            cohorts[group].append(flags)
    return dict(
        rows=len(rows),
        changed=dict(changes),
        blocked_rows=blocked,
        reasons=dict(reasons),
        groups={name: paired.movements(v) for name, v in cohorts.items()},
    )


def requests(rows, cases):
    """Share the H90 first-clip scorer and its fixed omission denominator."""
    asr, primary = {}, {}
    delivered = [
        row
        for row in rows
        if not row["input"]["clip"] and apaga(row["input"]["reference"])
    ]
    total = sum(apaga(case) for case in cases.values())
    correct = {}
    for key in VIEWS:
        reads = {}
        for row in rows:
            item = row["input"]
            view = paired.view(row, key)
            reads[item["id"], item["clip"]] = dict(
                sha256=item["sha256"],
                reads=[view["read"]],
                latency_ms=view["latency_ms"],
                cpu_ms=view["cpu_ms"],
            )
        require(len(reads) == len(rows), "duplicate_read")
        asr[key] = measure.transcripts(cases, reads)
        hits = {
            row["input"]["id"]
            for row in delivered
            if lexical.observations(
                row["input"]["reference"], paired.view(row, key)["read"]["text"], "none"
            )[PRIMARY]
        }
        correct[key] = hits
        primary[key] = dict(
            received=measure.rate(len(hits), len(delivered)),
            all=measure.rate(len(hits), total),
        )
    prior = correct["archive"] | correct["neutral"]
    primary.update(
        missed_before_asr=total - len(delivered),
        gained_against_both=len(correct["dn1"] - prior),
        lost_against_either=len(prior - correct["dn1"]),
    )
    return dict(asr=asr, apaga=primary)


def intact_controls(rows):
    errors = Counter()
    count = words = 0
    for row in rows:
        item = row["input"]
        if item["clip"] or item["reference"]["text"] is None:
            continue
        count += 1
        expected = lexical.target(item["reference"])
        words += len(expected)
        for key in VIEWS:
            hypothesis = measure.words(paired.view(row, key)["read"]["text"])
            errors[key] += measure.edits(expected, hypothesis)
    return {
        key: dict(
            clips=count,
            reference_words=words,
            word_errors=errors[key],
            wer_pct=round(100 * errors[key] / words, 2) if words else None,
        )
        for key in VIEWS
    }


def summarize(rows, cases):
    result = (
        requests(rows, cases)
        if cases is not None
        else dict(intact_controls=intact_controls(rows))
    )
    return result | dict(
        against={k: contrast(rows, *pair) for k, pair in PAIRS.items()},
        overflow_samples=sum(
            r["views"]["dn1"]["signal"]["overflow_samples"] for r in rows
        ),
        unchanged_pcm=sum(
            r["views"]["dn1"]["signal"]["pcm_f32le_sha256"]
            == r["input"]["pcm_f32le_sha256"]
            for r in rows
        ),
    )


def criterion(splits):
    """Use integer counts. A rounded WER tie cannot excuse a new word error."""
    require(set(splits) == set(inputs.COUNTS), "missing_split")
    failures = []
    for name in inputs.COUNTS:
        result = splits[name]
        for base in BASES:
            if result["against"][base]["blocked_rows"]:
                failures.append(f"{name}_{base}_veto")
            if name == "controls":
                continue
            asr = result["asr"]
            if asr["dn1"]["word_errors_all"] > asr[base]["word_errors_all"]:
                failures.append(f"{name}_{base}_wer")
            if name in ("tune", "holdout"):
                primary = result["apaga"]
                if primary["dn1"]["all"]["hits"] <= primary[base]["all"]["hits"]:
                    failures.append(f"{name}_{base}_no_primary_gain")
    return dict(justifies_another_measurement=not failures, failures=failures)
