"""RC3. Validate the mirrored ledger and compare aligned synthetic readings."""

from collections import Counter

import factor_score as factor
import measure
import review_locality_boot as boot
import review_peak_inputs as inp
import review_perf_score as perf
from experiment import require
from verifier_io import encode, sha

SCORE_ORDER = ("compression_ratio", "avg_logprob", "no_speech_prob")
BITS = {"no_speech_prob": 1, "avg_logprob": 2, "compression_ratio": 4}
REASONS = ("accepted", "empty", *(f"quality{i}" for i in range(1, 9)))
PROJECTIONS = ("raw", "projected")
BLOCK = {"backend", "load", "calls", "checked_threads", "cpus", "nice"}
CALL = perf.READ | {"run", "level", "arm", "text", "prep_wall_ns", "prep_cpu_ns"}
COSTS = (
    "prep_wall_ns",
    "prep_cpu_ns",
    "wall_ns",
    "cpu_ns",
    "caller_ns",
    "worker_ms",
    "combined_wall_ns",
    "combined_cpu_ns",
)


def quality(text, scores):
    """RC1 code 8 and empty take precedence over the quality mask."""
    perf.fingerprints(scores)
    fields = dict(zip(SCORE_ORDER, scores, strict=True))
    flags = factor._filter(dict(text=text, **fields))
    f32 = {k: factor._f32(v) for k, v in fields.items()}
    mask = sum(
        bit
        for k, bit in BITS.items()
        if not factor.BOUNDS[k][0] <= f32[k] <= factor.BOUNDS[k][1]
    )
    if flags["oversize"]:
        reason = "quality8"
    elif flags["empty"]:
        reason = "empty"
    else:
        reason = f"quality{mask}" if mask else "accepted"
    require(flags["accepted"] == (reason == "accepted"), "rc3_quality")
    return reason, f32


def reading(case, row):
    reason, scores = quality(row["text"], row["scores"])
    ref = tuple(measure.words(case["text"]))
    hyp = tuple(measure.words(row["text"]))
    raw = factor._lexical(case, ref, hyp)
    return dict(
        reason=reason,
        scores_f32=scores,
        ref_words=len(ref),
        raw=raw,
        projected=raw if reason == "accepted" else factor._lexical(case, ref, ()),
    )


def validate_call(row, job, plan):
    run, i, level, arm = job
    require(
        type(row) is dict
        and row.keys() == CALL
        and type(row["index"]) is int
        and (row["run"], row["index"], row["level"], row["arm"]) == job,
        "rc3_order",
    )
    perf.timing(row)
    require(
        all(
            type(row[k]) is int and 0 <= row[k] < 2**63
            for k in ("prep_wall_ns", "prep_cpu_ns", "worker_ms")
        )
        and row["worker_ms"] <= row["wall_ns"] // 1_000_000 + 1
        and type(row["text"]) is str
        and len(row["text"].encode()) <= 65536
        and row["text_sha256"] == sha(row["text"].encode())
        and row["pcm_sha256"] == plan["views"][i][level][arm]["pcm_f32le_sha256"]
        and perf.fingerprints(row["scores"]).items() <= row.items(),
        "rc3_read",
    )
    if level == "original" and arm == "neutral":
        require(inp.fingerprint(row) == plan["reference"]["anchors"][i], "rc3_anchor")


def validate(plan, block):
    require(
        type(block) is dict
        and block.keys() == BLOCK
        and block["backend"] == plan["reference"]["backend"]
        and type(block["nice"]) is int
        and block["nice"] == 13
        and encode(block["cpus"]) == encode(list(boot.FREE))
        and type(block["load"]) is dict
        and block["load"].keys() == perf.TIMES
        and type(block["calls"]) is list
        and len(block["calls"]) == len(inp.SCHEDULE),
        "rc3_ledger",
    )
    perf.timing(block["load"])
    for job, row in zip(inp.SCHEDULE, block["calls"], strict=True):
        validate_call(row, job, plan)
    scans = []
    peak = 0
    for row in (block["load"], *block["calls"]):
        require(
            peak <= row["peak_kib"] and row["wall_ns"] <= 1200 * 10**9,
            "rc3_usage",
        )
        scans.extend((row["threads_before"], row["threads_after"]))
        peak = row["peak_kib"]
    require(encode(scans) == encode(block["checked_threads"]), "rc3_threads")


def dist(series, *, total=True):
    values = sorted(series)

    def rank(pct):
        return values[(len(values) * pct + 99) // 100 - 1]

    result = dict(p50=rank(50), p95=rank(95), p99=rank(99), maximum=values[-1])
    if total:
        result["total"] = sum(values)
    return result


def costs(rows):
    # Keep the worker timer separate. It is nested in wall_ns, not additive.
    measured = [
        dict(
            r,
            combined_wall_ns=r["prep_wall_ns"] + r["wall_ns"],
            combined_cpu_ns=r["prep_cpu_ns"] + r["cpu_ns"],
        )
        for r in rows
    ]
    return dict(
        count=len(rows),
        **{key: dist(r[key] for r in measured) for key in COSTS},
        **{
            key: dist((r[key] for r in rows), total=False)
            for key in ("before_bytes", "after_bytes", "peak_kib")
        },
    )


def cohort(items):
    words = sum(item["ref_words"] for item in items)
    reasons = Counter(item["reason"] for item in items)
    result = dict(
        count=len(items),
        ref_words=words,
        reasons={reason: reasons[reason] for reason in REASONS},
    )
    for key in PROJECTIONS:
        values = {k: sum(item[key][k] for item in items) for k in items[0][key]}
        values["wer_pct"] = (
            round(values["word_errors"] * 100 / words, 6) if words else None
        )
        result[key] = values
    return result


def paired(case, a, b, first, second):
    """Per-wave vetoes. A different wave can never pay for a lost answer."""
    reasons = []
    if case["request"] and a["reason"] == "accepted" and b["reason"] != "accepted":
        reasons.append("accepted_lost")
    for key in PROJECTIONS:
        left, right = a[key], b[key]
        for name in ("exact_text", "same_direction", "named_direction", "initial_nexa"):
            if name == "initial_nexa" and not case["named"]:
                continue
            if left[name] and not right[name]:
                reasons.append(f"{key}_lost_{name}")
        if case["request"] and right["word_errors"] > left["word_errors"]:
            reasons.append(f"{key}_more_word_errors")
        for name in ("opposite", "negation_dropped"):
            if right[name]:
                reasons.append(f"{key}_{name}")
        if right["exposed"] and not left["exposed"]:
            reasons.append(f"{key}_new_exposure")
    changed = first["text"] != second["text"]
    return dict(
        index=first["index"],
        before=a["reason"],
        after=b["reason"],
        text_changed=changed,
        words_changed=measure.words(first["text"]) != measure.words(second["text"]),
        f32_changed=first["f32_sha256"] != second["f32_sha256"],
        f64_changed=first["f64_sha256"] != second["f64_sha256"],
        exact_before=a["raw"]["exact_text"],
        exact_after=b["raw"]["exact_text"],
        blocked_by=reasons,
    )


def transitions(rows):
    q1 = [r for r in rows if r["before"] == "quality1"]
    accepted = [r for r in q1 if r["after"] == "accepted"]
    return dict(
        count=len(rows),
        text_changed=sum(r["text_changed"] for r in rows),
        words_changed=sum(r["words_changed"] for r in rows),
        f32_changed=sum(r["f32_changed"] for r in rows),
        f64_changed=sum(r["f64_changed"] for r in rows),
        quality1_before=len(q1),
        quality1_after=sum(r["after"] == "quality1" for r in rows),
        new_quality1=sum(
            r["before"] != "quality1" and r["after"] == "quality1" for r in rows
        ),
        from_quality1={k: sum(r["after"] == k for r in q1) for k in REASONS},
        quality1_raw_exact=sum(r["exact_before"] for r in q1),
        recovered_exact=sum(r["exact_after"] for r in accepted),
        recovered_exact_unchanged=sum(
            r["exact_after"] and not r["text_changed"] for r in accepted
        ),
        accepted_changed=sum(r["text_changed"] for r in accepted),
        accepted_inexact=sum(not r["exact_after"] for r in accepted),
    )


def contrast(cases, rows, items):
    by_group = {
        group: [i for i in range(inp.WARM) if cases[i]["request"] is request]
        for group, request in (("requests", True), ("controls", False))
    }
    pairs = [
        paired(
            cases[i],
            items["neutral"][i],
            items["peak"][i],
            rows["neutral"][i],
            rows["peak"][i],
        )
        for i in range(inp.WARM)
    ]
    changes = {
        g: transitions([pairs[i] for i in indices]) for g, indices in by_group.items()
    }
    arms = {
        arm: dict(
            costs=costs(rows[arm]),
            **{
                g: cohort([items[arm][i] for i in indices])
                for g, indices in by_group.items()
            },
        )
        for arm in inp.ARMS
    }
    blocked = {reason for r in pairs for reason in r["blocked_by"]}
    req = changes["requests"]
    if req["quality1_before"] == 0:
        blocked.add("no_baseline_quality1")
    if req["quality1_after"] >= req["quality1_before"]:
        blocked.add("no_quality1_decrease")
    if not req["recovered_exact"]:
        blocked.add("no_exact_recovery")
    # Include preparation in both limits, without charging the hashing pass.
    a, b = (arms[arm]["costs"] for arm in inp.ARMS)
    for arm in inp.ARMS:
        if arms[arm]["costs"]["combined_wall_ns"]["maximum"] >= 18 * 10**9:
            blocked.add(arm + "_deadline")
    for unit, statistic in (("wall", "p95"), ("cpu", "total")):
        field = "combined_" + unit + "_ns"
        if 10 * b[field][statistic] > 11 * a[field][statistic]:
            blocked.add(unit + "_" + statistic)
    return dict(arms=arms, changes=changes, pairs=pairs, blocked_by=sorted(blocked))


def summarize(plan, cases, block):
    validate(plan, block)
    require(
        len(cases) == inp.WARM + 1
        and all(c["request"] is (i % 2 == 0) for i, c in enumerate(cases)),
        "rc3_cases",
    )
    # Never count the first call. It is an independent parity check.
    rows = {
        job: row for job, row in zip(inp.SCHEDULE[1:], block["calls"][1:], strict=True)
    }
    items = {job: reading(cases[job[1]], row) for job, row in rows.items()}
    order_changes = []
    for i, level, arm in inp.FORWARD:
        first, second = (rows[(p, i, level, arm)] for p in inp.PASSES)
        fields = [k for k in inp.FINGERPRINT if first[k] != second[k]]
        if fields:
            order_changes.append(dict(index=i, level=level, arm=arm, fields=fields))
    blocked = {"order_changed"} if order_changes else set()
    contrasts = {}
    for run in inp.PASSES:
        contrasts[run] = {}
        for level in inp.LEVELS:

            def group(source):
                return {
                    arm: [source[(run, i, level, arm)] for i in range(inp.WARM)]
                    for arm in inp.ARMS
                }

            comparison = contrast(cases, group(rows), group(items))
            contrasts[run][level] = comparison
            blocked.update(comparison["blocked_by"])
    return dict(
        measured=len(rows),
        warmup=1,
        anchored_original=2 * inp.WARM,
        anchored_warmup=1,
        order_changes=order_changes,
        contrasts=contrasts,
        readings=[
            dict(run=p, index=i, level=level, arm=a, **v)
            for (p, i, level, a), v in items.items()
        ],
        blocked_by=sorted(blocked),
    )
