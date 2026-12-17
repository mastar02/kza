"""WN4. Score invocations independently of verb, response or authority."""

from collections import Counter, defaultdict
import math
import time

from experiment import require
from hybrid_run import encode, sha
import measure
import wake_address_bank as held
import wake_address_front as front
from wake_address_data import ARMS, CUT
import wake_sequence_report as old

DIRECTED = ("request", "negated", "cancelled")
ROLES = dict(
    direct="request",
    negated="negated",
    cancel="cancelled",
    quoted="quoted",
    rival="confusable",
    unnamed="omitted",
)
assert set(ROLES) == set(held.acoustic.ROLES) and set(ROLES.values()) == set(
    old.wn1.CATEGORIES
)
BENCHES = ("ba15", "wn4v")


def inputs(root, pin, producer):
    """Keep every row. Unknowns cannot be silently removed from denominators."""
    known, cases, history = old._verified(root)
    rows = []
    for case, row in zip(cases, known, strict=True):
        wav = old.ai.cache.read(root / old.ai.BANK, case["id"] + ".wav", case["sha256"])
        require(len(wav) == 44 + row["frames"] * 2 * front.FRAME, "wn4_ba15_wave")
        rows.append(("ba15", row, wav[44:]))
    for case, pcm in held.verified(root, pin, producer):
        require(case.addressed == (ROLES[case.role] in DIRECTED), "wn4_held_role")
        row = dict(
            category=ROLES[case.role],
            voice=case.voice,
            profile=case.profile,
            item=case.family,
            onset=case.onset,
            end=case.end,
            longer=case.original_samples > 128000,
        )
        rows.append(("wn4v", row, pcm))
    require(Counter(r[0] for r in rows) == {"ba15": 1152, "wn4v": 384}, "wn4_counts")
    return rows, history


def _counts(group, arm):
    def hits(key):
        return sum(r[arm][key] for r in group)

    ordinary = sum(r.get("history") == "published" for r in group)
    return dict(
        n=len(group),
        addressed=sum(r["category"] in DIRECTED for r in group),
        true_positives=sum(
            r[arm]["detected"] and r["category"] in DIRECTED for r in group
        ),
        false_positives=sum(
            r[arm]["detected"] and r["category"] not in DIRECTED for r in group
        ),
        false_negatives=sum(
            not r[arm]["detected"] and r["category"] in DIRECTED for r in group
        ),
        repeat_pulses=sum(
            max(0, n - 1)
            for n in Counter(
                r["pcm_sha256"] for r in group if r[arm]["detected"]
            ).values()
        ),
        no_vad=sum(r["f"] is None for r in group),
        no_window=sum(r[arm]["score"] is None for r in group),
        detected=hits("detected"),
        before_voice=hits("early") if group and "onset" in group[0] else None,
        original_deliveries=ordinary if group and "history" in group[0] else None,
        before_ordinary=hits("emit") if group and "history" in group[0] else None,
        opportunities=hits("opportunity") if group and "history" in group[0] else None,
        clear=hits("clear") if group and "history" in group[0] else None,
    )


def _summary(rows, arm, bench):
    def tally(parts):
        return _counts(list(parts), arm)

    def groups(key):
        d = defaultdict(list)
        for r in rows:
            d[str(r[key])].append(r)
        return {k: tally(rs) for k, rs in d.items()}

    direct = [r for r in rows if r["category"] in DIRECTED]
    requests = [r for r in direct if r["category"] == "request"]
    out = dict(
        total=tally(rows),
        by_category=groups("category"),
        addressed=tally(direct),
        directed_veto=tally(r for r in direct if r["category"] != "request"),
        unaddressed=tally(r for r in rows if r["category"] not in DIRECTED),
        requests=tally(requests),
        by_voice=groups("voice"),
        by_profile=groups("profile"),
        by_item=groups("item"),
        off_request=tally(
            r for r in requests if r["item"] == (0 if bench == "ba15" else "off")
        ),
    )
    if bench == "ba15":
        missing = [r for r in requests if r["history"] != "published"]
        out["missing_requests"] = tally(missing)
        out["missing_literal"] = tally(r for r in missing if r["item"] == 0)
    else:
        out["above_eight_seconds"] = tally(r for r in rows if r["longer"])
        out["within_eight_seconds"] = tally(r for r in rows if not r["longer"])
    out["by_request_item"] = {
        str(k): tally(r for r in requests if r["item"] == k)
        for k in sorted({r["item"] for r in requests})
    }
    return out


def _decision(row, f, p):
    known = "history" in row
    detected = p is not None and p >= CUT
    end = (f + 16) * front.FRAME if f is not None else 0
    emit = detected and known and row["when"] in ("none", "wait", "fire", "after")
    opportunity = emit and row["result"] == "opportunity"
    return dict(
        score=p,
        detected=detected,
        early=detected and row.get("onset") is not None and end <= row["onset"],
        emit=emit,
        opportunity=opportunity,
        clear=opportunity and row["when"] == "none" and row["history"] != "published",
    )


def summaries(grouped):
    results = {}
    for arm in ARMS:
        details = {k: _summary(grouped[k], arm, k) for k in BENCHES}
        blocked = []
        for bench, b in details.items():
            if b["unaddressed"]["detected"]:
                blocked.append(bench + "_unaddressed")
            if b["total"]["before_voice"]:
                blocked.append(bench + "_before_voice")
        if not details["ba15"]["missing_literal"]["clear"]:
            blocked.append("no_clear_missing_literal")
        results[arm] = dict(**details, discard=bool(blocked), blockers=blocked)
    return results


def changes(rows):
    def pair(group):
        outcomes = Counter()
        for r in group:
            direct = r["category"] in DIRECTED
            left, right = (r[arm]["detected"] for arm in ARMS)
            outcomes["direct" if direct else "not_addressed"] += 1
            if left != right:
                outcomes[
                    ("new" if right else "lost") + ("_hit" if direct else "_false")
                ] += 1
        return dict(
            n=len(group),
            **{
                k: outcomes[k]
                for k in (
                    "direct",
                    "not_addressed",
                    "new_hit",
                    "lost_hit",
                    "new_false",
                    "lost_false",
                )
            },
        )

    out = dict(total=pair(rows))
    for key in ("voice", "profile", "item", "category"):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[key])].append(row)
        out["by_" + key] = {name: pair(group) for name, group in groups.items()}
    return out


def _quality(rows):
    counts = Counter(row["category"] for row in rows)
    require(
        set(counts) == set(old.wn1.CATEGORIES) and len(set(counts.values())) == 1,
        "wn4_roles",
    )


def measure_calls(engine, rows, exposures, judge, reverse):
    """No annotation, id or history is visible to the feature or model code."""
    seen = set()
    timings = defaultdict(list)
    grouped = {b: [] for b in BENCHES}
    for bench, row, pcm in reversed(rows) if reverse else rows:
        pin = sha(pcm)
        require(pin not in exposures and pin not in seen, "wn4_overlap")
        seen.add(pin)
        start = time.perf_counter_ns()
        f, x = front.window(engine, pcm)
        timings["vad"].append(time.perf_counter_ns() - start)
        if bench == "ba15":
            require(f == row["first_vad"], "wn4_native")
        record = dict(row, f=f, pcm_sha256=pin)
        if x is not None:
            start = time.perf_counter_ns()
            features = front.features(x)
            timings["features"].append(time.perf_counter_ns() - start)
            repeated = front.features(x, check=True)
            require(features.tobytes() == repeated.tobytes(), "wn4_repeated")
        for arm in reversed(ARMS) if reverse else ARMS:
            p = None
            if x is not None:
                start = time.perf_counter_ns()
                p = judge(arm, features)
                timings[arm].append(time.perf_counter_ns() - start)
                require(
                    type(p) is float and math.isfinite(p) and 0 <= p <= 1, "wn4_value"
                )
            record[arm] = _decision(row, f, p)
        grouped[bench].append(record)
    for subset in grouped.values():
        if reverse:
            subset.reverse()
        _quality(subset)
    return dict(
        wave_results_sha256=sha(encode(grouped)),
        arms=summaries(grouped),
        augmented_vs_original={k: changes(v) for k, v in grouped.items()},
        ready=len(rows)
        - sum(
            r["original"]["score"] is None
            for subset in grouped.values()
            for r in subset
        ),
    ), {
        k: measure.percentiles([x / 1e6 for x in timings[k]])
        for k in ("vad", "features", *ARMS)
    }
