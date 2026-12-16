"""Score the fixed abstention rule, counting both arrival orders within each gap."""

from __future__ import annotations

from collections import Counter, defaultdict

import array_delay_native as native
import array_delay_score as delay
import array_persistence_score as rule
from experiment import require


def group(name: str) -> str:
    """Positive gaps mean the source arrived later than the earliest rival."""
    if name in native.CONTROLS:
        return "control/" + name
    level, code = name.split("_")
    require(level in native.LEVELS and code in native.SCHEDULES, "unknown_schedule")
    if code == native.SYNC:
        return level + "/sync"
    gap = int(code[0]) - min(map(int, code[1:]))
    return f"{level}/{gap * 80:+d}ms"


def _clear(values):
    return sum(v for k, v in values.items() if k.endswith("_clear"))


def summarize(pairs, control):
    """A result missing a clear-hit denominator is never evidence of stability."""
    raw, margin, final, reasons = (Counter() for _ in range(4))
    mismatches = changed_order = 0
    for (a, first), (b, second) in pairs:
        same_winner = first == second
        changed_order += not (same_winner and a["before"] == b["before"])
        mismatches += not (same_winner and a["after"] == b["after"])
        for item in (a, b):
            old, mid, new = (item[k] for k in ("before", "margin", "after"))
            for x, y in ((old, mid), (mid, new)):
                require(
                    x == y
                    or (
                        x.endswith("_clear")
                        and y == x.removesuffix("_clear") + "_vetoed"
                    ),
                    "not_an_abstention",
                )
            raw[old] += 1
            margin[mid] += 1
            final[new] += 1
            reasons[item["reason"]] += 1
    original, kept = raw["correct_clear"], final["correct_clear"]
    require(len(pairs) > 0, "empty_group")
    failed = bool(
        final["duplicate"]
        or mismatches
        or changed_order
        or (
            _clear(final)
            if control
            else final["wrong_clear"] or 100 * kept < 98 * original
        )
    )
    decision = (
        "refuted"
        if failed
        else ("consistent" if control or original else "undemonstrated")
    )
    return dict(
        n=2 * len(pairs),
        order_pairs=len(pairs),
        order_mismatches_before=changed_order,
        order_mismatches_after=mismatches,
        before=dict(raw),
        margin=dict(margin),
        after=dict(final),
        initial_clear=_clear(raw),
        retained_clear=_clear(final),
        added_vetoes=_clear(raw) - _clear(final),
        correct_clear_retained_pct=(
            None if control or not original else 100 * kept / original
        ),
        reasons=dict(reasons),
        stability=decision,
    )


def _assess(plan, rows, collector, arm, i):
    row = rows[i]["arms"][arm]
    vote, _ = rule.assess(row, collector.clips[i][arm], collector.series[i][arm])
    kind = plan["trials"][i]["profile"]
    if kind not in native.CONTROLS:
        require(
            vote["before"]
            in (
                "missing",
                "duplicate",
                "correct_ambiguous",
                "wrong_ambiguous",
                "correct_clear",
                "wrong_clear",
            ),
            "unknown_source_outcome",
        )
    return vote, delay.signature(row)


def grade(plan, rows, collector, arm):
    groups = defaultdict(list)
    trials = plan["trials"]
    require(
        len(trials) == len(rows) == len(collector.clips) == len(collector.series)
        and len(rows) == len(plan["samples"]) * 232,
        "incomplete_coverage",
    )
    for i in range(0, len(rows), 2):
        t = trials[i]
        require(
            t | dict(order=t["order"][::-1]) == trials[i + 1]
            and rows[i]["pcm_sha256"] == rows[i + 1]["pcm_sha256"],
            "different_pairs",
        )
        groups[group(t["profile"])].append(
            tuple(_assess(plan, rows, collector, arm, j) for j in (i, i + 1))
        )
    results = {
        name: summarize(pairs, name.startswith("control/"))
        for name, pairs in sorted(groups.items())
    }
    require(
        set(results) == {group(k) for k in plan["profiles"]}
        and sum(r["n"] for r in results.values()) == len(rows),
        "incomplete_groups",
    )
    decisions = {r["stability"] for r in results.values()}
    return dict(
        groups=results,
        stability=next(
            s for s in ("refuted", "undemonstrated", "consistent") if s in decisions
        ),
    )
