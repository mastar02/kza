"""Paired attribution and timing diagnostics. Rows are correlated replays."""

from __future__ import annotations

from collections import Counter, defaultdict

import array_delay_native as native
import array_lab as lab
import array_onnx_p12 as probe
from array_onnx_score import signature
from experiment import require


def _rates(rows: list) -> dict:
    n = len(rows)
    total = Counter()
    for row in rows:
        total.update(row)
    return dict(
        n=n,
        counts={k: int(v) for k, v in total.items()},
        pct={k: round(100 * v / n, 4) for k, v in total.items()},
    )


def _measure(row: dict, rotation: int, stable: bool, delays: list[int]) -> dict:
    events = row["observed"]["publications"]
    first = row["first_roles"]
    one = len(events) == 1
    unique = len(first) == 1
    clear = one and not events[0]["ambiguous"]
    usable = clear and not events[0]["recovered"]
    match = unique and one and lab.ROOMS[(rotation + first[0]) % 4] == events[0]["room"]
    metrics = dict(
        no_crossing=not first,
        first_tied=len(first) > 1,
        first_unique=unique,
        first_won=match,
        first_overruled=unique and one and not match,
        first_unpublished=unique and not events,
        first_multiple=unique and len(events) > 1,
        published=bool(events),
        single=one,
        lost=not events,
        multiple=len(events) > 1,
        clear=clear,
        clear_unrecovered=usable,
        ambiguous=one and not clear,
        recovered=one and events[0]["recovered"],
        lost_after_crossing=bool(first) and not events,
        lost_after_detection=bool(row["detected_rooms"]) and not events,
        order_unstable=not stable,
    )
    if row["kind"] == "source":
        right = row["result"] == "correct"
        wrong = row["result"] == "wrong"
        lead = delays.index(min(delays))
        minimum = delays.count(delays[lead]) == 1
        lead_won = (
            minimum and one and events[0]["room"] == lab.ROOMS[(rotation + lead) % 4]
        )
        metrics.update(
            unique_minimum_delay=minimum,
            minimum_delay_first=minimum and first == [lead],
            minimum_delay_won=lead_won,
            minimum_delay_won_clear=lead_won and clear,
            wrong_clear_minimum_delay=wrong and lead_won and clear,
            first_source=first == [0],
            first_distant=unique and first != [0],
            source_missing=row["crossings"][0] is None,
            distant_only=row["distant_only"],
            distant_before_source=row["distant_before_source"],
            correct=right,
            wrong=wrong,
            correct_clear=right and clear,
            wrong_clear=wrong and clear,
            correct_clear_unrecovered=right and usable,
            wrong_clear_unrecovered=wrong and usable,
            correct_ambiguous=right and not clear,
            wrong_ambiguous=wrong and not clear,
        )
    elif row["kind"] == "fallback":
        metrics.update(fallback_selected=row["result"] == "correct")
    return metrics


def _changes(before, after, ref: dict, row: dict, code: str) -> dict:
    """Distinguish changes in first crossing from changes in actual publication."""
    old, new = ref["crossings"], row["crossings"]
    residuals = [
        b - a - (int(y) - int(x))
        for a, b, x, y in zip(old, new, native.ORIGINAL, code, strict=True)
        if a is not None and b is not None
    ]
    singles = before["single"] and after["single"]
    return dict(
        first_roles_changed=ref["first_roles"] != row["first_roles"],
        first_frame_changed=ref["first_frame"] != row["first_frame"],
        role_crossing_added=any(
            a is None and b is not None for a, b in zip(old, new, strict=True)
        ),
        role_crossing_lost=any(
            a is not None and b is None for a, b in zip(old, new, strict=True)
        ),
        role_shift_residual=any(residuals),
        role_earlier_than_shift=any(delta < 0 for delta in residuals),
        role_later_than_shift=any(delta > 0 for delta in residuals),
        publication_changed=signature(ref) != signature(row),
        winner_changed=singles and ref["winners"] != row["winners"],
        clarity_changed=singles and before["clear"] != after["clear"],
        publication_lost=not before["lost"] and after["lost"],
        publication_gained=before["lost"] and not after["lost"],
        correct_clear_lost=before["correct_clear"] and not after["correct_clear"],
        correct_clear_gained=not before["correct_clear"] and after["correct_clear"],
        wrong_clear_new=not before["wrong_clear"] and after["wrong_clear"],
        wrong_clear_avoided=before["wrong_clear"] and not after["wrong_clear"],
    )


def _cohort(items: list) -> dict:
    def summarize(rows):
        return dict(
            measured=_rates([x[1] for x in rows]),
            vs_original=_rates([x[2] for x in rows]),
            stable_vs_original=_rates([x[2] for x in rows if x[3]]),
            unstable_at_either_end=sum(not x[3] for x in rows),
        )

    return dict(
        all=summarize(items),
        by_origin={
            room: summarize([x for x in items if x[0] == room]) for room in lab.ROOMS
        },
    )


def _arm(plan: dict, observations: list, arm: str) -> dict:
    rows = [r["arms"][arm] for r in observations]
    controls, blocks = defaultdict(list), defaultdict(dict)
    trials = plan["trials"]
    for i, (t, row) in enumerate(zip(trials, rows, strict=True)):
        twin = trials[i ^ 1]
        require(
            twin == t | dict(order=t["order"][::-1])
            and row["crossings"] == rows[i ^ 1]["crossings"],
            "order_changed_inputs",
        )
        stable = signature(row) == signature(rows[i ^ 1])
        m = _measure(
            row, t["rotation"], stable, plan["profiles"][t["profile"]]["delay"]
        )
        if t["profile"] in native.CONTROLS:
            controls[t["profile"]].append(m)
            continue
        level, code = t["profile"].split("_")
        block = blocks[level, t["sample"], t["rotation"], tuple(t["order"])]
        require(code not in block, "duplicate_pair")
        block[code] = (row, m, stable)

    groups = {name: defaultdict(list) for name in native.LEVELS}
    for (level, _, _, _), block in blocks.items():
        require(set(block) == set(native.SCHEDULES), "incomplete_pair")
        ref, before, old_stable = block[native.ORIGINAL]
        for code, (row, after, new_stable) in block.items():
            changes = _changes(before, after, ref, row, code)
            item = (row["origin"], after, changes, old_stable and new_stable)
            groups[level][code].append(item)

    levels = {}
    size = 8 * len(plan["samples"])
    for level, matrix in groups.items():
        require(
            all(len(matrix[c]) == size for c in native.SCHEDULES), "source_coverage"
        )
        balanced = [x for c in native.BALANCED for x in matrix[c]]
        levels[level] = dict(
            original=_cohort(matrix[native.ORIGINAL]),
            inverted=_cohort(matrix[native.INVERTED]),
            sync=_cohort(matrix[native.SYNC]),
            balanced=_cohort(balanced),
            by_source_delay={
                str(d): _cohort(
                    [x for c in native.BALANCED if int(c[0]) == d for x in matrix[c]]
                )
                for d in range(3)
            },
            other_schedules={
                c: _cohort(matrix[c])
                for c in native.BALANCED
                if c not in (native.ORIGINAL, native.INVERTED)
            },
        )
    require(all(len(controls[c]) == size for c in native.CONTROLS), "control_coverage")
    return dict(levels=levels, controls={k: _rates(v) for k, v in controls.items()})


def summarize(plan: dict, observations: list) -> dict:
    return {name: _arm(plan, observations, name) for name in probe.ARMS}
