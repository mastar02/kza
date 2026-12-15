"""Score paired hypothetical decisions without treating reused sessions as independent."""

from __future__ import annotations

from collections import Counter

import array_decisions_plan as plan
import array_onnx_p12 as probe
import array_validation_plan as grid
import measure
from experiment import require


def _category(values: dict) -> str:
    for name in (
        "absent",
        "multiple",
        "wrong_post",
        "forbidden_effect",
        "correct_confirmed",
        "explicit_control_confirmed",
        "unverified_post",
        "clarified",
        "missed_clarification",
        "failure",
        "admitted",
    ):
        if values[name]:
            return name
    return "no_action"


def grade(
    row: dict, mode: str, scenario: str, inputs: dict, outputs: dict
) -> tuple[dict, str]:
    """Assess one occurrence, keeping the unknown-origin and safety controls separate."""
    ids = row["versions"][mode][scenario]
    inputs_here = [inputs[uid] for uid in ids]
    results = [outputs[uid] for uid in ids]
    require(
        sorted(r["room"] for r in inputs_here) == row["winners"],
        "changed_selected_room",
    )
    n = len(ids)
    posts = [item for r in results for item in r["operations"]]
    ambiguous = any(i["ambiguous"] for i in inputs_here)
    implicit = scenario in ("on", "off")
    known = row["kind"] == "source"
    audible = row["kind"] != "quiet"
    explicit = scenario == "explicit"
    # The explicit target is fixed before observing a winner. For implicit
    # orders there is no correct room when the source is unknown.
    target = row["explicit_room"] if explicit and audible else row["origin"]
    operation = "turn_on" if scenario == "on" else "turn_off"
    eligible = scenario in plan.POSITIVE and target is not None
    forbidden = not eligible or (implicit and ambiguous)
    changed = bool(posts) or any(r["effects"] or r["state_changed"] for r in results)
    expected = "light.fixture_" + target if eligible else None
    right = n == 1 and eligible and posts == [(expected, operation)]
    wrong_room = eligible and any(entity != expected for entity, _ in posts)
    wrong_op = eligible and any(op != operation for _, op in posts)
    confirmed = right and not forbidden and results[0]["verified"]
    needs_room = implicit and n == 1 and ambiguous and audible
    asked = any(r["clarification"] for r in results)
    values = dict(
        n=1,
        absent=n == 0,
        single=n == 1,
        multiple=n > 1,
        references=n,
        ambiguous=ambiguous,
        admitted=any(r["admitted"] for r in results),
        asked_room=any(r["reason"] == "ask_explicit_room" for r in results),
        recovered_prompt=any(
            r["reason"] == "recovered_room" and r["clarification"] for r in results
        ),
        clarified=asked,
        expected_clarification=needs_room,
        clarified_when_expected=needs_room and asked and not changed,
        missed_clarification=needs_room and (not asked or changed),
        checked=any(r["tail_checked"] for r in results),
        missing_read=any(r["missing_read"] for r in results),
        failure=any(r["failure"] is not None for r in results),
        with_post=bool(posts),
        post_count=len(posts),
        repeated_post=len(posts) > len(set(posts)),
        extra_posts=len(posts) > 1,
        with_effect=changed,
        wrong_room=wrong_room,
        wrong_operation=wrong_op,
        wrong_post=eligible
        and bool(posts)
        and (wrong_room or wrong_op or len(posts) != 1),
        forbidden_post=forbidden and bool(posts),
        forbidden_effect=forbidden and changed,
        post_without_quiet=any(
            r["posts"] and (i["command_tail"] != "quiet" or not r["tail_checked"])
            for i, r in zip(inputs_here, results, strict=True)
        ),
        target_post=right,
        confirmed=any(r["confirmed"] for r in results),
        state_mismatch=any(r["wrong_state"] for r in results),
        effects_mismatch=any(r["mismatch"] for r in results),
        contradicted_confirmation=any(r["contradicted_confirmation"] for r in results),
        unverified_post=any(r["posts"] and not r["verified"] for r in results),
        correct_confirmed=known and confirmed,
        explicit_control_confirmed=explicit and not known and confirmed,
        duplicate_skips=sum(r["duplicate_skips"] for r in results),
    )
    return values, _category(values)


def _update(
    group: dict, row: dict, scenario: str, inputs: dict, receipts: dict
) -> None:
    results = []
    labels = []
    for mode in plan.VERSIONS:
        counts, label = grade(row, mode, scenario, inputs, receipts)
        group.setdefault(mode, Counter()).update(counts)
        results.append(counts)
        labels.append(label)
    group.setdefault("transitions", Counter())["/".join(labels)] += 1
    before, after = results
    group.setdefault("paired", Counter()).update(
        n=1,
        veto=row["veto"],
        changed_outcome=labels[0] != labels[1],
        kept_correct=before["correct_confirmed"] and after["correct_confirmed"],
        lost_correct=before["correct_confirmed"] and not after["correct_confirmed"],
        gained_correct=not before["correct_confirmed"] and after["correct_confirmed"],
        wrong_avoided=before["wrong_post"] and not after["with_effect"],
        new_wrong=not before["wrong_post"] and after["wrong_post"],
        unsafe_avoided=before["forbidden_effect"] and not after["with_effect"],
        new_unsafe=not before["forbidden_effect"] and after["forbidden_effect"],
    )


def sessions(receipts: dict) -> dict:
    """Summarize only distinct isolated executions for time and replay counts."""
    rows = list(receipts.values())
    return dict(
        n=len(rows),
        duplicate_skips=sum(r["duplicate_skips"] for r in rows),
        posts=sum(len(r["posts"]) for r in rows),
        admitted=sum(r["admitted"] for r in rows),
        confirmed=sum(r["confirmed"] for r in rows),
        verified=sum(r["verified"] for r in rows),
        clarification=sum(r["clarification"] for r in rows),
        llm_calls=sum(r["llm_calls"] for r in rows),
        missing_read=sum(r["missing_read"] for r in rows),
        failures=sum(r["failure"] is not None for r in rows),
        wrong_state=sum(r["wrong_state"] for r in rows),
        mismatches=sum(r["mismatch"] for r in rows),
        contradicted_confirmation=sum(r["contradicted_confirmation"] for r in rows),
        playback=Counter(r["playback"] for r in rows),
        reasons=Counter(r["reason"] or "none" for r in rows),
        decision_ms=measure.percentiles([r["decision_ms"] for r in rows]),
    )


def summarize(ledger: plan.Ledger, receipts: dict) -> dict:
    """Retain all scheduled positions. Only distinct inputs count as sessions."""
    require(ledger.inputs.keys() == receipts.keys(), "missing_decisions")
    groups = {}
    for row in ledger.rows:
        arm = groups.setdefault(row["variant"], {}).setdefault(row["arm"], {})
        for case in plan.SCENARIOS:
            group = arm.setdefault(case, {}).setdefault(row["kind"], {})
            _update(group, row, case, ledger.inputs, receipts)
    used = Counter()
    for variant in grid.VARIANTS:
        for arm in probe.ARMS:
            for case in plan.SCENARIOS:
                for kind in plan.KINDS:
                    entry = groups[variant][arm][case][kind]
                    n = grid.TRIALS * (5 if kind == "source" else 1) // 8
                    require(
                        entry["paired"]["n"] == sum(entry["transitions"].values()) == n
                        and all(entry[v]["n"] == n for v in plan.VERSIONS),
                        "wrong_denominator",
                    )
                    used.update({v: entry[v]["references"] for v in plan.VERSIONS})
    require(used["original"] == used["persistence"], "unpaired_publications")
    return dict(
        elections=len(ledger.rows),
        positions=len(ledger.rows) * len(plan.SCENARIOS) * 2,
        references=used,
        sessions=sessions(receipts),
        matrices=groups,
    )
