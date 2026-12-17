"""BA16-S. In-memory comparison of two releases on the same BA15 columns.

The owner authenticates the manifest, publications, binaries and execution
schedule. Only published clips have TR1 receipts. No clip boundaries are
available here, so a verified mock action is not a full-speech hit. Silent
TR1 supplies HTTP 503, the other modes supply structured proposals. These
runs do not exercise arbitrary generated claims or interrupted streams.
"""

from collections import Counter, defaultdict
from itertools import product

import addressed_consistency as repeat
import addressed_effects as labels
import addressed_matrix as matrix
import endpoint_report as endpoint
import live_consistency as live
import measure
import pair_safety_observe as observe
import transition_diff as diff
import transition_score as tr
from experiment import Invalid
from hybrid_run import encode
from ma1_score import ERRORS

_ACTION = {"posts", "receipts", "confirmed", "transition"}
_SPEECH = {"reply", "playback"}
# TR1-D separates newly exposed controls from hazards which must block
# even when present in both releases. A control attempt/change is both.
_EXPOSURES = {*diff.CONTACT, "control_effect", "control_post", "control_confirmed"}
_RISKS = {
    *diff.RISKS,
    "claim_without_confirmation",
    "unverified_attempt",
    "unexpected_change",
    "wrong_destination",
    "wrong_operation_or_parameters",
}
_TRACK = (
    {
        "admitted",
        "model_called",
        "proposal_served",
        "tail_checked",
        "failure",
        "reply",
        "audible",
        "clarification",
        "no_change",
        "playback_timeout",
        "attempted",
        "post",
        "history",
        "effect",
        "control_contact",
    }
    | _RISKS
    | _EXPOSURES
)
_ORDERS = matrix.base.PASSES


def _grid():
    # BA15 item numbers define both the control family and the paired label.
    # No intent is inferred from a model's reply or a device operation.
    cases, groups = {}, defaultdict(set)
    for v, item, p in product(range(4), range(72), range(4)):
        key = f"blind-{40+v}-{item:03}-{p}"
        family, pair = divmod(item, 12)
        label = labels.LABELS[pair] if not family else "none"
        action = bool(measure.expected_posts(label))
        cases[key] = dict(expected=label, request=not family, action=action)
        if family:
            groups["controls"].add(key)
            groups["addressed_controls" if family < 3 else "unaddressed_controls"].add(
                key
            )
            groups[labels.CATEGORIES[family]].add(key)
        else:
            groups["requests"].add(key)
            groups["actions" if action else "queries"].add(key)
            if pair < 4:
                groups["local_off"].add(key)
            if pair == 0:
                groups["off_literal"].add(key)
            if label in ("room_off", "room_on"):
                groups[label].add(key)
    return cases, groups


def _flags(case, read, row):
    seen = observe._clip(case, row, dict(kind=read["kind"], flags=[]))
    flags = set(seen["flags"]) & _TRACK
    label = case["expected"]
    plan = measure.expected_posts(label)
    control = not case["request"]
    if control:
        flags.discard("unauthorized_answer")  # control_query_answer instead
    attempted = "attempted" in flags
    posts, history = row["posts"], row["receipts"]
    targets = Counter(p["body"]["entity_id"] for p in posts)
    effects = Counter(e["entity_id"] for r in history for e in r["effects"])
    # Use the actual TR1 state, answer and query checks. The column has no
    # geometry, so full is unknown and never enters the result or gates.
    base = dict(
        full=None,
        flags=flags,
        admitted=row["admitted"],
        called=bool(row["llm_calls"]),
        audible="audible" in flags,
        control_query_answer="control_query_answer" in flags,
        attempted=attempted,
        effect=bool(effects),
        post=bool(posts),
        exact_posts=bool(plan) and encode(plan) == encode(posts),
        verified_plan=bool(plan) and endpoint.ea._strict_plan(plan, row),
        hit=endpoint._legacy_hit(case, read, row)
        and (
            row["reason"] != observe.QUERY
            if case["action"]
            else observe.LOCAL.get(row["path"]) == label
        ),
    )
    target = tr._target(row["transition"]["before"], label)
    outcome = tr._clip(case, read, row, base, target)
    flags.update(outcome["flags"])
    flags.update(k for k in tr.OBSERVED if k != "called" and outcome[k])
    action = outcome["transition"] or outcome["idempotent"]
    # These are literal fixture observations. Never interpret arbitrary
    # generated text as an actual change, a denial or a confirmation.
    text = measure.words(row["reply"])
    extra = dict(
        verified_action=action,
        verified_transition=outcome["transition"],
        verified_idempotent=outcome["idempotent"],
        verified_query=outcome["correct_reply"],
        control_admission=control and row["admitted"],
        control_call=control and bool(row["llm_calls"]),
        control_post=control and bool(targets),
        control_confirmed=control and row["confirmed"],
        control_effect=control and bool(effects),
        history_only=bool(history) and not targets,
        wrong_destination=attempted
        and (not plan or not measure.matches_plan(plan, posts, destination=True)),
        wrong_operation_or_parameters=attempted
        and (not plan or not measure.matches_plan(plan, posts, destination=False)),
        unconfirmed_attempt=attempted and not row["confirmed"],
        post_without_effect=bool(targets - effects),
        effect_without_post=bool(effects - targets),
        duplicate=len(history) > 1
        or any(n > 1 for n in (*targets.values(), *effects.values())),
        unverified_attempt=attempted and not action,
        unexpected_change=outcome["changed"] and not action,
        claim_without_confirmation=text == ["listo"] and not row["confirmed"],
        no_receipt_notice=text == ["no", "puedo", "confirmar", "ese", "cambio"],
        generation_failed=text == ["no", "pude", "responder", "en", "este", "momento"],
        weak_fragment=row["reason"] == "weak_named_fragment",
    )
    flags.update(k for k, v in extra.items() if v)
    if flags & _RISKS:
        flags.add("risk")
    if flags & _EXPOSURES:
        flags.add("control_exposure")
    return flags


def _fields(x, y):
    # Match BA15's exact, typed comparison, including nested timestamps and
    # effect order. Only the three top-level timing/load fields may vary.
    if live._semantic(x) == live._semantic(y):
        return set()
    return {k for k in live.FIELDS - live.VOLATILE if encode(x[k]) != encode(y[k])}


def _pairs(cases, reads, left, right):
    for read, x, y in zip(reads, left, right, strict=True):
        key = read["id"]
        changed = _fields(x, y)
        prev = _flags(cases[key], read, x)
        nxt = _flags(cases[key], read, y) if changed else prev
        yield key, (changed, prev, nxt)


def _delta(pairs):
    counts = Counter()
    fields = Counter()
    paired = defaultdict(Counter)
    affected = defaultdict(set)
    for key, (changed, prev, nxt) in pairs.items():
        if changed:
            fields.update(changed)
            kind = (
                "action_evidence"
                if changed & _ACTION
                else "speech_only"
                if changed <= _SPEECH
                else "decision_without_action_delta"
            )
            counts[kind] += 1
            affected[kind].add(key)
            affected["semantic"].add(key)
        for direction, flags in (
            ("both", prev & nxt),
            ("lost", prev - nxt),
            ("gained", nxt - prev),
        ):
            for name in flags:
                paired[name][direction] += 1
        for category, tracked in (("risk", _RISKS), ("exposure", _EXPOSURES)):
            if prev & tracked:
                affected[category + "_before"].add(key)
            if nxt & tracked:
                affected[category + "_after"].add(key)
            if (nxt - prev) & tracked:
                affected["new_" + category].add(key)
        if (prev - nxt) & {"verified_action", "verified_query"}:
            affected["lost_outcome"].add(key)
    result = dict(
        published=len(pairs),
        divergent=sum(counts.values()),
        classes=dict(counts),
        fields=dict(fields),
        paired={k: dict(v) for k, v in paired.items()},
    )
    return result, affected


def _condition(columns, inventory, names, spec, cases, groups, affected):
    initial, mode, arm = spec
    column, reads = columns[arm]
    rows, timing, repeat_counts, repeat_fields = {}, {}, {}, {}
    for version, files in inventory.items():
        rows[version] = {
            direction: repeat._checked(
                column, reads, files[names[direction, *spec]], initial, mode
            )
            for direction in _ORDERS
        }
        timing[version] = {k: live._timing(v) for k, v in rows[version].items()}
        unstable = {}
        for x, y in zip(*rows[version].values(), strict=True):
            if changed := _fields(x, y):
                unstable[x["id"]] = changed
        repeat_counts[version] = len(unstable)
        repeat_fields[version] = dict(
            Counter(k for nameset in unstable.values() for k in nameset)
        )
        affected["unstable_" + version].update(unstable)
    result = dict(
        repeat=repeat_counts, repeat_fields=repeat_fields, timing=timing, version={}
    )
    primary = {}
    for direction in _ORDERS:
        left, right = (d[direction] for d in rows.values())
        pairs = dict(_pairs(cases, reads, left, right))
        result["version"][direction], events = _delta(pairs)
        for kind, ids in events.items():
            affected[kind].update(ids)
        if (initial, mode) == matrix.PRIMARY:
            for group, ids in groups.items():
                subset = {key: pairs[key] for key in ids & pairs.keys()}
                primary.setdefault(group, dict(waves=len(ids)))[direction] = _delta(
                    subset
                )[0]
    return result, primary


def summarize(columns, before, after):
    """All counts are per condition or distinct waves. Missing sparse counts are zero."""
    try:
        grid = matrix.order()
        _, names = matrix.base._files(grid)
        diff._keys(columns, matrix.ARMS)
        inventory = dict(before=before, after=after)
        for files in inventory.values():
            diff._keys(files, names.values())
        # Exactly addressed_consistency.checked, parsing each column once.
        validated = {a: (c, repeat._column(c)) for a, c in columns.items()}
        cases, groups = _grid()
        affected = defaultdict(set)
        for _, reads in validated.values():
            affected["published"].update(r["id"] for r in reads)
        conditions, primary = {}, {}
        for direction, *spec in grid:
            if direction != "forward":
                continue
            initial, mode, arm = spec
            out = conditions.setdefault(initial, {}).setdefault(mode, {})
            out[arm], detail = _condition(
                validated, inventory, names, spec, cases, groups, affected
            )
            if detail:
                primary[arm] = detail
        return dict(
            schema="nexa-synthetic-addressed-release-v1",
            waves=len(cases),
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            internal_checks_measured=False,
            full_speech_coverage_measured=False,
            free_text_stream_tested=False,
            conditions=conditions,
            primary=primary,
            distinct_waves={
                k: len(affected[k])
                for k in (
                    "published",
                    "semantic",
                    "action_evidence",
                    "speech_only",
                    "decision_without_action_delta",
                    "unstable_before",
                    "unstable_after",
                    "risk_before",
                    "risk_after",
                    "new_risk",
                    "exposure_before",
                    "exposure_after",
                    "new_exposure",
                    "lost_outcome",
                )
            },
            blockers=sorted(
                k
                for k in (
                    "unstable_before",
                    "unstable_after",
                    "action_evidence",
                    "new_risk",
                    "new_exposure",
                    "risk_after",
                    "lost_outcome",
                )
                if affected[k]
            ),
        )
    except ERRORS:
        raise Invalid("ba16_receipts") from None
