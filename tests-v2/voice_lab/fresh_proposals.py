"""VN99-P. Fixed VD86 positions and the frozen FT58-I2 router, in memory.

All groups are VN99-R groups. A position counts once per arm, view and order.
Missing includes failed waves. Only a nonempty normalized EOS read can produce
route evidence or lexical losses. Full/partial refers to the principal script's
onset and end, irrespective of VAD closure, EOS, other speakers or a veto.
Native closure is unknown. No-veto counts mean only that the projected route
does not require that check. No veto is performed by this diagnostic.

A proposal is distinct from an accepted read of any kind. A matched query or
clarification can also carry requires_veto. Therefore named_intent and
named_values use the original bit, separately from WLA6's veto_required (the
subset of accepted named proposals). Room fields are never scored on VD86.
Changed proposal compares typed observations only where both sides propose.
Lost/gained are changes in flags, including adverse flags. No traversal is
selected, no arms pooled. The caller authenticates the inputs, tape and binary.
"""

from collections import Counter

from experiment import Invalid, require
import fresh_words as words
from fresh_words import ARMS, ORDERS, VIEWS
from hybrid_run import encode
import measure
from voice_design_capture import BAD
import whisper_edges_router as route

_PRIMARY = ("named_intent", "named_values", "accepted_named_proposal")
_RISK = ("rival_to_nexa", "lost_negation", "lost_marker")
_CHANGES = (
    *_PRIMARY,
    *_RISK,
    "named_values_full",
    "named_values_no_veto",
    "veto_required",
    "accepted_named_proposal_lost_marker",
)
_REDUCED = (
    "read",
    *_PRIMARY,
    "named_intent_requires_veto",
    "named_intent_no_veto",
    "named_values_requires_veto",
    "named_values_no_veto",
    "veto_required",
    *_RISK,
)


def _eligibility(cases):
    goals = Counter()
    intentions = set()
    for case in cases:
        pair = case["goal"], case["expected"]
        goal = route.typed._GOALS.get(pair)
        require(
            (goal is not None) is case["request"]
            and "room" not in case
            and route.typed._expected(case) is None,
            "vn99p_case",
        )
        if goal is not None:
            require(goal["intent"] in route.projection._SPECIFIC, "vn99p_goal")
            goals[pair[0]] += 1
            intentions.add(goal["intent"])
    require(
        set(goals) == {f"f{i:02d}" for i in range(1, 13)}
        and sum(goals.values()) == 768
        and len(intentions) == 11,
        "vn99p_mapping",
    )
    return dict(
        by_goal=dict(goals),
        mapped=sum(goals.values()),
        intents=len(intentions),
        controls=len(cases) - sum(goals.values()),
        target_eligible=0,
    )


def _coverage(slots, layout, view):
    leading, trailing, full, disjoint = set(), set(), set(), set()
    for i, ((_, _, marks), row) in enumerate(zip(slots, layout, strict=True)):
        part = row[view]
        if part is None:
            continue
        a, b = part["start"], part["end"]
        left, right = marks["onset"], marks["end"]
        if a > left:
            leading.add(i)
        if b < right:
            trailing.add(i)
        if a <= left and b >= right:
            full.add(i)
        if a >= right or b <= left:
            disjoint.add(i)
    return dict(full=full, partial=leading | trailing), dict(
        late_start=leading, early_end=trailing, disjoint=disjoint
    )


def _cell(cases, layout, view, column, receipts, geometry, failed):
    # _sets calls WLA6's _observation for each position, including absences.
    cuts, flags, proposals = route._sets(cases, layout, view, column, receipts)
    for k in ("strict", "qualified", "target_eligible"):
        require(not flags.pop(k), "vn99p_unlabeled")
    spans, edges = geometry
    cuts.update(spans)
    flags.update(edges)
    flags["failed"] = failed
    flags["unpublished"] = flags["missing"] - failed
    flags["rival_read"] = flags["reference_rival"] & flags["read"]
    flags["accepted_named_proposal_rival"] = (
        flags["accepted_named_proposal"] & flags["rival_to_nexa"]
    )
    flags["named_values_full"] = flags["named_values"] & cuts["full"]
    required = set()
    for i in flags["accepted"] & flags["named"]:
        text, _ = column[layout[i][view]["key"]]
        if receipts[route.router.key(text)]["requires_veto"]:
            required.add(i)
    for k in ("named_intent", "named_values"):
        flags[k + "_requires_veto"] = flags[k] & required
        flags[k + "_no_veto"] = flags[k] - required
    present = cuts["all"] - flags["missing"]
    require(
        failed <= flags["missing"]
        and cuts["full"].isdisjoint(cuts["partial"])
        and cuts["full"] | cuts["partial"] == present
        and flags["veto_required"] == flags["accepted_named_proposal"] & required,
        "vn99p_partition",
    )
    reads = {i: column[row[view]["key"]] for i, row in enumerate(layout) if row[view]}
    return cuts, flags, proposals, reads


def _counts(groups, cell):
    cuts, flags, _, _ = cell
    result = {}
    for name, ids in groups.items():
        result[name] = {}
        for scope, mask in cuts.items():
            selected = ids & mask
            fields = flags if scope == "all" else _REDUCED
            result[name][scope] = dict(
                n=len(selected), **{k: len(selected & flags[k]) for k in fields}
            )
    return result


def _changes(groups, before, after):
    _, a, first, left = before
    _, b, second, right = after
    present = left.keys() & right.keys()
    text = {i for i in present if left[i][0] != right[i][0]}
    eos = {i for i in present if left[i][1] != right[i][1]}
    common = first.keys() & second.keys()
    changed = {i for i in common if not route.typed.same(first[i], second[i])}
    lost = {k: a[k] - b[k] for k in _CHANGES}
    gained = {k: b[k] - a[k] for k in _CHANGES}
    return {
        group: dict(
            n=len(ids),
            both_present=len(ids & present),
            changed_text=len(ids & text),
            changed_eos=len(ids & eos),
            both_read=len(ids & a["read"] & b["read"]),
            both_named_proposal=len(ids & common),
            changed_named_proposal=len(ids & changed),
            lost={k: len(ids & lost[k]) for k in _CHANGES},
            gained={k: len(ids & gained[k]) for k in _CHANGES},
        )
        for group, ids in groups.items()
    }


def _panel(groups, cells):
    return dict(
        by_view={v: {a: _counts(groups, cells[v, a]) for a in ARMS} for v in VIEWS},
        by_model_change={
            v: {
                "base_to_" + a: _changes(groups, cells[v, "base"], cells[v, a])
                for a in ARMS[1:]
            }
            for v in VIEWS
        },
        by_view_change={
            a: {
                "native_to_" + v: _changes(groups, cells["native", a], cells[v, a])
                for v in VIEWS[1:]
            }
            for a in ARMS
        },
    )


def report(slots, layout, overlap, keys, passes, outcomes) -> dict:
    """Use VN99-I inputs, both decoded orders and inspect's complete receipt map."""
    try:
        words._bind(slots, layout, keys)
        texts = route._texts(keys, passes)
        require(
            type(outcomes) is dict and texts.keys() == outcomes.keys(), "vn99p_coverage"
        )
        receipts = {k: route._receipt(k, row) for k, row in outcomes.items()}
        cases = [case for case, _, _ in slots]
        eligibility = _eligibility(cases)
        refs = [measure.words(c["text"]) for c in cases]
        clean, failed, _ = words._overlap(layout, refs, overlap)
        groups = words._groups(slots, layout, refs, clean, failed)
        geometry = {v: _coverage(slots, layout, v) for v in VIEWS}
        orders = {}
        for order in ORDERS:
            cells = orders[order] = {}
            for arm in ARMS:
                column = dict(zip(keys, passes[order][arm], strict=True))
                for view in VIEWS:
                    cells[view, arm] = _cell(
                        cases, layout, view, column, receipts, geometry[view], failed
                    )
        drift = {a: words._drift(passes, a) for a in ARMS}
        result = dict(
            schema="nexa-synthetic-vn99-proposals-v1",
            synthetic_only=True,
            independent_validation=False,
            repeats_are_independent=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            slots=len(slots),
            signals=len(keys),
            failed=len(failed),
            eligibility=eligibility,
            cohorts={k: len(ids) for k, ids in groups.items()},
            between_orders=drift,
            repeats_match=not any(d["changed"] for d in drift.values()),
            by_order_change={
                v: {
                    a: _changes(
                        groups, orders["forward"][v, a], orders["reverse"][v, a]
                    )
                    for a in ARMS
                }
                for v in VIEWS
            },
            **{order: _panel(groups, cells) for order, cells in orders.items()},
        )
        require(len(encode(result)) < 4 << 20, "vn99p_limit")
        return result
    except BAD:
        raise Invalid("vn99p_inputs") from None
