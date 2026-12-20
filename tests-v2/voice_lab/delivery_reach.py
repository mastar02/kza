"""FT73-T. Phonetic masks crossed with typed first-pause proposals on BA1.

The caller authenticates the PCM, phonetic passes, acoustic clocks, tails
and router receipts. Masks have already intersected both phonetic orders.
No reference label participates in selecting a mask, reader, crop or tail.
Only the first pause interval and its own original tail can contribute.

The two ASR orders are repeated measurements of each wave. Within an order
each member of a pair must independently expose the same specific typed
reading (including destination) with an accepted initial name. The seven
FT58-P indicators are shown raw, even on partial spans. Only credited_goal
and credited_qualified count repeated, type-stable hits covering the entire
reference span. Risks take the union, including partials. A missing marker
in a pair means a common marker was lost by both readers in that order.
These are synthetic comparisons, never permissions, actions or proof that a
particular spoken word was cut.
"""

from itertools import combinations

import delivery_reads
from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_overlay as overlay
import transfer_projection as pro
import transfer_proposals as typed
import transfer_score as score
import transfer_timing as timing
import transfer_veto as veto
from voice_design_capture import BAD

MASKS = ("single", "default", "long", "all")
RISKS = (
    "veto_still_required",
    "light_change",
    "light_change_uncredited_or_control",
    "light_change_lost_marker",
)
METRICS = ("exposed", "exposed_goal", "exposed_qualified", *RISKS)
_STATES = ("quiet", "continued", "unknown")


def _groups(rows, baseline):
    sets = overlay._sets(rows, baseline)
    names = (
        "request",
        "missed",
        "off_literal",
        "desk_off_literal",
        "control",
        "withdrawal",
        "prefix",
    )
    # BA1's function_journey._DIRECTED calls explicit negatives "prohibition"
    # in tune, guard and holdout. "withdrawal" is a separate retraction.
    kept = {i for i, c in enumerate(rows) if c["split"] == "holdout"}
    return dict(
        all=set(range(len(rows))),
        **{name: sets[name] for name in names},
        reference_missed=sets["reference"] & sets["missed"],
        off_missed=sets["off_literal"] & sets["missed"],
        prohibition={i for i, c in enumerate(rows) if c["control"] == "prohibition"},
        holdout=kept,
        holdout_request=kept & sets["request"],
        holdout_control=kept & sets["control"],
    )


def _state(tail, available):
    # Only check conditions observable without the caller's VAD/RMS frames.
    require(
        type(tail.available) is int
        and tail.available == available
        and type(tail.original) is veto.Verdict,
        "ft73t_tail",
    )
    state, ticks, reason = tail.original
    require(
        type(state) is type(reason) is str
        and type(ticks) is int
        and 0 <= ticks <= available
        and (
            (state == "continued" and ticks > 0 and reason == "adjacent")
            or (state == "quiet" and ticks == veto.TAIL and reason == "quiet")
            or (
                state == "unknown"
                and ticks == available
                and (
                    reason == "eof"
                    if available < veto.TAIL
                    else reason in ("digital_blank", "final_voice")
                )
            )
        ),
        "ft73t_verdict",
    )
    return state


def _bind(case, parts, event, tail):
    require(
        (event is None if not parts else type(event) is timing.Evidence)
        and (type(tail) is veto.Tail if parts and parts[0]["closed"] else tail is None),
        "ft73t_binding",
    )
    span = overlay._span(case, parts, event, tail, None)
    if not parts:
        return "absent", False, False
    first = parts[0]
    lead, quiet, keep = timing.PRESETS["pause"]
    lo, hi, n = (x // timing.F for x in (first["start"], first["end"], case["samples"]))
    require(
        type(event.onset) is type(event.open_at) is type(event.until) is int
        and lo == max(0, event.onset - lead)
        and lo <= event.onset < hi
        and event.onset + 2 <= event.open_at <= event.onset + 3
        and event.open_at <= hi - (keep if first["closed"] else 0)
        and event.until == min(hi, event.onset + timing.WINDOW)
        and all(
            x is None or (type(x) is int and lo <= x < hi)
            for x in (event.primary, event.bank, event.probe)
        ),
        "ft73t_clock",
    )
    cap = lo + timing.voice._LIMIT
    if not first["closed"]:
        require(hi == min(n, cap), "ft73t_open")
        return "open", False, False
    close = event.closed_at
    require(close == hi + quiet - keep and close <= min(n, cap), "ft73t_close")
    state = _state(tail, min(veto.TAIL, n - close))
    return state, len(parts) == 1 and event.onset >= lead, span["covers"]


def _inventory(cases, baseline, flags, views, clock, tails, readings, outcomes):
    rows = score._cases(cases)
    require(
        type(baseline) is type(flags) is type(readings) is dict
        and list(cases) == list(baseline) == list(flags)
        and sha(encode(baseline)) == delivery_reads.BASELINE
        and readings.keys() == set(pro.NAMES)
        and all(
            type(grid) is dict
            and grid.keys() == timing.PRESETS.keys()
            and all(
                type(col) is list and len(col) == len(rows) for col in grid.values()
            )
            for grid in (views, clock, tails)
        ),
        "ft73t_population",
    )
    for col in views.values():
        score._validate(rows, col, readings["turbo"][0])
    votes = pro._views(rows, views, readings, outcomes)["pause"]
    # FT57-B deduplicates at first appearance, by wave then short/pause.
    # transfer_reads.load restores that order in the reverse pass too.
    order = list(
        dict.fromkeys(
            p["key"]
            for i in range(len(rows))
            for name in timing.PRESETS
            for p in views[name][i]
        )
    )
    require(
        all(list(col) == order for pair in readings.values() for col in pair),
        "ft73t_order",
    )
    selected = {m: set() for m in MASKS}
    states = {s: set() for s in ("absent", "open", *_STATES)}
    complete = set()
    for i, case in enumerate(rows):
        # The first trigger is shared by both profiles even when one
        # splits later. Never substitute a short read or its tail.
        short, pause = clock["short"][i], clock["pause"][i]
        require(
            bool(views["short"][i]) == (short is not None) == (pause is not None)
            and (
                short is None
                or (
                    type(short) is timing.Evidence
                    and (short.onset, short.open_at) == (pause.onset, pause.open_at)
                )
            ),
            "ft73t_trigger",
        )
        state, single, covers = _bind(case, views["pause"][i], pause, tails["pause"][i])
        states[state].add(i)
        if covers:
            complete.add(i)
        f = flags[case["id"]]
        require(
            type(f) is dict
            and f.keys() == set(MASKS)
            and all(type(x) is bool for x in f.values())
            and f["single"] is single
            and f["single"] >= f["default"] >= f["long"] >= f["all"],
            "ft73t_flags",
        )
        for name in MASKS:
            if f[name]:
                selected[name].add(i)
    return rows, votes, selected, states, complete


def _observe(rows, events, votes, names, indices):
    hits = {metric: (set(), set()) for metric in METRICS}
    changed = set()
    for i in indices:
        exposed = []
        for order in range(2):
            members = [votes[name][order][i] for name in names]
            facts = pro._observe(rows[i], events[i], members)
            for metric, pair in hits.items():
                if facts.get(metric):
                    pair[order].add(i)
            if facts.get("exposed"):
                exposed.append(members[0].row)
        # Different proposals may have the same indicator values, e.g.
        # explicit versus implicit room, both qualified but not identical.
        if len(exposed) == 2 and not typed.same(*exposed):
            changed.add(i)
    return hits, changed


def _counts(indices, forward, reverse):
    a, b = indices & forward, indices & reverse
    return dict(
        forward=len(a),
        reverse=len(b),
        both=len(a & b),
        either=len(a | b),
        disagree=len(a ^ b),
    )


def _cell(indices, complete, hits, changed):
    partial = indices - complete
    stable = complete - changed

    def credit(metric):
        a, b = hits[metric]
        return stable & a & b

    qualified = credit("exposed_qualified")
    risks = {m: indices & (hits[m][0] | hits[m][1]) for m in RISKS}
    return dict(
        **{
            m: dict(complete=_counts(complete, *pair), partial=_counts(partial, *pair))
            for m, pair in hits.items()
        },
        typed_disagreement=len(indices & changed),
        credited_goal=len(credit("exposed_goal")),
        credited_qualified=len(qualified),
        risks=dict(
            **{m: len(ids) for m, ids in risks.items()},
            partial_light_change=len(partial & risks["light_change"]),
            light_change_without_credit=len(risks["light_change"] - qualified),
        ),
    )


def _group(group, selected, states, complete, observed):
    def summary(indices):
        covered = indices & complete
        return dict(
            n=len(indices),
            complete=len(covered),
            partial=len(indices - covered),
            tails={name: len(indices & states[name]) for name in _STATES},
            readers={
                name: _cell(indices, covered, *data) for name, data in observed.items()
            },
        )

    masks = {}
    for name, ids in selected.items():
        passes = ids & group
        masks[name] = dict(
            masked=summary(passes), quiet=summary(passes & states["quiet"])
        )
    absent, opened = len(group & states["absent"]), len(group & states["open"])
    return dict(
        n=len(group),
        absent=absent,
        open=opened,
        closed=len(group) - absent - opened,
        tails={name: len(group & states[name]) for name in _STATES},
        masks=masks,
    )


def report(cases, baseline, flags, views, clock, tails, readings, outcomes):
    """Cross each mask with six readers and fifteen pairs, without choosing one."""
    try:
        rows, votes, selected, states, complete = _inventory(
            cases, baseline, flags, views, clock, tails, readings, outcomes
        )
        observed = {
            "+".join(names): _observe(
                rows, clock["pause"], votes, names, selected["single"]
            )
            for n in (1, 2)
            for names in combinations(sorted(votes), n)
        }
        result = dict(
            schema="nexa-synthetic-ft73t-v1",
            synthetic_only=True,
            independent_validation=False,
            repeats_are_independent=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            unit="one_wave",
            profile="pause",
            groups={
                name: _group(group, selected, states, complete, observed)
                for name, group in _groups(rows, baseline).items()
            },
        )
        require(len(encode(result)) < 6 << 20, "ft73t_size")
        return result
    except BAD:
        raise Invalid("ft73t_inputs") from None
