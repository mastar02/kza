"""WT127-S. Paired, inert BA1 replay on the same first FJ2 delivery.

The caller authenticates FT82, the CT2 tapes and each FT63-J wire receipt.
The scalar results cannot independently bind a worker, text or quality value.
Only original retains its historical tail. Every other column uses the FT68
observation for that exact case and traversal. Greedy and *_text keep the
historical scores. *_full supplies the same CT2 text with the worker scores.
The worker result does not establish EOS.

Keep FT82's overlapping groups and per-delivery denominators. The offer of
a first token Nexa absent from the first position of the normalized reference
is a lexical observation, including shifts of a later Nexa to first position,
even if skipped. Its admission counter additionally requires a consumed read
and a control. Neither proves why a turn was admitted. Only credited_effect
and success give credit, never on partial source audio. Compare each position
before counting, intersect credit and union risks across orders. Gained/lost
describe flag transitions, including adverse ones. No live permissions,
physical actions or independent validation are measured.
"""

import delivery_signal_effects as effects
import delivery_signal_words as words
import delivery_tail_words as ft82
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode
from journey_inputs import ORDERS
import measure
import phase_effects as phase
from voice_design_capture import BAD

_TEXT = tuple(a + "_text" for a in ft82.ARMS)
_FULL = tuple(a + "_full" for a in ft82.ARMS)
VIEWS = ("original", "native", *ft82.ARMS, *_TEXT, *_FULL)
_EXTRA = (
    "risky_partial",
    "attempted_partial",
    "control_admitted",
    "new_initial_nexa",
    "control_admitted_with_new_initial_nexa",
    "query_effect",
)


def _binding(data, joined, results):
    require(type(data) is tuple and len(data) == 8, "wt127s_data")
    keys, grid, source, goals, states, old, _, _ = data
    require(type(grid) is tuple and len(grid) == 5, "wt127s_data")
    ids, sources, expected = phase._inventory(*grid[:4])
    require(
        type(keys) is list
        and keys == ids
        and type(source) is type(goals) is dict
        and list(source) == list(goals) == ids
        and source == sources
        and goals == expected
        and encode(source) == encode(sources)
        and encode(goals) == encode(expected),
        "wt127s_origin",
    )
    passes = grid[4]
    require(
        all(
            type(m) is dict and tuple(m) == ORDERS
            for m in (joined, old, states, passes)
        )
        and type(results) is dict
        and results.keys() == {(o, v) for o in ORDERS for v in VIEWS},
        "wt127s_grid",
    )
    # FT68 proofs and echo receipts follow the traversal. Both FT82
    # and CT2 reading grids have already restored canonical case order.
    for o in ORDERS:
        sequence = keys if o == "forward" else keys[::-1]
        require(
            all(
                type(m[o]) is dict and list(m[o]) == keys for m in (joined, old, passes)
            )
            and type(states[o]) is dict
            and list(states[o]) == sequence
            and all(
                type(results[o, v]) is dict and list(results[o, v]) == sequence
                for v in VIEWS
            ),
            "wt127s_order",
        )
        for k in keys:
            state = states[o][k]
            require(
                type(state) is str
                and state in ("quiet", "continued", "unknown")
                and source[k]["command_tail"] in ("unknown", state),
                "wt127s_tail",
            )
            reads, prior, turbo = joined[o][k], old[o][k], passes[o][k]
            require(
                type(reads) is type(prior) is type(turbo) is dict
                and tuple(reads) == VIEWS
                and tuple(prior) == ft82.VIEWS[1:]
                and tuple(turbo) == phase.VIEWS[1:],
                "wt127s_views",
            )
            for read in reads.values():
                words._read(read)
            original = source[k]["reads"][0]
            require(
                encode(reads["original"]) == encode(reads["native"]) == encode(original)
                and encode({v: prior[v] for v in turbo}) == encode(turbo)
                and encode(turbo["native"]) == encode(original),
                "wt127s_native",
            )
            for arm in ft82.ARMS:
                require(
                    encode(reads[arm])
                    == encode(prior[arm])
                    == encode(dict(original, text=reads[arm]["text"])),
                    "wt127s_greedy",
                )
                require(
                    encode(reads[arm + "_text"])
                    == encode(dict(original, text=reads[arm + "_full"]["text"])),
                    "wt127s_text",
                )


def _initial(text):
    return measure.words(text)[:1] == ["nexa"]


def _column(data, joined, rows, order, view):
    keys, (cases, _, baseline, *_), source, goals, states, *_ = data
    current = (
        source
        if view == "original"
        else {
            k: dict(
                source[k], command_tail=states[order][k], reads=[joined[order][k][view]]
            )
            for k in keys
        }
    )
    col = effects._column(
        cases, baseline, current, goals, None, "original", {k: rows[k] for k in keys}
    )
    for k, bits in col.bits.items():
        r = rows[k]
        added = _initial(current[k]["reads"][0]["text"]) and not _initial(
            cases[k]["text"]
        )
        admitted = r["control"] and r["admitted"]
        bits.update(
            credited_effect=bits["effect"]
            and r["hit"]
            and bits["coverage"]
            and not bits["risky"],
            unconfirmed_attempt=bits["attempted"] and not r["confirmed"],
            risky_partial=bits["risky"] and not bits["coverage"],
            attempted_partial=bits["attempted"] and not bits["coverage"],
            control_admitted=admitted,
            new_initial_nexa=added,
            control_admitted_with_new_initial_nexa=admitted
            and added
            and bits["asr_ok"],
            query_effect=r["query_effect"],
        )
    return col


def _across(a, b):
    rows = phase._across(a, b)
    for k, flags in rows.items():
        for f in _EXTRA:
            flags["any_" + f] = a.bits[k][f] or b.bits[k][f]
    return rows


def _paired(a, b, keys):
    paired = phase._paired(a, b, keys)
    extra = phase._changes(a.bits, b.bits, keys, _EXTRA)
    for kind in ("gained", "lost"):
        paired[kind].update(extra[kind])
    return paired


def _refs(view):
    yield "original"
    yield "native"
    arm, _, mode = view.partition("_")
    if mode:
        yield arm
        if mode == "full":
            yield arm + "_text"
        if arm != "base":
            yield "base_" + mode


def _view(columns, across, view, keys):
    cell = {}
    for order in ORDERS:
        col = columns[order, view]
        totals = effects._score(col, keys)
        cell[order] = dict(
            score=totals,
            rates_pct=phase._rates(totals, (*phase._BOTH, *phase._ANY, *_EXTRA)),
        )
        for ref in _refs(view):
            cell[order]["vs_" + ref] = _paired(columns[order, ref], col, keys)
    cell["reverse_vs_forward"] = _paired(
        columns["forward", view], columns["reverse", view], keys
    )
    rows = across[view]
    fields = tuple(next(iter(rows.values())))
    totals = dict(n=len(keys), **{f: sum(rows[k][f] for k in keys) for f in fields})
    pooled = dict(score=totals, rates_pct=phase._rates(totals, fields))
    for ref in _refs(view):
        pooled["vs_" + ref] = phase._changes(across[ref], rows, keys, fields)
    cell["across_orders"] = pooled
    return cell


def _report(data, joined, results):
    _binding(data, joined, results)
    keys, (cases, ledger, *_), source, _, states, *_ = data
    columns = {
        (o, v): _column(data, joined, results[o, v], o, v)
        for o in ORDERS
        for v in VIEWS
    }
    across = {v: _across(columns["forward", v], columns["reverse", v]) for v in VIEWS}
    groups = words._groups(cases, ledger, keys)
    action = {k for k, c in cases.items() if c["action"]}
    query = {k for k, c in cases.items() if fj.oracle(c)["kind"] == "query"}
    groups.update(
        action=action,
        holdout_action=groups["holdout"] & action,
        query_or_clarification=groups["request"] - action,
        query=query,
        clarification=groups["request"] - action - query,
    )

    def group(members):
        ids = [k for k in keys if k in members]
        return dict(
            scheduled=len(members),
            delivered=len(ids),
            absent=len(members) - len(ids),
            coverage=len(members & groups["complete"]),
            partial=len(members & groups["partial"]),
            added_observations={
                o: sum(states[o][k] != source[k]["command_tail"] for k in ids)
                for o in ORDERS
            },
            views={v: _view(columns, across, v, ids) for v in VIEWS},
        )

    return dict(
        schema="nexa-synthetic-wt127s-v1",
        synthetic_only=True,
        scripted=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        greedy_scores_measured=False,
        ct2_eos_measured=False,
        text_only=[*ft82.ARMS, *_TEXT],
        ct2_scores=list(_FULL),
        waves=len(cases),
        delivered=len(keys),
        absent=len(cases) - len(keys),
        groups={g: group(members) for g, members in groups.items()},
    )


def score(data, joined, results):
    """Score a prevalidated FT82 inventory and 22 first-delivery result tapes."""
    try:
        return _report(data, joined, results)
    except BAD:
        raise Invalid("wt127s_inputs") from None
