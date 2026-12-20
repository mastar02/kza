"""FT69-T. Compare Turbo phase margins on the same synthetic FJ2 deliveries.

All lexical rates and paired changes use delivered cases, including empty
reads. The original FJ2 reading and simulated history stay separate. A gain
means the named indicator became true, including for undesirable indicators.
A pair always contains one Turbo view and Parakeet on the same case and pass.
Order contrasts run from forward to reverse. Repeated changes require the
same transition on the same case in both directions.

The virtual closed interval projects an interpretation only. A raw typed
match may coexist with a missing word, a past tense or a veto requirement.
The stricter count needs a complete formula and the exact normalized script
from every reader. Neither count represents consent, admission or an effect.
"""

from types import SimpleNamespace
from typing import NamedTuple

import addressed_words
import delivery_echo_tables as echo
import delivery_signal_words as lexical
import delivery_signals as signals
from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_projection as projection
import transfer_router as router
import transfer_score
from transfer_window import risk_prefix
from voice_design_capture import BAD

_TURBO = ("native", "left5", "left160", "left165")
NAMES = (*_TURBO, "parakeet")
_DIRECTIONS = ("forward", "reverse")
_EDGES = (("native", "left5"), ("left160", "left165"), ("native", "left165"))
_WORD_FLAGS = (
    *lexical._FLAGS,
    "initial_nexa",
    "wrong_object",
    "omitted_noun",
    "omitted_room",
    "verb_payment",
    "apaga_to_paga",
    "paga_to_apaga",
    "wrong_formula_goal",
)
# _observe only tests presence of this field. No observed time or tail is supplied.
_VIRTUAL = SimpleNamespace(closed_at=True)


class _Words(NamedTuple):
    scores: dict
    wire: dict


def _validate(delivered, reads, outcomes):
    require(type(reads) is dict and tuple(reads) == _DIRECTIONS, "ft69t_orders")
    texts = {}
    for grid in reads.values():
        require(type(grid) is dict and list(grid) == delivered, "ft69t_grid")
        for row in grid.values():
            require(type(row) is dict and row.keys() == set(NAMES), "ft69t_views")
            for text in row.values():
                require(
                    texts.setdefault(router.key(text), text) == text, "ft69t_collision"
                )
    require(
        type(outcomes) is dict and outcomes.keys() == texts.keys(), "ft69t_coverage"
    )
    for key, row in outcomes.items():
        require(
            type(row) is dict and router._receipt(encode(row), key) == row,
            "ft69t_receipt",
        )


def _words(cases, formulas, texts):
    scores, wire = {}, {}
    for k, text in texts.items():
        scores[k], tokens = lexical._score(cases[k], text, formulas)
        wire[k] = (text, tokens)
    return _Words(scores, wire)


def _vote(case, text, outcomes):
    key = router.key(text)
    column = {key: dict(text=text, status="ok" if text.strip() else "empty")}
    return projection._read(case, [dict(key=key, closed=True)], column, outcomes)


def _project(case, votes, scores):
    raw = projection._observe(case, _VIRTUAL, votes)
    valid = [v for v in votes if isinstance(v, projection.Read)]
    present = raw.get("delivered", False)
    any_loss = any(s["lost_either"] or s["lost_negation"] for s in scores)
    typed = raw.get("exposed", False)
    goal = raw.get("exposed_goal", False)
    exact_goal = (
        goal and not any_loss and all(s["exact"] and s["formula_goal"] for s in scores)
    )
    device = raw.get("light_change", False)
    result = dict(
        nonempty=present,
        empty=raw.get("empty", False),
        any_proposal=raw["any_proposed"],
        named_proposal=raw.get("named_proposed", False),
        named=raw.get("named", False),
        router_accepted=raw.get("accepted", False),
        veto_required=any(v.row["requires_veto"] for v in valid),
        typed_veto_required=raw.get("veto_still_required", False),
        specific=raw.get("same_specific", False),
        named_typed=typed,
        typed_goal_raw=goal,
        typed_qualified_raw=raw.get("exposed_qualified", False),
        exact_formula_goal=exact_goal,
        typed_proposal=raw.get("exposed_proposal", False),
        typed_device_proposal=device,
        unmatched_device_proposal=raw.get("light_change_uncredited_or_control", False),
        marker_lost_any=any_loss,
        device_with_lost_marker=device and any_loss,
    )
    if len(votes) == 2:
        same = present and valid[0].row["key"] == valid[1].row["key"]
        result.update(
            partial=raw.get("partial_read", False),
            marker_lost_common=raw.get("marker_missing", False),
            byte_equal=same,
            byte_named_typed=same and typed,
            byte_goal_raw=raw.get("byte_goal", False),
            byte_qualified_raw=raw.get("byte_qualified", False),
            byte_exact_formula_goal=same and exact_goal,
            byte_device_proposal=raw.get("byte_light_change", False),
        )
    return result


def _columns(cases, formulas, grid, outcomes):
    words = {
        name: _words(cases, formulas, {k: row[name] for k, row in grid.items()})
        for name in NAMES
    }
    solo, pair = {n: {} for n in NAMES}, {n: {} for n in _TURBO}
    for k, row in grid.items():
        case = cases[k]
        votes = {name: _vote(case, row[name], outcomes) for name in NAMES}
        for name in NAMES:
            score = words[name].scores[k]
            solo[name][k] = _project(case, [votes[name]], [score])
            if name in pair:
                pair[name][k] = _project(
                    case,
                    [votes[name], votes["parakeet"]],
                    [score, words["parakeet"].scores[k]],
                )
    return dict(words=words, solo=solo, pair=pair)


def _sum(rows, keys):
    return {f: sum(rows[k][f] for k in keys) for f in next(iter(rows.values()))}


def _change(a, b, keys, flags=None):
    fields = next(iter(a.values())) if flags is None else flags
    gained, lost = dict.fromkeys(fields, 0), dict.fromkeys(fields, 0)
    for k in keys:
        for field in fields:
            if a[k][field] != b[k][field]:
                (gained if b[k][field] else lost)[field] += 1
    return dict(n=len(keys), gained=gained, lost=lost)


def _lexical_change(a, b, keys):
    result = _change(a.scores, b.scores, keys, _WORD_FLAGS)
    deltas = [b.scores[k]["word_errors"] - a.scores[k]["word_errors"] for k in keys]
    return dict(
        **result,
        text_changed=sum(a.wire[k][0] != b.wire[k][0] for k in keys),
        words_changed=sum(a.wire[k][1] != b.wire[k][1] for k in keys),
        fewer_errors=sum(d < 0 for d in deltas),
        equal_errors=deltas.count(0),
        more_errors=sum(d > 0 for d in deltas),
    )


def _arm(columns, original, keys):
    words = columns["words"]
    return dict(
        words={n: addressed_words._summed(x.scores, keys) for n, x in words.items()},
        solo={n: _sum(x, keys) for n, x in columns["solo"].items()},
        pair={n: _sum(x, keys) for n, x in columns["pair"].items()},
        history_to_native=_lexical_change(original, words["native"], keys),
        contrasts={
            f"{a}_to_{b}": dict(
                words=_lexical_change(words[a], words[b], keys),
                solo=_change(columns["solo"][a], columns["solo"][b], keys),
                pair=_change(columns["pair"][a], columns["pair"][b], keys),
            )
            for a, b in _EDGES
        },
    )


def _repeat(a, b, keys, left, right):
    # Equal totals in the two passes can hide disjoint sets of gains.
    def transition(arm, kind, flag):
        before, after = arm[kind][left], arm[kind][right]
        if kind == "words":
            before, after = before.scores, after.scores
        return {k: after[k][flag] - before[k][flag] for k in keys}

    def joint(x, y):
        return dict(
            gained=sum(x[k] == y[k] == 1 for k in keys),
            lost=sum(x[k] == y[k] == -1 for k in keys),
            discordant=sum(x[k] != y[k] for k in keys),
            reversed=sum(abs(x[k] - y[k]) == 2 for k in keys),
        )

    device = (
        "named_typed",
        "typed_goal_raw",
        "exact_formula_goal",
        "unmatched_device_proposal",
        "device_with_lost_marker",
    )
    result = {}
    for kind, flags in (
        (
            "words",
            (
                "exact",
                "verb_exact",
                "literal_intent",
                "lost_negation",
                "control_as_switch",
            ),
        ),
        ("solo", device),
        ("pair", (*device, "byte_equal", "byte_exact_formula_goal")),
    ):
        result[kind] = {
            flag: joint(transition(a, kind, flag), transition(b, kind, flag))
            for flag in flags
        }
    return result


def _group(ids, delivered, bits, original, columns):
    keys = ids & delivered
    a, b = columns["forward"], columns["reverse"]
    return dict(
        scheduled=len(ids),
        delivered=len(keys),
        absent=len(ids) - len(keys),
        history=dict(
            detected=sum(bits[k]["detected"] for k in ids),
            simulated_success=sum(bits[k]["success"] for k in ids),
            words=addressed_words._summed(original.scores, keys),
        ),
        forward=_arm(a, original, keys),
        reverse=_arm(b, original, keys),
        order=dict(
            repeated={
                f"{left}_to_{right}": _repeat(a, b, keys, left, right)
                for left, right in _EDGES
            },
            words={
                n: _lexical_change(a["words"][n], b["words"][n], keys) for n in NAMES
            },
            solo={n: _change(a["solo"][n], b["solo"][n], keys) for n in NAMES},
            pair={n: _change(a["pair"][n], b["pair"][n], keys) for n in _TURBO},
        ),
    )


def report(cases, ledger, baseline, items, reads, outcomes) -> dict:
    """Consume the FT64 inventory, both grids in BA1 order and FT58-I2 receipts."""
    try:
        bits, delivered = echo._inventory(cases, ledger, baseline, items)
        require(sha(encode(list(items.items()))) == signals.ITEMS, "ft69t_items")
        _validate(delivered, reads, outcomes)
        formulas = transfer_score._formulas(cases.values())
        original = _words(
            cases, formulas, {k: items[k]["reads"][0]["text"] for k in delivered}
        )
        columns = {
            side: _columns(cases, formulas, grid, outcomes)
            for side, grid in reads.items()
        }
        groups = lexical._groups(cases, ledger, delivered)
        seen = set(delivered)
        groups["prefix"] = {k for k, c in cases.items() if risk_prefix(c)}
        groups["unnamed_control"] = groups["control"] - groups["named_control"]
        groups["heard_not_resolved"] = {
            k for k in seen & groups["request"] if not bits[k]["success"]
        }
        for kind in (1, 5):
            name = f"kind{kind}"
            group = groups[name] = {k for k in delivered if ledger[k]["kind"] == kind}
            for g in ("request", "control", "off_literal", "f02_variant"):
                groups[f"{g}_{name}"] = groups[g] & group
        return dict(
            schema="nexa-synthetic-ft69t-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            waves=len(cases),
            delivered=len(delivered),
            absent=len(cases) - len(delivered),
            groups={
                n: _group(ids, seen, bits, original, columns)
                for n, ids in groups.items()
            },
        )
    except BAD:
        raise Invalid("ft69t_inputs") from None
