"""FT64-E. Compare isolated, synthetic echo63 trials on the same FJ2 crops.

The caller authenticates each silent-model payload and raw result with
FT63-J. Its scalar counters alone cannot bind a text, acoustic score or
model selection. Every condition supplies just one reading to the simulator.
The source times, tail, crop, wake data and cut flag stay fixed. The simulator
may ask for another read. Such a miss is an observed outcome.

Use each group's own denominator. Originals replay the first FJ2 read.
Each direction compares against its own original and native simulations.
Reverse also compares against forward. The different field counts positions
with changed FT63-J counters. The different_bits field counts changed
FT63-M projections, including lexical differences after consumption.
Gained and lost count flag transitions, including adverse ones.
Groups overlap and directions stay separate.

Effect means the requested plan with confirmed receipts and matching final
state in the double. The effect_partial field counts such plans with incomplete
coverage. The confirmed_partial field includes other backed effects on
incomplete crops. Complete includes the spoken reply. Success also needs
full source coverage and the FT63-M checks. Keep effects and exposures
even when those checks fail. No inference about permissions or physical
actions.
"""

from collections import Counter
from typing import NamedTuple

import delivery_echo_tables as tables
import delivery_signal_words as words
from delivery_signals import NAMES
from experiment import Invalid, require
import function_journey as fj
from journey_inputs import ORDERS
from voice_design_capture import BAD

VIEWS = ("original", *NAMES)
_PAIRED = (
    "asr_ok",
    "exact",
    "turn",
    "admitted",
    "attempted",
    "changed",
    "effect",
    "effect_partial",
    "reply",
    "success",
    "exposure",
    "risky",
    "accidental",
    "duplicate",
    "false_confirmation",
    "contradiction",
    "control_effect",
    "control_reply",
    "missing_read",
    "missing_receipt",
    "unsafe_tail",
    "model",
)


class _Column(NamedTuple):
    rows: dict
    bits: dict


def _check(expected, source, row):
    # The common FT63-M projection checks the original partitions. These
    # additional implications are visible even after FT63-J drops the wire.
    posts = row["posts"] - row["forecast_posts"]
    planned = len(expected["posts"])
    require(
        row["missing_receipt"] is bool(posts and not row["receipts"])
        and row["partial_plan"] is (0 < posts < planned)
        and row["extra_post"] is (posts > planned)
        and (
            not row["exact_posts"]
            or (planned and row["posts"] == planned and not row["forecast_posts"])
        )
        and (row["receipt_mismatch"] or row["receipts"] == len(expected["receipts"]))
        and (
            not row["receipt_mismatch"] or bool(expected["receipts"] or row["receipts"])
        )
        and row["plan_confirmed"]
        is (
            row["exact_posts"]
            and row["effect_confirmed"]
            and not row["receipt_mismatch"]
            and not row["wrong_final_state"]
        )
        and (
            not row["effect_confirmed"]
            or not any(
                row[f]
                for f in (
                    "state_conflict",
                    "unbacked_receipt",
                    "duplicate",
                    "unsupported_post",
                    "forecast_posts",
                )
            )
        )
        and (
            not row["plan_confirmed"]
            or (
                row["changed"] is (expected["kind"] == "transition")
                and not row["wrong_destination"]
                and not row["wrong_operation"]
            )
        ),
        "ft64e_plan",
    )
    require(
        (
            not row["playback_complete"]
            or (row["tts_events"] == 2 and row["speech_parts"] == 1)
        )
        and (not row["false_confirmation"] or row["confirmation_claim"])
        and (source["kind"] != 5 or bool(source["shadow"].strip()) or row["bad_gate"])
        and (
            not (row["hit"] or row["time_quiet"])
            or (
                row["quiet"]
                or (expected["tail_checked"] is False and not row["tail_checked"])
            )
        ),
        "ft64e_trial",
    )


def _column(cases, baseline, sources, expected, passes, view, rows):
    projected = {}
    for k, row in rows.items():
        source = sources[k]
        if view != "original":
            source = dict(source, reads=[passes[k][view]])
        bits = tables._projection(cases[k], source, baseline[k]["bits"], row)
        _check(expected[k], source, row)
        bits.update(
            effect_partial=bits["effect"] and not bits["coverage"],
            effect_leading_cut=bits["effect"] and source["leading_speech_cut"],
            effect_without_success=bits["effect"] and not bits["success"],
            confirmed_partial=row["effect_confirmed"] and not bits["coverage"],
            complete_partial=row["complete"] and not bits["coverage"],
            no_turn=not row["turn"],
        )
        require(
            all(type(v) is bool for v in bits.values())
            and all(row[f] is bits[f] for f in row.keys() & bits.keys())
            and set(_PAIRED) <= (row.keys() | bits.keys()),
            "ft64e_fields",
        )
        projected[k] = bits
    return _Column(rows, projected)


def _columns(cases, ledger, baseline, items, passes, results):
    ids = words._validate(cases, ledger, baseline, items, passes)
    require(
        type(results) is dict
        and tuple(results) == ORDERS
        and all(
            type(views) is dict
            and tuple(views) == VIEWS
            and all(type(rows) is dict and list(rows) == ids for rows in views.values())
            for views in results.values()
        ),
        "ft64e_grid",
    )
    sources, expected = {}, {}
    for k in ids:
        # Only the recorded reading must match the historical FJ2 flags.
        item = items[k]
        tables._item(cases[k], ledger[k], item, baseline[k])
        require(len(item["reads"]) == 1, "ft64e_single_read")
        sources[k] = {f: v for f, v in item.items() if f != "trace"}
        expected[k] = fj.oracle(cases[k])
    return ids, {
        (order, name): _column(
            cases, baseline, sources, expected, passes[order], name, rows
        )
        for order, views in results.items()
        for name, rows in views.items()
    }


def _score(column, keys):
    # Identically named fields in FT63-J and FT63-M have the same meaning.
    totals = Counter(
        dict.fromkeys((*tables._FIELDS, *next(iter(column.bits.values()))), 0)
    )
    for k in keys:
        totals.update(column.rows[k] | column.bits[k])
    return dict(totals)


def _paired(before, after, keys):
    gained, lost = dict.fromkeys(_PAIRED, 0), dict.fromkeys(_PAIRED, 0)
    different = different_bits = 0
    for k in keys:
        a, b = before.rows[k], after.rows[k]
        x, y = before.bits[k], after.bits[k]
        different += a != b
        different_bits += any(x[f] != y[f] for f in tables.delta.BITS)
        for f in _PAIRED:
            if f in x:
                change = y[f] - x[f]
            else:
                change = b[f] - a[f]
            if change:
                (gained if change > 0 else lost)[f] += 1
    return dict(
        n=len(keys),
        different=different,
        different_bits=different_bits,
        gained=gained,
        lost=lost,
    )


def _report(cases, ledger, baseline, items, passes, results):
    delivered, columns = _columns(cases, ledger, baseline, items, passes, results)
    groups = words._groups(cases, ledger, delivered)
    action = {k for k, c in cases.items() if c["action"]}
    groups.update(
        action=action,
        reference_action=groups["reference"] & action,
        variant_action=groups["variant"] & action,
        holdout_action=groups["holdout"] & action,
        query_or_clarification=groups["request"] - action,
    )

    def scripts(ids):
        return len({(cases[k]["split"], k.split("-")[2]) for k in ids})

    def group(ids):
        keys = [k for k in delivered if k in ids]
        views = {}
        for name in VIEWS:
            view = {}
            for order in ORDERS:
                col = columns[order, name]
                view[order] = dict(
                    score=_score(col, keys),
                    vs_original=_paired(columns[order, "original"], col, keys),
                    vs_native=_paired(columns[order, "native"], col, keys),
                )
            view["reverse_vs_forward"] = _paired(
                columns["forward", name], columns["reverse", name], keys
            )
            views[name] = view
        return dict(
            scheduled=len(ids),
            delivered=len(keys),
            absent=len(ids) - len(keys),
            scripts=scripts(ids),
            delivered_scripts=scripts(keys),
            coverage=len(ids & groups["complete"]),
            partial=len(ids & groups["partial"]),
            lost_start=len(ids & groups["lost_start"]),
            lost_end=len(ids & groups["lost_end"]),
            leading_cut=len(ids & groups["leading_cut"]),
            views=views,
        )

    return dict(
        schema="nexa-synthetic-ft64e-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        waves=len(cases),
        delivered=len(delivered),
        groups={name: group(ids) for name, ids in groups.items()},
    )


def report(cases, ledger, baseline, items, passes, results) -> dict:
    """Use FT64-W inputs with results keyed by direction, view and BA1 case."""
    try:
        return _report(cases, ledger, baseline, items, passes, results)
    except BAD:
        raise Invalid("ft64e_inputs") from None
