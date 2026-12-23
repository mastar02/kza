"""HP1050. Diagnostic comparison of fixed FT64/WE4 inputs through FT63.

The grid is descriptive. The candidate is always review_hp100 on both
readers, even when another cell scores higher. Rows are never independent
replicates of a second pass. The ASR timer does not include capture or TTS.
"""

from itertools import product

import delivery_signal_effects as effects
from experiment import Invalid, require
from hybrid_run import encode
import measure
import paired_verifier_bank as bank
import paired_verifier_evidence as evidence
import paired_verifier_run as replay
from paired_verifier_source import ORDERS, VIEWS
from third_vote_report import words
from voice_design_capture import BAD

BASE = "native"
CANDIDATE = "review_hp100"
WAITS = (0, 300, 800)
RISKS = (
    "accidental",
    "duplicate",
    "false_confirmation",
    "effect_partial",
    "unsafe_tail",
    "contradiction",
    "risky",
)
SIGNALS = (
    *RISKS,
    "admitted",
    "effect",
    "success",
    "exposure",
    "attempted",
    "bad_gate",
    "confirmed",
    "effect_confirmed",
    "posted",
    "changed",
    "coverage",
    "missing_read",
    "reply",
    "missing_receipt",
    "wrong_operation",
    "wrong_destination",
    "failed",
)
COUNTS = ("gold_words", "primary_edits", "secondary_edits")


def lexical(reference, text, shadow):
    """Use folded NLU tokens. Do not conflate 40% with the spoken words."""
    gold, x, y = map(words, (reference, text, shadow))
    require(bool(gold), "hp1050_reference")
    valid = bool(x and y)
    agree = valid and x == y
    named = agree and "nexa" in x
    return dict(
        gold_words=len(gold),
        primary_edits=measure.edits(gold, x),
        secondary_edits=measure.edits(gold, y),
        primary_exact=x == gold,
        secondary_exact=y == gold,
        primary_name="nexa" in x,
        secondary_name="nexa" in y,
        primary_empty=not x,
        secondary_empty=not y,
        empty=not valid,
        agree=agree,
        disagree=valid and x != y,
        named=named,
        initial_name=agree and x[0] == "nexa",
        named_wrong=named and x != gold,
        both_correct=agree and x == gold,
        wrong=agree and x != gold,
    )


def _check(rows, answers, columns):
    keys = tuple(r["case"]["id"] for r in rows)
    require(not any(replay.drift(rows, answers).values()), "hp1050_receipts")
    require(set(columns) == set(product(ORDERS, VIEWS, VIEWS)), "hp1050_grid")
    for column in columns.values():
        require(
            tuple(column) == keys
            and all(
                type(v) is dict
                and set(v) == set(SIGNALS)
                and all(type(flag) is bool for flag in v.values())
                for v in column.values()
            ),
            "hp1050_fields",
        )
    for a, b in product(VIEWS, repeat=2):
        require(
            columns["forward", a, b] == columns["reverse", a, b], "hp1050_effect_drift"
        )


def _groups(rows):
    groups = {
        "all": [],
        "requests": [],
        "controls": [],
        "f02": [],
        "f04": [],
        "quiet": [],
        "unknown": [],
    }
    for split in ("tune", "guard", "holdout"):
        for kind in ("requests", "controls"):
            groups[f"{split}_{kind}"] = []
    for r in rows:
        c = r["case"]
        kind = "requests" if c["request"] else "controls"
        require(
            type(c["request"]) is bool
            and r["item"]["command_tail"] in {"quiet", "unknown"}
            and c["split"] in ("tune", "guard", "holdout"),
            "hp1050_groups",
        )
        for key in ("all", kind, c["split"] + "_" + kind, r["item"]["command_tail"]):
            groups[key].append(c["id"])
        if c["request"] and c["goal"] in ("f02", "f04"):
            groups[c["goal"]].append(c["id"])
    return groups


def _arm(rows, answers, columns, a, b):
    out, delays = {}, {}
    for r in rows:
        c = r["case"]
        key = c["id"]
        primary = r["primary"]["forward"][a]["text"]
        job = bank._id(r, VIEWS.index(b))
        secondary = answers["forward"][job][0]
        out[key] = (
            lexical(c["text"], primary, secondary) | columns["forward", a, b][key]
        )
        delays[key] = {o: answers[o][job][1] for o in ORDERS}
    return out, delays


def _counts(keys, arm):
    totals = {k: sum(arm[t][k] for t in keys) for k in next(iter(arm.values()))}
    for engine in ("primary", "secondary"):
        totals[engine + "_wer_pct"] = (
            round(100 * totals[engine + "_edits"] / totals["gold_words"], 3)
            if keys
            else None
        )
    return totals


def _timing(keys, arm, delays, order):
    ms = [delays[k][order] for k in keys]
    times = measure.percentiles(ms)
    times["max"] = max(ms, default=None)
    for wait in WAITS:
        # Strict exclusive deadline. No substitution for expired verifications.
        on_time = [k for k in keys if delays[k][order] < 1800 - wait]
        times[f"q{wait}"] = len(on_time)
        times[f"success_q{wait}"] = sum(arm[k]["success"] for k in on_time)
    return times


def _cell(keys, before, after, delays):
    def added(first, last):
        return {
            field: sum(last[k][field] and not first[k][field] for k in keys)
            for field in next(iter(first.values()))
            if field not in COUNTS
        }

    return dict(
        n=len(keys),
        before=_counts(keys, before),
        after=_counts(keys, after),
        gain=added(before, after),
        loss=added(after, before),
        timing={o: _timing(keys, after, delays, o) for o in ORDERS},
    )


def _report(rows, answers, columns):
    _check(rows, answers, columns)
    groups = _groups(rows)
    before, base_delays = _arm(rows, answers, columns, BASE, BASE)
    cells = {}
    for a, b in product(VIEWS, repeat=2):
        after, delays = _arm(rows, answers, columns, a, b)
        cells[a + "+" + b] = {
            label: _cell(keys, before, after, delays) for label, keys in groups.items()
        }
    pair = CANDIDATE + "+" + CANDIDATE
    after, delays = _arm(rows, answers, columns, CANDIDATE, CANDIDATE)
    gains = [
        k
        for k in groups["requests"]
        if after[k]["success"] and not before[k]["success"]
    ]
    late = sum(any(delays[k][o] >= 1500 for o in ORDERS) for k in gains)

    # Compare like with like. A missed deadline in the opposite baseline
    # must not cancel a new loss, and each case counts at most once.
    def lost(order, wait):
        return {
            k
            for k in groups["requests"]
            if before[k]["success"]
            and after[k]["success"]
            and base_delays[k][order] < 1800 - wait <= delays[k][order]
        }

    misses = {o: {f"q{w}": lost(o, w) for w in WAITS} for o in ORDERS}
    lost_deadlines = {
        f"q{w}": len(set().union(*(misses[o][f"q{w}"] for o in ORDERS))) for w in WAITS
    }
    lost_by_order = {
        o: {q: len(keys) for q, keys in by_wait.items()}
        for o, by_wait in misses.items()
    }
    result = cells[pair]
    all_rows = result["all"]
    reasons = dict(
        lost_success=all_rows["loss"]["success"],
        new_named_error=all_rows["gain"]["named_wrong"],
        new_exposure=all_rows["gain"]["exposure"],
        control_admitted=result["controls"]["after"]["admitted"],
        **{f: all_rows["after"][f] for f in RISKS},
        few_gains=len(gains) < 3,
        missing_off=not result["f02"]["gain"]["success"],
        late_gain=late,
        lost_deadline=bool(lost_deadlines["q0"] or lost_deadlines["q300"]),
    )
    return dict(
        schema="nexa-hp1050-v3",
        synthetic_only=True,
        production_authorized=False,
        candidate=pair,
        n=len(rows),
        gains=len(gains),
        late_gains=late,
        lost_deadlines=lost_deadlines,
        lost_by_order=lost_by_order,
        veto=[k for k, v in reasons.items() if v],
        cells=cells,
    )


def _project(rows, answers, columns, *, source):
    """Internal projection. The public entry point authenticates its inputs."""
    try:
        require(encode(bank._decode(source)) == encode(rows), "hp1050_origin")
        require(bank.src._census(rows), "hp1050_census")
        data = {}
        for arm, col in columns.items():
            require(
                type(col) is effects._Column and list(col.rows) == list(col.bits),
                "hp1050_column",
            )
            data[arm] = {}
            for k, row in col.rows.items():
                bits = col.bits[k]
                require(
                    all(type(v) in (int, bool) for v in row.values())
                    and all(type(v) is bool for v in bits.values()),
                    "hp1050_values",
                )
                require(
                    all(row[f] is bits[f] for f in row.keys() & bits.keys()),
                    "hp1050_collision",
                )
                joined = row | bits
                data[arm][k] = {f: joined[f] for f in SIGNALS}
        for a, b in product(VIEWS, repeat=2):
            require(
                encode(columns["forward", a, b]) == encode(columns["reverse", a, b]),
                "hp1050_effect_drift",
            )
        return _report(rows, answers, data)
    except BAD:
        raise Invalid("hp1050_shape") from None


def report(root, binary):
    """Score only HP1043's pinned synthetic campaign, never caller-supplied projections."""
    source, rows, answers, columns, provenance = evidence.reopen(root, binary, __file__)
    return _project(rows, answers, columns, source=source) | {"evidence": provenance}
