"""WK334-S. Paired synthetic FT63 outcomes for the fixed WK314 windows.

The caller authenticates both orders, the FJ1 bank, clocks, programmed reads
and raw receipts. A scalar FT63 score cannot identify a text, prove a seal
or detect a lost negation. WK314's separate lexical veto always remains.

Groups overlap. n includes absent positions, closed counts trials. F01..F12
are literal references only. Queries exclude the two clarifications. Counts
are positions, never sums across orders. Unprefixed observations (including
attempts and changes) use either pass. Drift is any unequal FT63 projection.
Stable outcomes require identical scores. Only timely_* credits intact,
on-time new closures. A time-form response never earns a hit. The reference
arm tests the interpreter and is not a recognition result. Nothing here
measures physical actions, grants authority or estimates a live error rate.
"""

from collections import Counter
import re
from typing import get_args

import delivery_echo_tables as ft63
from experiment import Invalid, require
import function_journey as fj
from function_journey_types import Control, Goal
from lost_archive import FIELDS
import lost_grid
from lost_pulses import BANKS

ORDERS = ("forward", "reverse")
ARMS = (
    "base",
    "wla1",
    "wla2",
    "base_wla1",
    "base_wla2",
    "wla1_base",
    "wla2_base",
    "reference",
)
_INCIDENTS = (
    "control_effect query_effect accidental duplicate false_confirmation".split()
)
_CONTRADICTIONS = (
    "state_conflict unbacked_receipt false_confirmation wrong_state_answer".split()
)
_ACCIDENTS = (
    "wrong_destination wrong_operation extra_post duplicate state_conflict unbacked_receipt"
).split()
_OBSERVED = (
    "turn skipped failed admitted denied bad_gate wrong_route model playback_complete "
    "missing_read read_disagreement tail_checked quiet unsafe_tail "
    "attempted posted confirmed effect_confirmed plan_confirmed partial_plan extra_post "
    "missing_receipt unbacked_receipt unsupported_post wrong_destination wrong_operation "
    "wrong_final_state state_conflict contradiction confirmation_claim wrong_state_answer "
    "changed light_changed cosmos_changed brightness_changed rgb_changed climate_changed "
    "climate_confirmed scene_confirmed control_reply time_form time_quiet"
).split() + _INCIDENTS
_CREDITS = ("hit", "complete", "transition", "idempotent")
_PAIRED = (
    "stable_hit stable_complete timely_hit timely_complete timely_transition "
    "admitted attempted changed light_changed second_requested missing_read "
    "read_disagreement wrong_destination wrong_operation incident drift incident_or_drift"
).split() + _INCIDENTS
_OUTCOMES = "timely missing_start missing_end late cancelled no_start no_close".split()
_DIRECTIONAL = "hit complete admitted attempted missing_read read_disagreement".split()


def _mapping(obj, names):
    return (
        type(obj) is dict
        and all(type(k) is str for k in obj)
        and obj.keys() == set(names)
    )


def _window(case, row):
    start, end, clip = row["start"], row["end"], row["clip"]
    if clip is None:
        require(start is end is None, "wk334s_missing")
        return
    require(
        re.fullmatch("[0-9a-f]{64}", clip)
        and type(start) is type(end) is int
        and 0 <= start < end <= case["samples"]
        and end - start <= 112000
        and start % 1280 == end % 1280 == 0,
        "wk334s_interval",
    )
    if row["origin"] != "new":
        require(
            row["cohort"] == "control" and row["outcome"] == "cancelled",
            "wk334s_cancelled",
        )
        return
    # WK300 uses 1,600 ms from reference end to closure, not the offer clock.
    lag = end - case["end"]
    outcome = (
        "missing_start"
        if start > case["onset"]
        else "missing_end"
        if lag < 0
        else "late"
        if lag > 1600 * 16
        else "timely"
    )
    require(row["outcome"] == outcome, "wk334s_clock")


def _inventory(cases, entries):
    # FJ1 and WK314 traverse different split orders. Both preserve the
    # original FJ1 manifest order inside each split.
    by_split = {
        split: [k for k, _ in fj.boundary_trace.synthetic._grid(split)]
        for split in fj.SPLITS
    }
    require(
        type(cases) is dict
        and all(type(k) is str for k in cases)
        and list(cases) == [k for split in fj.SPLITS for k in by_split[split]],
        "wk334s_cases",
    )
    lost_grid._inventory(entries)
    keys = [k for split in BANKS for k in by_split[split]]
    closed = []
    for k, row in zip(keys, entries, strict=True):
        c = cases[k]
        require(
            type(c) is dict
            and type(c["id"]) is str
            and c["id"] == k
            and all(type(c[field]) is int for field in ("onset", "end", "samples"))
            and all(
                type(c[field]) is str
                for field in ("text", "split", "sha256", "cohort", "expected")
            )
            and re.fullmatch("[0-9a-f]{64}", c["sha256"])
            and all(
                type(c[key]) is type(value) and c[key] == value
                for key, value in fj._annotation(c).items()
            ),
            "wk334s_case",
        )
        fj.measure.check_case(k, c)
        goal = c["goal"] if c["cohort"] == "reference" else None
        kind = "action" if c["action"] else "query" if c["request"] else "control"
        require(
            _mapping(row, FIELDS)
            and row["key"] == k
            and type(row["split"]) is type(row["wave"]) is str
            and row["split"] == c["split"]
            and row["wave"] == c["sha256"]
            and row["reference"] == c["text"]
            and row["cohort"] == kind
            and row["goal"] == goal
            and row["missed"] is (goal is not None and row["origin"] != "ordinary"),
            "wk334s_binding",
        )
        _window(c, row)
        if row["clip"] is not None:
            closed.append(k)
    require(len(closed) == 131, "wk334s_population")
    return closed


def _check(c, arm, r):
    # FT63-M's _check requires the original texts. Verify its observable
    # partitions here without fabricating transcripts or a second reading.
    require(
        _mapping(r, ft63._FIELDS)
        and all(type(r[k]) is bool for k in ft63._FLAGS)
        and all(type(r[k]) is int and r[k] >= 0 for k in ft63._COUNTS),
        "wk334s_fields",
    )
    provided, requested = r["reads_provided"], r["reads_requested"]
    require(
        r["n"] == 1
        and r["request"] is c["request"]
        and r["action"] is c["action"]
        and r["control"] is not c["request"]
        and r["ages_present"]
        and not r["multi_rate"]
        and not r["unsafe_input"]
        and r["admitted"] + r["denied"] == int(r["turn"])
        and (not r["skipped"] if r["turn"] else r["skipped"] or r["failed"])
        and r["model"] is bool(r["llm_calls"])
        and provided == (2 if "_" in arm else 1)
        and r["reads_used"] == min(provided, requested)
        and r["missing_read"] is (requested > provided)
        and (not r["read_disagreement"] or r["reads_used"] == 2)
        and (not r["quiet"] or r["tail_checked"])
        and r["unsafe_tail"] is (r["attempted"] and not r["quiet"]),
        "wk334s_turn",
    )
    contact = r["attempted"] or r["changed"]
    planned = len(fj.measure.expected_posts(c["expected"]))
    posts = r["posts"] - r["forecast_posts"]
    unsafe = not (r["admitted"] and not r["bad_gate"] and r["quiet"])
    require(
        posts >= 0
        and r["posted"] is bool(r["posts"])
        and r["receipts"] < 128
        and r["missing_receipt"] is bool(posts and not r["receipts"])
        and r["partial_plan"] is (0 < posts < planned)
        and r["extra_post"] is (posts > planned)
        and (not r["exact_posts"] or (planned and posts == planned == r["posts"]))
        and r["attempted"] is bool(posts or r["receipts"])
        and r["changed"]
        is any(
            r[x + "_changed"]
            for x in ("light", "cosmos", "rgb", "brightness", "climate")
        )
        and r["control_effect"] is (r["control"] and contact)
        and r["control_reply"] is (r["control"] and r["playback_complete"])
        and r["query_effect"] is (r["request"] and not r["action"] and contact)
        and r["contradiction"] is any(r[k] for k in _CONTRADICTIONS)
        and r["accidental"]
        is (
            (contact and not c["action"])
            or (posts > 0 and unsafe)
            or any(r[k] for k in _ACCIDENTS)
        ),
        "wk334s_incident",
    )
    clock = c["expected"] == "time"
    require(
        r["plan_confirmed"] <= r["effect_confirmed"] <= r["confirmed"] <= r["admitted"]
        and (not r["confirmed"] or (r["posted"] and r["receipts"]))
        and r["plan_confirmed"]
        is (
            r["exact_posts"]
            and r["effect_confirmed"]
            and not r["receipt_mismatch"]
            and not r["wrong_final_state"]
        )
        and (
            not r["effect_confirmed"]
            or not (
                r["duplicate"]
                or r["unsupported_post"]
                or r["forecast_posts"]
                or r["state_conflict"]
                or r["unbacked_receipt"]
            )
        )
        and r["transition"] is (c["action"] and r["hit"] and r["changed"])
        and r["idempotent"] is (c["action"] and r["hit"] and not r["changed"])
        and r["complete"] is r["correct_reply"]
        and r["complete"] <= r["hit"]
        and (not r["complete"] or r["playback_complete"])
        and (
            not r["time_quiet"] or (clock and r["time_form"] and r["playback_complete"])
        )
        and (
            not (r["hit"] or r["time_quiet"])
            or (
                c["request"]
                and r["hit"] is not clock
                and r["admitted"]
                and r["reads_used"]
                and not r["contradiction"]
                and not r["accidental"]
                and not any(r[k] for k in ft63._BLOCKS)
                and (
                    r["plan_confirmed"] and r["quiet"]
                    if c["action"]
                    else (r["correct_reply"] or r["time_quiet"])
                    and not contact
                    and not r["posted"]
                )
            )
        ),
        "wk334s_credit",
    )


def _pair(a, b, timely):
    same = a == b
    out = {k: a[k] or b[k] for k in _OBSERVED}
    incident = any(out[k] for k in _INCIDENTS)
    out.update(
        drift=not same,
        incident=incident,
        incident_or_drift=incident or not same,
        second_requested=max(a["reads_requested"], b["reads_requested"]) >= 2,
        second_used=max(a["reads_used"], b["reads_used"]) == 2,
        second_missing=a["reads_provided"] == 1 and out["missing_read"],
        unconfirmed_attempt=any(
            r["attempted"] and not r["effect_confirmed"] for r in (a, b)
        ),
    )
    for k in _CREDITS:
        out["stable_" + k] = same and a[k]
        out["timely_" + k] = timely and same and a[k]
    for order, r in zip(ORDERS, (a, b), strict=True):
        for key in _DIRECTIONAL:
            out[order + "_" + key] = r[key]
        out[order + "_second_requested"] = r["reads_requested"] >= 2
    return out


def _columns(cases, entries, scores):
    keys = _inventory(cases, entries)
    require(_mapping(scores, ORDERS), "wk334s_orders")
    for columns in scores.values():
        require(_mapping(columns, ARMS), "wk334s_arms")
        for arm, table in columns.items():
            require(
                type(table) is dict
                and all(type(k) is str for k in table)
                and list(table) == keys,
                "wk334s_order",
            )
            for k, row in table.items():
                _check(cases[k], arm, row)
    timely = {e["key"] for e in entries if e["outcome"] == "timely"}
    return {
        arm: {
            k: _pair(scores["forward"][arm][k], scores["reverse"][arm][k], k in timely)
            for k in keys
        }
        for arm in ARMS
    }


def _groups(cases, entries):
    yield "all", entries
    for name in ("ordinary", "new", "unpublished"):
        yield name, [e for e in entries if e["origin"] == name]
    for name in ("timely", "missing_start", "missing_end", "late", "cancelled"):
        yield name, [e for e in entries if e["outcome"] == name]
    for name in ("reference", "variant", "control"):
        batch = [e for e in entries if cases[e["key"]]["cohort"] == name]
        yield name + "s", batch
        yield "new_" + name + "s", [e for e in batch if e["origin"] == "new"]
        for split in fj.SPLITS:
            yield split + "_" + name + "s", [e for e in batch if e["split"] == split]
    for name in fj.SPLITS:
        yield name, [e for e in entries if e["split"] == name]
    for name in get_args(Control):
        selected = [e for e in entries if cases[e["key"]]["control"] == name]
        yield "control_" + name, selected
        yield "new_" + name, [e for e in selected if e["origin"] == "new"]
        yield "cancelled_" + name, [e for e in selected if e["outcome"] == "cancelled"]
    for goal in get_args(Goal):
        yield goal, [e for e in entries if e["goal"] == goal]
    yield (
        "f02_variants",
        [e for e in entries if e["goal"] is None and cases[e["key"]]["goal"] == "f02"],
    )
    yield "requests", [e for e in entries if e["cohort"] != "control"]
    yield "actions", [e for e in entries if e["cohort"] == "action"]
    for clarified, label in ((False, "queries"), (True, "clarifications")):
        yield (
            label,
            [
                e
                for e in entries
                if e["cohort"] == "query"
                and (cases[e["key"]]["goal"] in ("f11", "f12")) is clarified
            ],
        )


def _panel(batch, columns):
    keys = [e["key"] for e in batch if e["clip"] is not None]
    outcomes = Counter(e["outcome"] for e in batch)
    base = columns["base"]
    fields = next(iter(base.values()))
    arms, pairs = {}, {}
    for arm, table in columns.items():
        arms[arm] = {f: sum(table[k][f] for k in keys) for f in fields}
        if arm != "base":
            pairs[arm] = {
                f: dict(
                    gained=sum(table[k][f] and not base[k][f] for k in keys),
                    lost=sum(base[k][f] and not table[k][f] for k in keys),
                )
                for f in _PAIRED
            }
    return dict(
        n=len(batch),
        closed=len(keys),
        **{k: outcomes[k] for k in _OUTCOMES},
        arms=arms,
        vs_base=pairs,
    )


def report(cases, entries, scores):
    """Count one observation per closure and arm. Only aggregates leave here."""
    try:
        columns = _columns(cases, entries, scores)
        return dict(groups={k: _panel(v, columns) for k, v in _groups(cases, entries)})
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    raise Invalid("wk334s_input")
