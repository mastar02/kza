"""WT456. Compare fresh synthetic FT68 tail RPCs with six sealed WT307 clips.

The driver authenticates the complete cases and source inventory. WT453 has
no historical FT68 room counters. Warnings below concern the fresh probes.
Only a unique matching publication in *both* orders can be stable. Keep all
actual replies separate from the original tails, including on mismatch.
This diagnostic grants no authority and never changes a replay input.
"""

from collections import Counter
from itertools import pairwise
import re
from typing import get_args

import delivery_tail_probe as probe
from experiment import require
from function_journey_types import Goal, Initial
from hybrid_run import encode
from journey_delta import BITS
from journey_score import _SCOPES
import verifier_effects as effects
import verifier_wire as wire

_PAIRED = (
    "quiet_both",
    "quiet_unambiguous",
    "quiet_without_warnings",
    "quiet_uncut",
    "stable",
    "historical_continued",
    "eligible_quiet",
)


def _history(key, case, pos):
    require(
        type(key) is str
        and re.fullmatch(r"(?:tune|guard|holdout)-[0-9]-[0-9]{3}-[0-9]", key)
        and case["id"] == key
        and case["schema"] == "nexa-synthetic-v1"
        and case["room"] == "escritorio"
        and case["request"] is True
        and type(case["action"]) is bool
        and case["cohort"] in ("reference", "variant")
        and case["goal"] in get_args(Goal)
        and case["initial"] in get_args(Initial)
        and type(case["samples"]) is int,
        "wt456_case",
    )
    first = pos["readings"]["base"]["forward"]
    entry = first["clip"]["entry"]
    # Membership in the PCM inventory is authenticated upstream. Recheck the
    # six conditions, intervals, stamps and bits used by this projection.
    wire._binding(case, pos, {entry["key"]})
    require(
        type(case["onset"]) is type(case["end"]) is int
        and entry["begin"] <= case["onset"] < case["end"] <= entry["end"]
        and entry["begin"] % 1280 == entry["end"] % 1280 == 0
        and entry["end"] - entry["begin"] <= 112000,
        "wt456_interval",
    )
    clips = []
    for block in pos["readings"].values():
        for row in block.values():
            clip, bits = row["clip"], row["bits"]
            item = clip["item"]
            require(
                effects._keys(bits, BITS)
                and all(type(v) is bool for v in bits.values())
                and bits["command"]
                and bits["desk"]
                and type(item["kind"]) is type(item["samples"]) is int
                and type(item["solo"]) is type(item["leading_speech_cut"]) is bool
                and type(item["shadow"]) is str
                and item["trace"]["unrepresentable"] == []
                and item["command_tail"] in probe.echo._STATES
                and all(
                    item[k] is None or probe._unsigned(item[k])
                    for k in ("age_ms", "bound_age_ms")
                ),
                "wt456_clip",
            )
            # The WT453 trace retains omitted RPCs as missing/not_required.
            # Such a trace may only accompany the unresolved FT63 value.
            if "tail" in item["trace"]:
                label = item["trace"]["tail"]
                require(
                    label in (*probe.echo._STATES, "missing", "not_required")
                    and item["command_tail"]
                    == (label if label in probe.echo._STATES else "unknown"),
                    "wt456_historical_tail",
                )
            for k in ("score", "rms"):
                probe.echo._f32(item[k], 0, 1)
            clips.append(clip)
    return first["condition"], clips


def _observation(case, history, record, seen):
    condition, clips = history
    probe.fields(record, "schema case audio elapsed_us ambient followup commands")
    elapsed, commands = record["elapsed_us"], record["commands"]
    require(
        record["schema"] == probe.SCHEMA
        and encode(record["case"]) == encode(condition)
        and all(
            probe._unsigned(record[k]) for k in ("elapsed_us", "ambient", "followup")
        )
        and type(commands) is list,
        "wt456_record",
    )
    states, previous = [], 0
    for p in commands:
        states.append(probe._command(case, p, previous, elapsed, seen))
        previous = p["received_us"]
    warnings = probe._capture(case, record["audio"], elapsed, commands)
    p = commands[0] if commands else None
    if p and not p["captured_ms"]:
        warnings.add("missing_capture")
    if p and not p["bound_ms"]:
        warnings.add("missing_bound")
    changes = set()
    matches = 0
    if p:
        for clip in clips:
            diff = probe._differences(p, clip["item"], clip["entry"])
            changes.update(k for k, changed in diff.items() if changed)
            matches += not any(diff.values())
    first = states[0] if p else "absent"
    return dict(
        commands=len(commands),
        ambient=record["ambient"],
        followup=record["followup"],
        first=first,
        first_error=p["error"] if p else None,
        probe=first if len(commands) <= 1 else "multiple",
        rpc={s: states.count(s) for s in probe._RPC},
        delayed_poll=any(
            a["started_us"] > b["received_us"] for a, b in pairwise(commands)
        ),
        matches=matches,
        exact=len(commands) == 1 and matches == len(clips),
        ambiguous=bool(p and p["ambiguous"]),
        leading_cut=bool(p and p["leading_speech_cut"]),
        changes=sorted(changes),
        warnings=sorted(warnings),
    )


def _pair(history, orders):
    _, clips = history
    entry = clips[0]["entry"]
    a, b = orders.values()
    quiet = a["probe"] == b["probe"] == "quiet"
    stable = a["exact"] and b["exact"] and a["probe"] == b["probe"] in probe._DEFINITE
    continued = any(c["item"]["command_tail"] == "continued" for c in clips)
    reasons = set()
    for r in orders.values():
        reasons.update(r["changes"])
        reasons.update(r["warnings"])
        if r["probe"] != "quiet":
            reasons.add(r["probe"])
        for flag in ("ambiguous", "leading_cut"):
            if r[flag] or entry[flag]:
                reasons.add(flag)
    if continued:
        reasons.add("historical_continued")
    if a["probe"] != b["probe"]:
        reasons.add("probe_changed")
    return dict(
        orders=orders,
        quiet_both=quiet,
        quiet_unambiguous=quiet and "ambiguous" not in reasons,
        quiet_without_warnings=quiet and not (a["warnings"] or b["warnings"]),
        quiet_uncut=quiet and "leading_cut" not in reasons,
        stable=stable,
        historical_continued=continued,
        eligible_quiet=stable and quiet and not reasons,
        reasons=sorted(reasons),
    )


def _counts(rows):
    orders = {}
    for order in wire.ORDERS:
        cells = [r["orders"][order] for r in rows]
        orders[order] = dict(
            **{
                k: sum(c[k] for c in cells)
                for k in ("commands", "ambient", "followup", "delayed_poll", "exact")
            },
            probe=dict(Counter(c["probe"] for c in cells)),
            rpc={s: sum(c["rpc"][s] for c in cells) for s in probe._RPC},
        )
    return dict(
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in _PAIRED},
        reasons=dict(Counter(reason for r in rows for reason in r["reasons"])),
        orders=orders,
    )


def verify(cases, positions, observations):
    """Count each scheduled synthetic position once, regardless of RPC count.

    quiet_* counts are marginal diagnostics on unique replies, even on drift.
    stable requires two exact signatures and one common determinate verdict.
    eligible_quiet additionally excludes warnings, cuts, ambiguity and any
    historical continuation. It says nothing about an action or original RPC.
    """
    with probe.run._evidence():
        require(
            type(cases) is type(positions) is dict
            and cases
            and tuple(positions) == tuple(cases)
            and effects._keys(observations, wire.ORDERS)
            and all(
                type(v) is list and len(v) == len(cases) for v in observations.values()
            ),
            "wt456_schedule",
        )
        history = {k: _history(k, c, positions[k]) for k, c in cases.items()}
        seen = set()
        probes = {k: {} for k in cases}
        for order in wire.ORDERS:
            keys = cases if order == "forward" else reversed(cases)
            for k, record in zip(keys, observations[order], strict=True):
                probes[k][order] = _observation(cases[k], history[k], record, seen)
        rows = {k: _pair(history[k], probes[k]) for k in cases}
        counts = dict(
            **_SCOPES,
            functional_success_measured=False,
            historical_tail_replaced=False,
            groups={
                group: _counts([rows[k] for k in keys])
                for group, keys in effects._groups(cases)
            },
            by_goal={
                g: _counts([rows[k] for k, c in cases.items() if c["goal"] == g])
                for g in get_args(Goal)
            },
        )
        return rows, counts
