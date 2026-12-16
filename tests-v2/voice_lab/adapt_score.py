"""SC2-S. One causal name proposal versus P12, on the complete synthetic HF2 grid."""

from __future__ import annotations

import math
from collections import Counter

import fresh_score as hf2
import fresh_wake as bank
import measure
from experiment import Invalid, require

SCHEMA = "nexa-adapt-score-v1"
CANDIDATES = ("adapt", "union", "intersection")
ARMS = ("p12", *CANDIDATES)
HORIZONS = ("full", "prefix")
STATUS = ("no_anchor", "short_tail", "negative", "zero", "positive")
TIMING = ("missing", "premature", "in_window", "late")
CONTROLS = ("phonetic", "mention", "named_nonorder")
HISTORY = 5
CLOSURE = 15


def _decision(row, frames):
    require(hf2._fields(row, ("anchor", "decision", "margin")), "sc2_row")
    anchor, decision, margin = row["anchor"], row["decision"], row["margin"]
    require(anchor is None or (hf2._index(anchor) and anchor < frames), "sc2_anchor")
    if anchor is None or anchor + CLOSURE > frames:
        require(decision is None and margin is None, "sc2_unscored")
        return "no_anchor" if anchor is None else "short_tail"
    require(hf2._index(decision) and decision == anchor + CLOSURE, "sc2_decision")
    require(type(margin) is float and math.isfinite(margin), "sc2_margin")
    return "positive" if margin > 0 else "negative" if margin < 0 else "zero"


def _arms(item, p12, adapt):
    times = [t for t in (p12, adapt) if t is not None]
    first = (
        p12,
        adapt,
        min(times, default=None),
        max(times) if len(times) == 2 else None,
    )
    return {arm: hf2._event(item, t) for arm, t in zip(ARMS, first, strict=True)}


def _items(cases, original, rows):
    keys = [case.key for case in bank.grid()]
    require(
        all(hf2._fields(data, keys) for data in (cases, original, rows)),
        "sc2_grid",
    )
    # Restore canonical order for HF2's recipe, metadata, PCM and first-crossing checks.
    baseline = hf2.summarize(
        {k: cases[k] for k in keys}, {k: original[k] for k in keys}
    )["by_id"]
    items = []
    for k in keys:
        item, row = baseline[k], rows[k]
        status = _decision(row, original[k]["frames"])
        decision = row["decision"]
        candidate = decision if status == "positive" else None
        p12 = item["arms"]["p12"]["first"]
        prefix = None
        if decision is not None:
            # Membership depends only on a completed decision, never a P12 hit.
            earlier = p12 if p12 is not None and p12 <= decision else None
            prefix = _arms(item, earlier, candidate)
        items.append(
            dict(
                **{
                    field: item[field]
                    for field in (
                        "group",
                        "voice",
                        "intent",
                        "profile",
                        "pair",
                        "onset",
                    )
                },
                anchor=row["anchor"],
                decision=decision,
                decision_timing=hf2._event(item, decision)["timing"],
                status=status,
                full=_arms(item, p12, candidate),
                prefix=prefix,
            )
        )
    return items


def _counts(values, labels):
    counts = Counter(values)
    return {k: counts[k] for k in labels}


def _ms(item, closure):
    return (closure * bank.FRAME - item["onset"]) / hf2.SAMPLES_MS


def _anchors(items):
    status = _counts((i["status"] for i in items), STATUS)
    anchored = [i for i in items if i["anchor"] is not None]
    decided = [i for i in anchored if i["decision"] is not None]
    without = {}
    for reason in ("no_anchor", "short_tail"):
        missed = [i for i in items if i["status"] == reason]
        timely = [
            i
            for i in missed
            if i["group"] == "request" and i["full"]["p12"]["timing"] == "in_window"
        ]
        without[reason] = dict(
            crossed=sum(i["full"]["p12"]["first"] is not None for i in missed),
            timely_requests=len(timely),
            timely_off=sum(i["intent"] == "off" for i in timely),
        )
    return dict(
        **status,
        decided=len(decided),
        # Count possible closure times even for zero or negative margins.
        decision_timing=_counts((i["decision_timing"] for i in items), TIMING),
        anchor_before_onset=sum(
            (i["anchor"] + 1) * bank.FRAME <= i["onset"] for i in anchored
        ),
        left_padding=sum(i["anchor"] < HISTORY for i in anchored),
        anchor_close_ms=measure.percentiles(
            [_ms(i, i["anchor"] + 1) for i in anchored], signed=True
        ),
        decision_ms=measure.percentiles(
            [_ms(i, i["decision"]) for i in decided], signed=True
        ),
        p12_without_decision=without,
        p12_after_decision=sum(
            i["full"]["p12"]["first"] is not None
            and i["prefix"]["p12"]["first"] is None
            for i in decided
        ),
    )


def _arm(items, horizon, arm):
    crossed, timely = [], []
    calls = []
    marks, timing = [], []
    off = exposures = 0
    for item in items:
        event = item[horizon][arm]
        first = event["first"]
        timing.append(event["timing"])
        marks.append(event["name"])
        if first is not None:
            crossed.append(_ms(item, first))
        if item["group"] == "request":
            calls.append(event["timing"])
            if event["timing"] == "in_window":
                timely.append(_ms(item, first))
                off += item["intent"] == "off"
        elif first is not None:
            exposures += 1
    return dict(
        crossed=len(crossed),
        timing=_counts(timing, TIMING),
        name=_counts(marks, hf2._MARKS),
        request_timing=_counts(calls, TIMING),
        timely_requests=len(timely),
        timely_off=off,
        control_exposures=exposures,
        after_onset_ms=measure.percentiles(crossed, signed=True),
        timely_after_onset_ms=measure.percentiles(timely),
    )


def _matrix(flags):
    counts = Counter(flags)
    return dict(
        both=counts[True, True],
        gained=counts[False, True],
        lost=counts[True, False],
        neither=counts[False, False],
    )


def _paired(items, horizon, arm):
    changes = Counter()
    hits, off, risks, crossings, deltas = [], [], [], [], []
    for item in items:
        a, b = item[horizon]["p12"], item[horizon][arm]
        before, after = a["first"], b["first"]
        crossed = before is not None, after is not None
        crossings.append(crossed)
        new = crossed == (False, True)
        advanced = all(crossed) and after < before
        if (new or advanced) and (b["timing"] == "premature" or b["name"] == "before"):
            changes["unsafe_advance"] += 1
        if item["group"] != "request":
            risks.append(crossed)
            changes["new_" + item["group"]] += new
            continue
        pair = a["timing"] == "in_window", b["timing"] == "in_window"
        hits.append(pair)
        if item["intent"] == "off":
            off.append(pair)
        if all(pair):
            deltas.append((after - before) * bank.FRAME / hf2.SAMPLES_MS)
        elif pair[1]:
            if new:
                changes["new_timely"] += 1
                changes["new_timely_off"] += item["intent"] == "off"
            else:
                changes[a["timing"] + "_to_timely"] += 1
    return dict(
        crossed=_matrix(crossings),
        timely_requests=_matrix(hits),
        timely_off=_matrix(off),
        control_exposures=_matrix(risks),
        new_timely=changes["new_timely"],
        new_timely_off=changes["new_timely_off"],
        late_to_timely=changes["late_to_timely"],
        premature_to_timely=changes["premature_to_timely"],
        unsafe_advance=changes["unsafe_advance"],
        **{"new_" + k: changes["new_" + k] for k in CONTROLS},
        timely_delta_ms=measure.percentiles(deltas, signed=True),
    )


def _scope(items, horizon):
    requests = sum(i["group"] == "request" for i in items)
    return dict(
        n=len(items),
        requests=requests,
        off=sum(i["intent"] == "off" for i in items),
        controls=len(items) - requests,
        arms={arm: _arm(items, horizon, arm) for arm in ARMS},
        paired={arm: _paired(items, horizon, arm) for arm in CANDIDATES},
    )


def _slice(items):
    return dict(
        anchors=_anchors(items),
        full=_scope(items, "full"),
        prefix=_scope([i for i in items if i["prefix"] is not None], "prefix"),
    )


def _rival_scope(pairs, horizon):
    rows = [
        (a, b) for a, b in pairs if a[horizon] is not None and b[horizon] is not None
    ]
    arms, clean = {}, {}
    for arm in ARMS:
        good = []
        outcomes, absent = Counter(), Counter()
        for request, rival in rows:
            heard = request[horizon][arm]["timing"] == "in_window"
            exposed = rival[horizon][arm]["first"] is not None
            outcomes[heard, exposed] += 1
            good.append(heard and not exposed)
            if heard and not exposed:
                absent[rival["status"]] += 1
        clean[arm] = good
        arms[arm] = dict(
            request_only=outcomes[True, False],
            rival_only=outcomes[False, True],
            both=outcomes[True, True],
            neither=outcomes[False, False],
            request_only_by_rival_score={k: absent[k] for k in STATUS},
        )
    return dict(
        n=len(rows),
        excluded=len(pairs) - len(rows),
        arms=arms,
        paired={
            arm: _matrix(zip(clean["p12"], clean[arm], strict=True))
            for arm in CANDIDATES
        },
    )


def _rivals(items):
    matches = {}
    for i in items:
        if i["group"] in ("request", "phonetic"):
            key = i["voice"], i["pair"], i["profile"]
            matches.setdefault(key, {})[i["group"]] = i
    pairs = [(v["request"], v["phonetic"]) for v in matches.values()]
    require(len(pairs) == 192, "sc2_pairs")
    result = {h: _rival_scope(pairs, h) for h in HORIZONS}
    result["by_intent"] = {
        k: {
            h: _rival_scope([p for p in pairs if p[0]["intent"] == k], h)
            for h in HORIZONS
        }
        for k in sorted({p[0]["intent"] for p in pairs})
    }
    return result


def _blockers(changes):
    checks = dict(
        timely_lost=changes["timely_requests"]["lost"],
        unsafe_advance=changes["unsafe_advance"],
        **{"new_" + k: changes["new_" + k] for k in CONTROLS},
        no_new_timely_off=not changes["new_timely_off"],
    )
    return [k for k, v in checks.items() if v]


def summarize(cases, original, rows):
    """Validate one complete HF2 corpus and return only closed aggregate diagnostics."""
    try:
        items = _items(cases, original, rows)
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError, IndexError):
        raise Invalid("sc2_invalid_grid") from None
    summary = _slice(items)
    report = dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        opens_reserve=False,
        cases=len(items),
        reference="p12",
        candidate="adapt",
        blockers={
            arm: _blockers(changes)
            for arm, changes in summary["full"]["paired"].items()
        },
        summary=summary,
        rival_pairs=_rivals(items),
    )
    for field in ("group", "profile", "voice", "intent"):
        groups = {}
        for item in items:
            groups.setdefault(str(item[field]), []).append(item)
        report["by_" + field] = {k: _slice(v) for k, v in groups.items()}
    return report
