"""WLA7. Pair only the first available pause with blind, typed votes.

The two input readers verify source manifests, matrices, ballots and hashes.
Here the first interval must also be identical across both experiments. No
second interval can supply a candidate or a veto. A credit is an intersection
of the two successes, a hazard a union. No output represents a device effect.
"""

from typing import NamedTuple

import delivery_causal_table as causal
from experiment import Invalid, require
from hybrid_run import encode
import measure
import rate_views
import transfer_proposals as typed
import transfer_router as router
from voice_design_capture import BAD
import voice_design_mix as mix
import voice_design_pass as design
import whisper_edges_router as prior
import whisper_edges_words as words
import whisper_guard_votes as checks

GATES = ("closed", "ipa", "stable")
RAW = "available"
SCHEDULE = (RAW, *(f"{g}/{w}" for g in GATES for w in causal.WAIT))
VS = ("intent", "values", "qualified", "specific", "proposal", "uncredited", "partial")
COUNTS = (*VS, "veto", "disagree", "forward", "reverse", "repeated")
SIZE = {"ba1": 1204, "vd54": 240}


class Window(NamedTuple):
    complete: bool
    gates: dict
    observations: tuple


def _views(key, index, passes, readers):
    if key is None:
        return ()
    pair = []
    for j, order in enumerate(words.ORDERS):
        obs = {name: passes[order][name][index[key]] for name in checks.NAMES[:3]}
        for name in checks.NAMES[3:]:
            item = readers[name][j][key]
            design._check(name, item)
            obs[name] = (item["text"], item["status"] != "truncated")
        pair.append(obs)
    return tuple(pair)


def _one(bank, i, case, row, expected, source):
    if bank == "ba1":
        require(encode(row) == encode(case) and source == case["id"], "wla7t_ba")
    else:
        keys = {"profile", "onset", "end"}
        require(
            set(row) == set(case) | keys
            and encode({k: v for k, v in row.items() if k not in keys}) == encode(case)
            and row["profile"] == mix.PROFILES[i % 2]
            and source == str(i)
            and (
                (row["onset"] is None or row["end"] is None)
                == (i in (90, 91, 144, 145))
            )
            and (row["onset"] is None) == (row["end"] is None),
            "wla7t_vd",
        )
        if row["onset"] is None:
            require(expected is None, "wla7t_hole")


def _schedule(ballot, event, tail, available):
    actual = causal._gates(ballot, event, tail)
    return {RAW: (available, available)} | {
        f"{g}/{w}": actual[g, w] for g in GATES for w in causal.WAIT
    }


def _bind(bank, refs, layout, index, passes, evidence):
    rows, tape, views, clock, tails, readers = evidence
    require(type(tape) is dict and len(tape) == SIZE[bank], "wla7t_volume")
    result = []
    streams = zip(
        refs,
        rows,
        layout,
        tape.items(),
        views["pause"],
        clock["pause"],
        tails["pause"],
        strict=True,
    )
    for i, (case, row, grid, (source, ballot), parts, event, tail) in enumerate(
        streams
    ):
        expected = grid["pause"]
        _one(bank, i, case, row, expected, source)
        first = parts[0] if parts else None
        require(encode(first) == encode(expected), "wla7t_window")
        span = causal.overlay._span(row, parts, event, tail, None)
        gates = _schedule(ballot, event, tail, first is not None)
        obs = _views(first["key"] if first else None, index, passes, readers)
        result.append(Window(bool(span.get("covers")), gates, obs))
    return result


def prepare(inputs, evidence):
    """No text inference. Bind authenticated inventories and expose one window."""
    try:
        cases, layout, overlap, keys, passes = inputs
        groups, order = words._catalog(cases, layout, overlap)
        require(
            order == keys
            and len(keys) == 3388
            and type(evidence) is dict
            and evidence.keys() == SIZE.keys(),
            "wla7t_input",
        )
        words._validate(passes, len(keys))
        index = {k: i for i, k in enumerate(keys)}
        bound = {
            b: _bind(b, cases[b], layout[b], index, passes, evidence[b])
            for b in words.BANKS
        }
        return groups, bound
    except BAD:
        raise Invalid("wla7t_prepare") from None


def texts(bound):
    result = {}
    for windows in bound.values():
        for window in windows:
            for obs in window.observations:
                for text, ended in obs.values():
                    if ended:
                        require(
                            result.setdefault(router.key(text), text) == text,
                            "wla7t_collision",
                        )
    return result


def _votes(window, outcomes):
    if not window.observations:
        return dict.fromkeys(checks.ARMS, (None, None))
    left, right = (checks.votes(obs, outcomes) for obs in window.observations)
    require(tuple(left) == tuple(right) == checks.ARMS, "wla7t_arms")
    return {a: (left[a], right[a]) for a in checks.ARMS}


def _bits(bank, case, whole, candidates):
    a, b = candidates
    received = [r for r in candidates if r is not None]
    same = a is not None and b is not None and typed.same(a, b)
    # No simulated source room may supply missing VD54 destination truth.
    goal = (
        typed._GOALS.get((case["goal"], case["expected"])) if case["request"] else None
    )
    values = bool(
        whole
        and same
        and goal is not None
        and all(goal[k] == a[k] for k in prior._VALUES)
    )
    targeted = bank == "ba1" and values and typed.qualified_match(case, a)
    change = any(r["proposal"] for r in received)
    return dict(
        intent=bool(
            whole and same and goal is not None and goal["intent"] == a["intent"]
        ),
        values=values,
        qualified=targeted,
        specific=bool(received),
        proposal=change,
        uncredited=change and not (targeted if bank == "ba1" else values),
        partial=change and not whole,
        veto=any(r["requires_veto"] for r in received),
        disagree=bool(received) and not same,
        forward=a is not None,
        reverse=b is not None,
        repeated=same,
    )


def _mask(candidates, gate):
    return tuple(
        c if allow else None for c, allow in zip(candidates, gate, strict=True)
    )


def _index(bank, rows, windows, records):
    result = {}
    for policy in SCHEDULE:
        panel = {arm: {f: set() for f in COUNTS} for arm in checks.ARMS}
        both, either = set(), set()
        for i, (row, window, record) in enumerate(
            zip(rows, windows, records, strict=True)
        ):
            gate = window.gates[policy]
            if any(gate):
                either.add(i)
            if all(gate):
                both.add(i)
            if not any(gate):
                continue
            for arm, cols in record.items():
                bits = _bits(bank, row, window.complete, _mask(cols, gate))
                for name, present in bits.items():
                    if present:
                        panel[arm][name].add(i)
        result[policy] = both, either, panel
    return result


def _groups(rows, groups):
    special = {"negated": set(), "rival": set(), "unaddressed": set(), "cancel": set()}
    for i in groups["control"]:
        tokens = measure.words(rows[i]["text"])
        if rate_views.markers(tokens):
            special["negated"].add(i)
        if tokens[0] in prior._RIVALS:
            special["rival"].add(i)
        if tokens[0] != "nexa":
            special["unaddressed"].add(i)
        if "cancela" in tokens:
            special["cancel"].add(i)
    return groups | special


def _cell(bank, ids, current, before, bare):
    def compare(earlier):
        return {
            f: None
            if bank == "vd54" and f == "qualified"
            else [
                len(ids & (current[f] - earlier[f])),
                len(ids & (earlier[f] - current[f])),
            ]
            for f in VS
        }

    return {
        f: None if f == "qualified" and bank == "vd54" else len(ids & hits)
        for f, hits in current.items()
    } | dict(vs_wla1=compare(before), vs_available=compare(bare))


def _raw(rows, windows, outcomes):
    # WLA6's uncensored WLA1 counters include non-specific proposals.
    # Keep those visible even if no arm may cast a specific vote.
    labels = (
        "read",
        "named",
        "named_values",
        "proposal",
        "accepted_named_proposal",
        "rival_to_nexa",
        "lost_negation",
    )
    out = {o: {k: set() for k in labels} for o in words.ORDERS}
    for i, (case, w) in enumerate(zip(rows, windows, strict=True)):
        if not w.observations:
            continue
        for order, obs in zip(words.ORDERS, w.observations, strict=True):
            item = obs["wla1"]
            key = router.key(item[0])
            row = prior._observation(case, {"key": key}, {key: item}, outcomes)
            for k in labels:
                if row.get(k):
                    out[order][k].add(i)
    return out


def _summary(bank, ids, table, whole, raw):
    def policy(both, either, panel):
        return dict(
            eligible=len(ids & both),
            eligible_either=len(ids & either),
            covered=len(ids & both & whole),
            arms={
                a: _cell(bank, ids, x, panel["wla1"], table[RAW][2][a])
                for a, x in panel.items()
            },
        )

    return dict(
        n=len(ids),
        closed_complete=len(ids & whole),
        wla1_raw={
            o: {k: len(ids & hit) for k, hit in scores.items()}
            for o, scores in raw.items()
        },
        policies={p: policy(*entry) for p, entry in table.items()},
    )


def report(cases, groups, bound, outcomes):
    """Per-bank sets. All blind voting precedes any scoring or subset selection."""
    try:
        require(
            type(outcomes) is dict and outcomes.keys() == texts(bound).keys(),
            "wla7t_routes",
        )
        records = {b: [_votes(w, outcomes) for w in bound[b]] for b in words.BANKS}
        result = {}
        for bank in words.BANKS:
            rows, windows = cases[bank], bound[bank]
            table = _index(bank, rows, windows, records[bank])
            whole = {i for i, w in enumerate(windows) if w.complete}
            raw = _raw(rows, windows, outcomes)
            result[bank] = {
                g: _summary(bank, ids, table, whole, raw)
                for g, ids in _groups(rows, groups[bank]).items()
            }
        return dict(
            schema="nexa-synthetic-wla7-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            repeats_are_independent=False,
            vd54_origin_known=False,
            paired=["gained", "lost"],
            schedules=list(SCHEDULE),
            arms=list(checks.ARMS),
            banks=result,
        )
    except BAD:
        raise Invalid("wla7t_report") from None
