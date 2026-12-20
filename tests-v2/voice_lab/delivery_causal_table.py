"""FT75. First closed pause with bounded tail observability on synthetic BA1.

The acoustic screen takes no other intervals, labels or delivery outcomes.
Both ASR orders are scored as repeats, with their own phonetic and typed
decisions. These figures do not replay the live detector or authorize a turn.
"""

import delivery_causal_inputs as inputs
import delivery_causal_votes as readers
import delivery_reach as reach
from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_overlay as overlay
import transfer_projection as projection
import transfer_proposals as typed
import transfer_timing as timing
import transfer_veto as veto
from voice_design_capture import BAD

GATES = ("closed", "pulse", "ipa", "stable", "joint", "either")
WAIT = ("immediate", "original", "combined")
ARMS = (
    "turbo",
    "nano",
    "q17",
    "nano+turbo",
    "nano+q17",
    "q17+turbo",
    "majority",
    "unanimous",
)
N = 1204


def _before_vote(ballot, event, tail):
    # Test the lead before any access to later ballots. A cap or EOF
    # alone cannot supply positive evidence, even for immediate.
    closed = event is not None and event.closed_at is not None
    require(
        (ballot is not None) == (closed and event.onset >= 6)
        and (tail is not None) == closed,
        "ft75_evidence",
    )
    if ballot is None:
        return {gate: (False, False) for gate in GATES}
    require(
        type(ballot) is dict
        and tuple(ballot) == inputs.NAMES
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(x) is bool for x in pair)
            for pair in ballot.values()
        )
        and tail.closed_at == event.closed_at,
        "ft75_ballot",
    )
    pulse = event.pulse_at() is not None
    ipa = ballot["l6k4"]
    stable = tuple(a and b for a, b in zip(ipa, ballot["l6k2"], strict=True))
    return dict(
        closed=(True, True),
        pulse=(pulse, pulse),
        ipa=ipa,
        stable=stable,
        joint=tuple(pulse and x for x in stable),
        either=tuple(pulse or x for x in stable),
    )


def _wait(tail):
    if tail is None:
        return dict.fromkeys(WAIT, False)
    require(
        type(tail) is veto.Tail
        and type(tail.available) is int
        and 0 <= tail.available <= veto.TAIL,
        "ft75_tail",
    )
    state = reach._state(tail, tail.available)
    # The combined strategy can veto a quiet original, never add approval.
    for part, kind in (
        (tail.two_of_three, "two_of_three"),
        (tail.persistent, "persistent"),
    ):
        require(
            type(part) is veto.Verdict
            and type(part.frames) is int
            and (
                part == tail.original
                or (
                    part.state == "continued"
                    and part.reason == kind
                    and (2 if kind == "two_of_three" else 3)
                    <= part.frames
                    <= tail.original.frames - (state == "continued")
                )
            ),
            "ft75_extension",
        )
    extra = [v for v in (tail.two_of_three, tail.persistent) if v != tail.original]
    require(
        type(tail.combined) is veto.Verdict
        and type(tail.combined.frames) is int
        and tail.combined == min(extra, key=lambda v: v.frames, default=tail.original),
        "ft75_combined",
    )
    return dict(
        immediate=True,
        original=state == "quiet",
        combined=tail.combined.state == "quiet",
    )


def _gates(ballot, event, tail):
    openings = _before_vote(ballot, event, tail)
    waits = _wait(tail)
    return {
        (g, w): tuple(accept and x for x in pair)
        for g, pair in openings.items()
        for w, accept in waits.items()
    }


def _frozen(cases, baseline, tape, views, clock, tails, readings, outcomes):
    require(
        type(cases) is dict
        and len(cases) == N
        and type(tape) is dict
        and list(cases) == list(tape)
        and readers.ARMS == ARMS,
        "ft75_grid",
    )
    pause = views["pause"]
    flags = {
        k: inputs._historical(tape[k], len(parts))
        for k, parts in zip(cases, pause, strict=True)
    }
    # Verify all preceding bindings but do not use the old future-dependent
    # masks to select a wave. Traceability to the sealed FT73 table is checked
    # separately from these new observations.
    reference = reach.report(
        cases, baseline, flags, views, clock, tails, readings, outcomes
    )
    return sha(encode(reference))


def _observe(tape, views, clock, tails, readings, outcomes):
    # Pass only the first interval to the voting function. Even if ASR has
    # decoded another interval, the gate cannot inspect it or its existence.
    records = []
    for ballot, parts, event, tail in zip(
        tape.values(), views["pause"], clock["pause"], tails["pause"], strict=True
    ):
        gates = _gates(ballot, event, tail)
        first = parts[0] if parts else None
        votes = readers.votes(readings, outcomes, first)
        require(
            tuple(votes) == ARMS
            and all(type(pair) is tuple and len(pair) == 2 for pair in votes.values()),
            "ft75_votes",
        )
        records.append((gates, votes))
    return records


def _bits(case, complete, candidates):
    left, right = candidates
    same = left is not None and right is not None and typed.same(left, right)
    rows = [x for x in candidates if x is not None]
    light = any(x["intent"] in projection._CHANGES for x in rows)
    qualified = complete and same and typed.qualified_match(case, left)
    return dict(
        forward=left is not None,
        reverse=right is not None,
        either=bool(rows),
        repeated=same,
        disagree=bool(rows) and not same,
        qualified=qualified,
        strict=complete and same and typed.match(case, left),
        requires_veto=any(x["requires_veto"] for x in rows),
        light=light,
        partial_light=light and not complete,
        light_without_credit=light and not qualified,
        uncredited=bool(rows) and not qualified,
    )


def _fields(cases, baseline, views, clock, tails):
    rows = list(cases.values())
    sets = reach._groups(rows, baseline)
    population = overlay._sets(rows, baseline)
    fragmented = {i for i, p in enumerate(views["pause"]) if len(p) > 1}
    sets.update(
        correct_first=population["correct_first"],
        heard_not_resolved=population["heard_not_resolved"],
        unaddressed=sets["control"] - population["addressed"],
        fragmented=fragmented,
        fragmented_control=sets["control"] & fragmented,
        holdout_missed=sets["holdout"] & sets["missed"],
    )
    geometry = []
    for case, parts, event, tail in zip(
        rows, views["pause"], clock["pause"], tails["pause"], strict=True
    ):
        span = overlay._span(case, parts, event, tail, None)
        geometry.append(bool(span.get("covers")))
    return rows, sets, geometry


def _index(rows, geometry, records):
    # Use sets keyed by the original wave; a missing reading on the reverse
    # pass neither erases a risk nor creates another successful attempt.
    table = {}
    for gate in GATES:
        for wait in WAIT:
            passed = [set(), set()]
            by_reader = {
                k: {flag: set() for flag in _bits({}, False, (None, None))}
                for k in ARMS
            }
            for i, ((gates, read), case, covers) in enumerate(
                zip(records, rows, geometry, strict=True)
            ):
                enabled = gates[gate, wait]
                for s, yes in enumerate(enabled):
                    if yes:
                        passed[s].add(i)
                if not any(enabled):
                    continue
                for k, members in read.items():
                    result = [
                        v if on else None
                        for v, on in zip(members, enabled, strict=True)
                    ]
                    for flag, value in _bits(case, covers, result).items():
                        if value:
                            by_reader[k][flag].add(i)
            left, right = passed
            table[gate, wait] = (left | right, left & right, by_reader)
    return table


def _time(rows, events, ids, wait):
    # Signed, so that premature ends can never look like faster success.
    extra = 0 if wait == "immediate" else veto.TAIL
    samples = sorted(
        (events[i].closed_at + extra) * timing.F - rows[i]["end"] for i in ids
    )

    def p(percent):
        return samples[(percent * len(samples) - 1) // 100] / 16 if samples else None

    return dict(
        n=len(samples),
        early=sum(t < 0 for t in samples),
        p50=p(50),
        p95=p(95),
        p99=p(99),
    )


def _group(group, rows, events, table, complete):
    def summary(gate, wait):
        a, b, per_reader = table[gate, wait]
        ready = group & b
        return dict(
            either=len(group & a),
            both=len(ready),
            complete=len(ready & complete),
            audio_ms=_time(rows, events, ready, wait),
            readers={
                k: {flag: len(group & ids) for flag, ids in record.items()}
                for k, record in per_reader.items()
            },
        )

    return dict(
        n=len(group),
        gates={gate: {w: summary(gate, w) for w in WAIT} for gate in GATES},
    )


def report(cases, baseline, tape, views, clock, tails, readings, outcomes):
    """No labels are passed to the acoustic or voting functions."""
    try:
        previous = _frozen(
            cases, baseline, tape, views, clock, tails, readings, outcomes
        )
        records = _observe(tape, views, clock, tails, readings, outcomes)
        rows, groups, geometry = _fields(cases, baseline, views, clock, tails)
        complete = {i for i, c in enumerate(geometry) if c}
        table = _index(rows, geometry, records)
        result = dict(
            schema="nexa-synthetic-ft75-v1",
            profile="pause",
            unit="one_wave",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            repeats_are_independent=False,
            prior_totals_sha256=previous,
            tail_frames=veto.TAIL,
            pulse_horizon_frames=timing.WINDOW,
            frame_samples=timing.F,
            groups={
                k: _group(g, rows, clock["pause"], table, complete)
                for k, g in groups.items()
            },
        )
        require(len(encode(result)) < 6 << 20, "ft75_size")
        return result
    except BAD:
        raise Invalid("ft75_table") from None
