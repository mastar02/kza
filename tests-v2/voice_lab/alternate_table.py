"""FT77. Descriptive transfer of the frozen first-pause decisions to VD54.

The two syntheses agree byte for byte. Each reader's two ASR traversals
still vote separately. A mismatch in one traversal cannot cancel a risk.
"""

import delivery_causal_table as causal
from experiment import Invalid, require
from hybrid_run import encode, sha
import voice_design_adapter as bank
from voice_design_capture import BAD
import voice_design_matrix as matrix
from voice_design_mix import PROFILES

GATES = ("closed", "ipa", "stable")
HALF = 240


def _bind(slot, expected, order, profile, parts, event, tail):
    case, sequence, condition, wave, marks = slot
    require(
        sequence == order
        and encode(case) == encode(expected)
        and condition == profile == marks["profile"]
        and (
            event is None
            or (
                event.primary is event.bank is event.probe is None
                and event.pulse_at() is None
            )
        ),
        "ft77_slot",
    )
    # Desktop is the simulated origin, including the cases that name it.
    row = dict(
        case,
        room="escritorio",
        control=None if case["request"] else case["family"],
        profile=profile,
    )
    if wave is None:
        require(
            marks["status"] != "ok" and not parts and event is tail is None,
            "ft77_unavailable",
        )
        return row, False, False

    a, b, c, d = (marks[k] for k in ("onset", "active_onset", "active_end", "end"))
    require(
        marks["status"] == "ok"
        and all(type(k) is int for k in (a, b, c, d))
        and 0 <= a <= b < c <= d <= wave.size == marks["samples"],
        "ft77_bounds",
    )
    row.update(onset=a, end=d)
    span = causal.overlay._span(row, parts, event, tail, None)
    active = bool(span and parts[0]["start"] <= b and parts[0]["end"] >= c)
    return row, bool(span.get("covers")), active


def _groups(rows, parts):
    def select(predicate):
        return {i for i, r in enumerate(rows) if predicate(r)}

    all_ids = set(range(HALF))
    request = select(lambda r: r["request"])
    controls = all_ids - request
    groups = dict(
        all=all_ids,
        request=request,
        control=controls,
        reference=select(lambda r: r["cohort"] == "reference"),
        variant=select(lambda r: r["cohort"] == "variant"),
        unavailable=select(lambda r: "end" not in r),
        fragmented={i for i, p in enumerate(parts) if len(p) > 1},
        off_literal=select(lambda r: r["cohort"] == "reference" and r["goal"] == "f02"),
        desk_off_literal=select(
            lambda r: r["cohort"] == "reference" and r["goal"] == "f04"
        ),
    )
    require(
        len(rows) == len(parts) == HALF
        and len(request) == len(controls) == 120
        and len(groups["unavailable"]) == 4
        and len(groups["reference"]) == 48
        and len(groups["off_literal"]) == len(groups["desk_off_literal"]) == 4,
        "ft77_volume",
    )
    for field in ("profile", "voice", "split"):
        for k in sorted({r[field] for r in rows}):
            ids = {i for i, r in enumerate(rows) if r[field] == k}
            for group in ("request", "control"):
                groups[f"{field}/{k}/{group}"] = ids & groups[group]
    for i in all_ids:
        r = rows[i]
        key = f"goal/{r['goal']}" if i in request else f"control/{r['family']}"
        groups.setdefault(key, set()).add(i)
    return groups


def _summary(ids, table, rows, events, complete, active):
    def cell(gate, wait):
        any_pass, both, arms = table[gate, wait]
        eligible = ids & both
        return dict(
            either=len(ids & any_pass),
            both=len(eligible),
            complete=len(eligible & complete),
            active=len(eligible & active),
            audio_ms=causal._time(rows, events, eligible, wait),
            readers={
                name: {flag: len(indices & ids) for flag, indices in flags.items()}
                for name, flags in arms.items()
            },
        )

    return dict(
        scheduled=len(ids),
        available=sum("end" in rows[i] for i in ids),
        gates={g: {w: cell(g, w) for w in causal.WAIT} for g in GATES},
    )


def _score(slots, order, views, clock, tails, records):
    grid = [(c, p) for c in matrix.cases() for p in PROFILES]
    columns = zip(slots, grid, views, clock, tails, strict=True)
    rows, geometry, activity = zip(
        *(
            _bind(slot, c, order, p, parts, e, t)
            for slot, (c, p), parts, e, t in columns
        ),
        strict=True,
    )
    groups = _groups(rows, views)
    # Use the same per-wave counts and criterion as FT75. We never
    # report pulse-based arms here, since VD54 provides no such pulses.
    index = causal._index(rows, geometry, records)
    complete = {i for i, c in enumerate(geometry) if c}
    active = {i for i, c in enumerate(activity) if c}
    require(complete <= active, "ft77_support")
    return {
        k: _summary(ids, index, rows, clock, complete, active)
        for k, ids in groups.items()
    }


def report(slots, tape, views, clock, tails, readings, outcomes):
    """Compute proposals before binding any references, including failed slots."""
    try:
        require(
            bank.SLOTS == 2 * HALF == len(slots)
            and type(tape) is dict
            and list(tape) == [str(i) for i in range(bank.SLOTS)]
            and all(
                type(col) is dict
                and col.keys() == {"pause"}
                and len(col["pause"]) == bank.SLOTS
                for col in (views, clock, tails)
            ),
            "ft77_grid",
        )
        records = causal._observe(tape, views, clock, tails, readings, outcomes)
        require(records[:HALF] == records[HALF:], "ft77_mirror")
        tables = []
        seals = {}
        for i, order in enumerate(bank.ORDERS):
            half = slice(i * HALF, (i + 1) * HALF)
            groups = _score(
                slots[half],
                order,
                views["pause"][half],
                clock["pause"][half],
                tails["pause"][half],
                records[half],
            )
            tables.append(groups)
            seals[order] = sha(encode(groups))
        require(len(seals) == 2 and len(set(seals.values())) == 1, "ft77_repeat")
        result = dict(
            schema="nexa-synthetic-ft77-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            repeats_are_independent=False,
            wake_pulses_measured=False,
            unit="scheduled_voice_mix",
            scheduled_per_synthesis=HALF,
            profile="pause",
            tail_frames=causal.veto.TAIL,
            frame_samples=causal.timing.F,
            synthesis_digests=seals,
            groups=tables[0],
        )
        require(len(encode(result)) < 6 << 20, "ft77_size")
        return result
    except BAD:
        raise Invalid("ft77_table") from None
