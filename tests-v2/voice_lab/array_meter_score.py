"""AR380-S. Discrete, simulated evidence clocks, never a publication decision.

In each panel, n includes excluded rows. Each counter in any_run is a union
of the corresponding *row-level predicate* within a mixture. Bins can thus
overlap across chronologies. Changes are relative to rotation 0, forward.
The producer authenticates the streams, masks and missing offset support.
"""

from collections import Counter
from itertools import product

import corpus
from experiment import expected_grid, require

_ORDERS = ("forward", "reverse")
_PROFILES = ("clear", "gain", "impact", "tie")
_RESERVE = ("gain", "equal", "opposite", "echo", "skew")
_CLEAR = ("clear_source", "clear_other", "clear_tie")
_STATES = (
    "unpublished",
    "multiple",
    "protected",
    "ambiguous",
    "clock_excluded",
    *_CLEAR,
)
_ROW = {"id", "profile", "order", "rotation", "group", "state", "clock"}
_CLOCK = {"winner", "at", "half", "complete", "base", "offsets"}
_SHIFTS = tuple(f"{side}{r}" for side, r in product(("early", "late"), range(4)))
_DELAYS = (0, 40, 80, 160, 320, 640)
_MAX_HALF = 112000 // 640
_WAIT_HALF = 2 * 4  # W, W+1, W+2, W+3
_BITS = ((1, "eligible"), (2, "one"), (4, "two"))
_VETO = (
    "shift_source_gained",
    "trim_source_gained",
    "late_vs_trim_source_gained",
    "shift_critical_lost",
    "trim_critical_lost",
    "shift_critical_unsupported",
    "trim_critical_unsupported",
    "delay_critical_lost",
    "strict_critical_lost",
)
_COUNTS = (
    "n",
    *_STATES,
    "clear",
    "incomplete_wave",
    "short_publication",
    "measured",
    "eligible",
    "one",
    "two",
    "critical",
    "vetoed",
    *_VETO,
    *(f"{state}_{bit}" for state in _CLEAR for bit in ("eligible", "one", "two")),
    "state_changed",
    "clear_gained",
    "clear_lost",
    "winner_changed",
    "at_changed",
    "half_changed",
    "complete_changed",
    "base_changed",
    "offsets_changed",
    "two_gained",
    "two_lost",
    *(
        f"{state}_two_{direction}"
        for state in _CLEAR
        for direction in ("gained", "lost")
    ),
)
_TIMING = (
    "inclusive",
    "strict",
    "tie",
    "lost",
    "strict_lost",
    "critical_lost",
    "strict_critical_lost",
)
_DIFF = ("compared", "changed", "gained", "lost", "source_gained", "critical_lost")
_OFFSET = (
    "n",
    "unsupported",
    "supported",
    "eligible",
    "one",
    "two",
    "critical",
    "critical_unsupported",
    *_DIFF,
)


def _validate(row, expected, reserve):
    require(
        type(row) is dict
        and row.keys() == _ROW
        and all(
            type(row[k]) is str for k in ("id", "profile", "order", "group", "state")
        )
        and type(row["rotation"]) is int
        and (row["id"], row["profile"], row["rotation"], row["order"], row["group"])
        == expected,
        "ar380_calendar",
    )
    state, c = row["state"], row["clock"]
    require(state in _STATES and (reserve or state != "clock_excluded"), "ar380_state")
    if state not in _CLEAR:
        require(c is None, "ar380_excluded")
        return
    require(
        type(c) is dict
        and c.keys() == _CLOCK
        and all(type(c[k]) is int for k in ("winner", "at", "half", "base"))
        and 0 <= c["winner"] < 4
        and c["at"] >= 0
        and type(c["complete"]) is bool
        and 0 < c["half"] - 2 * c["at"] <= _MAX_HALF
        and (c["complete"] or _margin(c) < 0),
        "ar380_clock",
    )
    winner = c["winner"]
    label = (
        "clear_tie"
        if row["profile"] == "tie"
        else "clear_source"
        if winner == 0
        else "clear_other"
    )
    require(state == label, "ar380_origin")
    offsets = c["offsets"]
    require(
        type(offsets) is dict
        and offsets.keys() == {"trim", *_SHIFTS} - {f"early{winner}", f"late{winner}"},
        "ar380_offsets",
    )
    valid = (0, 1) if _margin(c) < 0 else (0, 1, 3, 7)
    require(
        c["base"] in valid
        and all(v is None or (type(v) is int and v in valid) for v in offsets.values()),
        "ar380_mask",
    )


def _margin(c):
    # W is zero-based. The end of frame W+3 is four frames after W's start.
    return 40 * (c["half"] - 2 * c["at"] - _WAIT_HALF)


def _timing(flags, margin, critical):
    flags.add(("margin_ms", margin))
    for delay in _DELAYS:
        for name, ok in (
            ("inclusive", margin >= delay),
            ("strict", margin > delay),
            ("tie", margin == delay),
            ("lost", margin < delay),
            ("strict_lost", margin <= delay),
            ("critical_lost", critical and margin < delay),
            ("strict_critical_lost", critical and margin <= delay),
        ):
            if ok:
                flags.add(("delays", delay, name))
        if critical and margin < delay:
            flags.add("delay_critical_lost")
        if critical and margin <= delay:
            flags.add("strict_critical_lost")


def _compare(flags, name, old, new, source, critical, *, vs_trim=False):
    if old is None or new is None:
        return
    gained = old != 7 and new == 7
    lost = old == 7 and new != 7
    for key, ok in (
        ("compared", True),
        ("changed", old != new),
        ("gained", gained),
        ("lost", lost),
        ("source_gained", source and gained),
        ("critical_lost", critical and lost),
    ):
        if ok:
            flags.add((name, "vs_trim_" + key if vs_trim else key))
    kind = "trim" if name == "trim" else "shift"
    if source and gained:
        flags.add(("late_vs_trim" if vs_trim else kind) + "_source_gained")
    if critical and lost:
        flags.add(kind + "_critical_lost")


def _offsets(flags, c, source, critical):
    values = c["offsets"]
    for name, new in values.items():
        flags.add((name, "n"))
        if critical:
            flags.add((name, "critical"))
        if new is None:
            flags.add((name, "unsupported"))
            if critical:
                flags.add((name, "critical_unsupported"))
                flags.add(
                    "trim_critical_unsupported"
                    if name == "trim"
                    else "shift_critical_unsupported"
                )
            continue
        flags.add((name, "supported"))
        for bit, field in _BITS:
            if new & bit:
                flags.add((name, field))
        _compare(flags, name, c["base"], new, source, critical)
        if name.startswith("late"):
            _compare(flags, name, values["trim"], new, source, critical, vs_trim=True)


def _flags(row, first):
    state, c, start = row["state"], row["clock"], first["clock"]
    flags = {"n", state}
    if state != first["state"]:
        flags.add("state_changed")
    if (start is None) != (c is None):
        flags.add("clear_lost" if c is None else "clear_gained")
    if start is not None and c is not None:
        for key in ("winner", "at", "half", "complete", "base", "offsets"):
            if start[key] != c[key]:
                flags.add(key + "_changed")
    was = start is not None and start["base"] == 7
    now = c is not None and c["base"] == 7
    if was != now:
        flags.add("two_lost" if was else "two_gained")
    if was and (not now or state != first["state"]):
        flags.add(first["state"] + "_two_lost")
    if now and (not was or state != first["state"]):
        flags.add(state + "_two_gained")
    if c is None:
        return flags
    flags.add("clear")
    if not c["complete"]:
        flags.add("incomplete_wave")
        return flags
    flags.add("measured")
    margin = _margin(c)
    if margin < 0:
        flags.add("short_publication")
    for bit, field in _BITS:
        if c["base"] & bit:
            flags.update((field, f"{state}_{field}"))
    critical = now and state == "clear_other" and row["group"] == "off_here"
    if critical:
        flags.add("critical")
    if now:
        _timing(flags, margin, critical)
    _offsets(flags, c, state == "clear_source", critical)
    if not flags.isdisjoint(_VETO):
        flags.add("vetoed")
    return flags


def _panel(counts):
    return {
        **{name: counts[name] for name in _COUNTS},
        "margin_ms": {
            str(m): counts["margin_ms", m]
            for m in range(0, (_MAX_HALF - _WAIT_HALF + 1) * 40, 40)
        },
        "delays": {
            str(ms): {key: counts["delays", ms, key] for key in _TIMING}
            for ms in _DELAYS
        },
        "offsets": {
            name: {
                **{key: counts[name, key] for key in _OFFSET},
                **(
                    {"vs_trim_" + key: counts[name, "vs_trim_" + key] for key in _DIFF}
                    if name.startswith("late")
                    else {}
                ),
            }
            for name in ("trim", *_SHIFTS)
        },
    }


def _table(counts):
    return {
        profile: {g: _panel(v) for g, v in groups.items()}
        for profile, groups in counts.items()
    }


def _add(counts, profile, group, flags):
    groups = ("all", "request", group) if group == "off_here" else ("all", group)
    for p in ("all", profile):
        table = counts.setdefault(p, {})
        for g in groups:
            table.setdefault(g, Counter()).update(flags)


def report(rows, *, reserve=False):
    """Count all runs and within-mixture unions, including abstentions.

    'two' is the two-rival bit. Clock shifts compare supported masks only.
    Chronology changes include a previously clear publication disappearing.
    'critical' denotes off_here with an original clear_other two-rival vote.
    margin_ms is the exclusive close minus the end of W+3. Delay losses
    use the original two-rival vote as denominator. A tie is available only
    in the inclusive scenario. No delay is applied to the actual simulation.
    Trim keeps alignment but shortens history. Only late offsets compare
    against both trim and base. Missing support never implies a lost vote.
    Veto counts are non-disjoint numbers of mixtures, not trials or people.
    """
    require(
        type(reserve) is bool
        and type(rows) is list
        and len(rows) == (11200 if reserve else 1392),
        "ar380_size",
    )
    split = "holdout" if reserve else "tune"
    phrases = corpus.phrases(split)
    keys = sorted(expected_grid(split, phrases, range(4 if reserve else 1)))
    profiles = _RESERVE if reserve else _PROFILES
    runs = tuple(product(range(4 if reserve else 1), _ORDERS))
    total, union, by_run = {}, {}, {f"{r}_{o}": {} for r, o in runs}
    require(len(keys) * len(profiles) * len(runs) == len(rows), "ar380_size")
    for i, (key, profile) in enumerate(product(keys, profiles)):
        item = int(key.split("-")[2])
        group = "control" if phrases[item][1] == "none" else "request"
        if not reserve and item == 1:
            group = "off_here"
        first = rows[i * len(runs)]
        combined = set()
        for j, (rotation, order) in enumerate(runs):
            row = rows[i * len(runs) + j]
            _validate(row, (key, profile, rotation, order, group), reserve)
            flags = _flags(row, first)
            combined.update(flags)
            _add(total, profile, group, flags)
            _add(by_run[f"{rotation}_{order}"], profile, group, flags)
        _add(union, profile, group, combined)
    overall = union["all"]["all"]
    return dict(
        chronologies=_table(total),
        any_run=_table(union),
        by_run={k: _table(v) for k, v in by_run.items()},
        veto={k: overall[k] for k in _VETO if overall[k]},
    )
