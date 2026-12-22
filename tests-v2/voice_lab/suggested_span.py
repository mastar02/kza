"""HV344-S. Aggregate hint overlap on an already authenticated FA1 bank.

Overlap is lexical evidence only. It cannot identify the source of a word,
an intended command or permission to act. Each contrast toggles hotwords
on the very same cut with fixed padding and VAD. Controls can overlap across
groups. First-cut suppression never promotes a later cut to first.
"""

import re
import unicodedata

from experiment import Invalid, require
import factor_score as fa
import recognize


def _tokens(text):
    folded = unicodedata.normalize("NFD", text).casefold().replace("\u0301", "")
    return tuple(re.findall("[a-z0-9]+", folded))


_HINT = _tokens(recognize.HINTS)
_INDEX = {word: i for i, word in enumerate(_HINT)}
FLAGS = (
    "span3",
    "span5",
    "span9",
    "span13",
    "identical",
    "dense",
    "named_dense",
    "named_off",
    "named_off_dense",
)
_COUNTS = ("accepted", "exact_text", "initial_nexa", "exposed", "has_name", *FLAGS)


def _flags(text):
    words = _tokens(text)
    longest = run = 0
    previous = None
    for word in words:
        index = _INDEX.get(word)
        if index is None:
            run = 0
        elif previous is not None and index == previous + 1:
            run += 1
        else:
            run = 1
        previous = index
        longest = max(longest, run)

    unique = set(words)
    present = len(unique.intersection(_INDEX))
    dense = present >= 5 and 5 * present >= 4 * len(unique)
    # Token presence anywhere, including quotations and negations. FA1's
    # separate initial_nexa and exposed fields retain their own definitions.
    named = "nexa" in unique
    off = (
        named
        and not unique.isdisjoint(("apaga", "apagame", "apagar"))
        and not unique.isdisjoint(("luz", "luces"))
    )
    return dict(
        has_name=named,
        span3=longest >= 3,
        span5=longest >= 5,
        span9=longest >= 9,
        span13=longest == 13,
        identical=words == _HINT,
        dense=dense,
        named_dense=named and dense,
        named_off=off,
        named_off_dense=off and dense,
    )


def _view(grid, readings, index):
    rows = {}
    for key, cuts in readings.items():
        projected = []
        for cut, slots in zip(grid[key], cuts, strict=True):
            row = []
            for cell, slot in zip(fa.CELLS, slots, strict=True):
                accepted = slot[0]["accepted"]
                text = cut[cell]["text"] if index == 1 or accepted else ""
                row.append(dict(slot[index], accepted=accepted, **_flags(text)))
            projected.append(row)
        if projected:
            for i, first in enumerate(projected[0]):
                first["later_exposed"] = any(c[i]["exposed"] for c in projected[1:])
                first["any_exposed"] = first["exposed"] or first["later_exposed"]
        rows[key] = projected
    return rows


def _suppress(column, flag):
    # First-cut exposure and wave exposure differ when a later cut also
    # exposes the control. Only the flagged first cut is removed here.
    return dict(
        exact_lost=sum(r[flag] and r["exact_text"] for r in column),
        exposed_removed=sum(r[flag] and r["exposed"] for r in column),
        exposed_remaining=sum(not r[flag] and r["exposed"] for r in column),
        any_exposed_remaining=sum(
            r["later_exposed"] or (not r[flag] and r["exposed"]) for r in column
        ),
    )


def _counts(rows, *, first):
    fields = (*_COUNTS, "any_exposed") if first else _COUNTS
    cells = {}
    for i, code in enumerate(fa.CELLS):
        column = [row[i] for row in rows]
        counts = {field: sum(r[field] for r in column) for field in fields}
        if first:
            counts["suppress"] = {flag: _suppress(column, flag) for flag in FLAGS}
        cells[code] = dict(n=len(rows), **counts)
    pairs = {}
    for i in range(0, 8, 2):
        pair = f"{fa.CELLS[i]}_{fa.CELLS[i+1]}"
        pairs[pair] = {
            field: dict(
                gained=sum(row[i + 1][field] and not row[i][field] for row in rows),
                lost=sum(row[i][field] and not row[i + 1][field] for row in rows),
            )
            for field in fields
        }
    return dict(cells=cells, pairs=pairs)


def report(cases, grid):
    """Return integer counters only. Cases and cuts follow the verified FA1 order."""
    try:
        fa.si._manifest(cases)
        require(
            all(
                type(k) is str and c.get("room", "escritorio") == "escritorio"
                for k, c in cases.items()
            ),
            "fa1_manifest",
        )
        require(len(_INDEX) == len(_HINT) == 13, "hv344_hint")
        readings = fa._readings(cases, grid)
        groups = fa._groups(cases)
        # FA1 carries the exact script, not a journey goal or a join by position.
        groups["off_literal"] = [
            k for k in groups["off_here"] if cases[k]["text"] == "Nexa, apagá la luz"
        ]
    except (Invalid, LookupError, AttributeError, TypeError, ValueError, OverflowError):
        raise ValueError("hv344_inputs") from None
    result = {
        group: dict(coverage=fa._coverage(keys, cases, readings))
        for group, keys in groups.items()
    }
    for index, name in enumerate(("raw", "filtered"), 1):
        view = _view(grid, readings, index)
        for group, keys in groups.items():
            result[group][name] = dict(
                first=_counts([view[k][0] for k in keys if view[k]], first=True),
                clips=_counts([row for k in keys for row in view[k]], first=False),
            )
    return result
