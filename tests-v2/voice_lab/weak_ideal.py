"""NV696. Optimistic bound for a zero-delay synthetic phonetic verifier."""

import re

from experiment import require
import segmental_ba1 as ba1


def _check(cases, first, pins):
    ba1.journey.score._population(cases)
    require(
        all(type(d) is dict and d.keys() == cases.keys() for d in (first, pins)),
        "nv696_rows",
    )
    require(
        all(type(p) is str and re.fullmatch("[0-9a-f]{64}", p) for p in pins.values())
        and len(set(pins.values())) == len(cases),
        "nv696_pcm",
    )
    for key, case in cases.items():
        row = first[key]
        require(type(row) is dict and row.keys() == set(ba1.ARMS), "nv696_row")
        frames = case["samples"] // ba1.grid.FRAME
        # P12 needs 12 frames. WN4 closes at index f + 15, i.e. tick f + 16.
        for arm, lower in (("p12", 12), ("segmental", 16)):
            tick = row[arm]
            require(
                tick is None or type(tick) is int and lower <= tick <= frames,
                "nv696_tick",
            )
        ticks = (row["p12"], row["segmental"])
        earliest = min((t for t in ticks if t is not None), default=None)
        require(
            type(row["union"]) is type(earliest) and row["union"] == earliest,
            "nv696_union",
        )


def summarize(cases, first, pins) -> dict:
    """Score one authenticated BA1 pass. The driver binds PCM and window hashes.

    Only this upper bound can use labels to suppress all but useful proposals.
    The raw report retains every exposure. Continuing permits a synthetic
    measurement only, with neither independent validation nor promotion.
    """
    _check(cases, first, pins)
    raw = ba1._summarize(cases, first, pins)
    # Timely union minus timely P12 also excludes proposals behind an early P12.
    recovered = (
        ba1.grid._states(cases, "union", cases, first)["timely"]
        - ba1.grid._states(cases, "p12", cases, first)["timely"]
    )
    selected = {}
    for key, case in cases.items():
        row = first[key]
        if case["request"] and key in recovered:
            selected[key] = row
        else:
            selected[key] = dict(p12=row["p12"], segmental=None, union=row["p12"])
    ideal = ba1._summarize(cases, selected, pins)

    # WK266-A already requires off gains per applicable split and a holdout
    # request gain. Room-off counts there, but cannot stand in for F02.
    blockers = list(ideal["blockers"]["union"])
    if not ideal["groups"]["f02"]["union"]["timely_gained"]:
        blockers.append("no_f02_gain")
    return dict(
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        raw=raw,
        ideal=ideal,
        blockers=blockers,
        continue_verifier=not blockers,
    )
