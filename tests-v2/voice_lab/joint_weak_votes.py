"""NV717. Synthetic vote diagnostics for one pass, without policy decisions."""

from typing import get_args

import adapt_grid
from experiment import Invalid, require
from function_journey_types import Control
import segmental_grid as grid

_BINS = tuple(f"{i:03b}" for i in range(8))
_CONTROLS = {
    "ba1": get_args(Control),
    "hf2": grid.adapt_score.CONTROLS,
    "wn4": tuple(r for r in grid.wn4.ROLES if r != "direct"),
}


def _groups(name, cases):
    roles = _CONTROLS[name]
    extra = ("off_tune", "off_holdout", "f02_holdout") if name == "ba1" else ()
    scopes = {k: set() for k in ("requests", "off", "controls", *extra, *roles)}
    for key, c in cases.items():
        if name == "ba1":
            request, role = c["request"], c["control"]
            require(type(request) is bool, "nv717_role")
            off = request and c["expected"] in ("off", "room_off")
            if off:
                scopes["off_" + c["split"]].add(key)
            if request and c["split"] == "holdout" and c["goal"] == "f02":
                scopes["f02_holdout"].add(key)
        else:
            role = c["role"]
            request = role == ("request" if name == "hf2" else "direct")
            off = request and c["family"] == "off"
        if request:
            scopes["requests"].add(key)
            if off:
                scopes["off"].add(key)
        else:
            require(role in roles, "nv717_role")
            scopes["controls"].add(key)
            scopes[role].add(key)
    return {"all": set(cases), **scopes}


def _observations(rows):
    hits, masks = {}, {}
    for key, row in rows.items():
        tick, votes, first = row["tick"], row["votes"], row["first"]
        require(
            (tick is None and votes is None)
            or (
                tick is not None
                and type(votes) is tuple
                and len(votes) == 3
                and all(type(v) is bool for v in votes)
            ),
            "nv717_votes",
        )
        p12, final = first["p12"], first["segmental"]
        require(
            all(
                t is None or type(t) is int and t > 0
                for t in (tick, p12, final, first["union"])
            )
            and (tick is None or p12 is None or tick < p12)
            and first == grid._first(p12, final)
            and (final is None or tick is not None and all(votes) and final >= tick),
            "nv717_clock",
        )
        if votes is not None:
            masks[key] = "".join("1" if v else "0" for v in votes)
        hits[key] = dict(first, instant=grid._first(p12, tick)["union"])
    return hits, masks


def summarize(name, cases, rows) -> dict:
    """Count each wave once per group. Bits are original, augmented, IPA.

    A 000 vote requires a real proposal. Absent proposals count only in n.
    Potential assumes acceptance at closure without delay. Completed counts
    unanimous results that fit in the wave, even if P12 crossed first. Recovery
    uses the final union; delay can move a premature closure into the window.
    The caller binds and verifies the inventories and measures elapsed time.
    """
    require(
        type(name) is str
        and name in _CONTROLS
        and type(cases) is type(rows) is dict
        and cases
        and cases.keys() == rows.keys(),
        "nv717_rows",
    )
    try:
        groups = _groups(name, cases)
        hits, masks = _observations(rows)

        def timely(arm):
            return adapt_grid._states(cases, arm, cases, hits)["timely"]

        missed = groups["requests"] - timely("p12")
        potential = missed & timely("instant")
        recovered = missed & timely("union")
        controls = groups["controls"]
        added = {
            k
            for k in controls
            if hits[k]["p12"] is None and hits[k]["union"] is not None
        }
        advanced = {
            k
            for k in controls
            if hits[k]["p12"] is not None and hits[k]["union"] < hits[k]["p12"]
        }
        completed = {k for k, h in hits.items() if h["segmental"] is not None}

        def votes(keys):
            counts = dict.fromkeys(_BINS, 0)
            for k in keys:
                counts[masks[k]] += 1
            return counts

        return {
            group: dict(
                n=len(keys),
                proposed=len(keys & masks.keys()),
                votes=votes(keys & masks.keys()),
                potential=len(keys & potential),
                potential_votes=votes(keys & potential),
                completed=len(keys & completed),
                recovered=len(keys & recovered),
                control_added=len(keys & added),
                control_advanced=len(keys & advanced),
            )
            for group, keys in groups.items()
        }
    except (KeyError, TypeError):
        raise Invalid("nv717_structure") from None
