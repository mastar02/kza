"""HF211-S. Same-span comparisons for one synthetic policy, bed, reader and pass.

The caller authenticates intervals and references. Each row is an additional
offer, so even an empty transcription on a control counts as exposure. Neither
the comparisons nor their vetoes authorize an action.
"""

import edge_outcomes as scoring
from experiment import require
import onset_evidence as ft97

_FILTERS = ("web1", "sp12")


def report(rows):
    """Keep both filtered readings paired with raw at each original slot."""
    limit = ft97.COUNTS["vd54"]
    require(type(rows) is tuple and len(rows) <= limit, "hf211_rows")
    pairs = {name: [] for name in _FILTERS}
    for row in rows:
        require(type(row) is tuple and len(row) == 3, "hf211_row")
        i, tags, cells = row
        require(type(i) is int and 0 <= i < limit, "hf211_slot")
        require(
            type(cells) is dict
            and cells.keys() == {"raw", *_FILTERS}
            and all(type(k) is str for k in cells),
            "hf211_views",
        )
        for name in _FILTERS:
            pair = dict(current=cells["raw"], candidate=cells[name])
            pairs[name].append((i, tags, pair))

    # LP200 checks order, role, all counters and fixed reference fields
    # against raw. The two filters may observe a rival that raw did not.
    panels = {
        name: scoring.report(tuple(values)) if values else None
        for name, values in pairs.items()
    }
    exposed, cuts = [], []
    for i, tags, cells in rows:
        require(len({c["full"] for c in cells.values()}) == 1, "hf211_coverage")
        rivals = {
            c["rival_to_nexa"] for c in cells.values() if c["named_without_address"]
        }
        require(len(rivals) <= 1, "hf211_reference")
        if "control" in tags:
            exposed.append(i)
        if not cells["raw"]["full"]:
            cuts.append(i)

    return dict(
        n=len(rows),
        control_exposure=exposed,
        nominal_cut=cuts,
        **panels,
        veto=bool(exposed or cuts)
        or any(p["veto"] for p in panels.values() if p is not None),
    )
