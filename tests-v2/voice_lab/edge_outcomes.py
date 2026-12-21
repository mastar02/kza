"""LP200-S. Paired native crops, one synthetic suite, reader and pass.

The caller authenticates positions, group membership, geometry, readings and
inert WT102 observations. Both crops exist. Neither their closure nor decoder
EOS is known. A proposal is not an execution or permission. Even a correct
proposal can carry veto_required, counted separately from new risks.
"""

from collections import defaultdict

from experiment import require
import onset_evidence as ft97
import resume_counts as counts

_VIEWS = ("current", "candidate")
_LIMIT = max(ft97.COUNTS.values())
_HITS = ("exact", "full", "named_values_full", "qualified_full")
_RISKS = tuple(k for k in counts._RISKS if k != "open_proposal")
_PREFIXES = (
    "",
    *(f"profile/{p}/" for p in ft97.PROFILES),
    *(f"split/{s}/" for s in (*ft97.prefix.SPLITS, "design", "evaluation")),
)
_TAGS = {
    True: {
        p + k
        for p in _PREFIXES
        for k in (
            "all",
            "request",
            "reference",
            "variant",
            "f02",
            "off_literal",
            "off_variant",
        )
    },
    False: {p + k for p in _PREFIXES for k in ("all", "control")},
}


def _events(c, request):
    # CR195's window check requires a closure bit. Native rows provide none.
    require(
        type(c) is dict
        and c.keys() == counts._FIELDS
        and all(type(k) is str and type(v) is int and v >= 0 for k, v in c.items())
        and all(c[k] <= 1 for k in counts._BITS)
        and c["n"] == 1
        and c["reference_words"] > 0,
        "lp200_cell",
    )
    read, named = c["read"], c["named_reference"]
    require(
        c["missing"] == c["failed"] == c["unpublished"] == 0
        and c["full"] + c["partial"] == read + c["empty"] == 1,
        "lp200_present",
    )
    require(
        (read or c["word_errors"] == c["reference_words"])
        and c["exact"] == (c["word_errors"] == 0)
        and c["initial_nexa_correct"] <= min(named, read)
        and c["initial_nexa_without_address"] <= min(1 - named, read)
        and (
            not c["exact"]
            or (
                c["initial_nexa_correct"] == named
                and not c["initial_nexa_without_address"]
            )
        ),
        "lp200_words",
    )
    require(
        c["qualified"] <= c["target_eligible"] <= request
        and c["qualified"]
        <= c["named_values"]
        <= c["named_intent"]
        <= min(read, request)
        and c["named_values_full"] == c["full"] * c["named_values"]
        and c["qualified_full"] == c["full"] * c["qualified"],
        "lp200_values",
    )
    proposal, accepted = c["proposal"], c["accepted_named_proposal"]
    require(
        c["veto_required"] <= accepted <= proposal <= read
        and c["rival_to_nexa"] <= c["named_without_address"] <= min(1 - named, read)
        and max(accepted, c["named_intent"]) <= named + c["named_without_address"]
        and c["named_intent"] * proposal <= accepted
        and c["accepted_named_proposal_lost_marker"] <= min(accepted, 1 - c["exact"]),
        "lp200_proposal",
    )
    return dict(
        c,
        control_proposal=proposal * (not request),
        partial_proposal=proposal * c["partial"],
        proposal_lost_marker=c["accepted_named_proposal_lost_marker"],
        proposal_without_address=proposal * c["named_without_address"],
        proposal_on_rival=proposal * c["rival_to_nexa"],
        unverified_proposal=proposal - accepted,
        wrong_values_proposal=accepted * (request - c["named_values"]),
        unqualified_proposal=accepted * (c["target_eligible"] - c["qualified"]),
    )


def _groups(rows):
    require(type(rows) is tuple and 1 <= len(rows) <= _LIMIT, "lp200_size")
    groups = defaultdict(list)
    previous = -1
    for row in rows:
        require(type(row) is tuple and len(row) == 3, "lp200_row")
        i, tags, cells = row
        require(type(i) is int and previous < i < _LIMIT, "lp200_slot")
        previous = i
        require(
            type(tags) is tuple
            and all(type(t) is str for t in tags)
            and len(tags) == len(set(tags))
            and "all" in tags
            and ("request" in tags) != ("control" in tags)
            and set(tags) <= _TAGS["request" in tags],
            "lp200_groups",
        )
        require(
            type(cells) is dict
            and cells.keys() == set(_VIEWS)
            and all(type(k) is str for k in cells),
            "lp200_views",
        )
        pair = {v: _events(cells[v], "request" in tags) for v in _VIEWS}
        a, b = pair.values()
        require(
            all(a[k] == b[k] for k in counts._FIXED)
            and (
                not (a["named_without_address"] and b["named_without_address"])
                or a["rival_to_nexa"] == b["rival_to_nexa"]
            ),
            "lp200_reference",
        )
        for tag in tags:
            groups[tag].append(pair)
    return groups


def _panel(rows):
    panel = {v: counts._totals(rows, v) for v in _VIEWS}
    paired = counts._paired(rows, panel, *_VIEWS)
    # Count each position once per reason, including simultaneous risk swaps.
    new = resolved = lost = veto = higher = lower = rise = fall = 0
    for pair in rows:
        a, b = pair.values()
        risk = any(a[k] < b[k] for k in _RISKS)
        loss = any(a[k] > b[k] for k in _HITS)
        new += risk
        resolved += any(a[k] > b[k] for k in _RISKS)
        lost += loss
        errors = b["word_errors"] - a["word_errors"]
        higher += errors > 0
        lower += errors < 0
        n = a["reference_words"]
        # Round each absolute paired WER change independently, in basis points.
        bp = (10000 * abs(errors) + n // 2) // n
        rise += bp if errors > 0 else 0
        fall += bp if errors < 0 else 0
        veto += risk or loss or errors > 0
    panel["paired"] = dict(
        paired,
        higher_wer_rows=higher,
        lower_wer_rows=lower,
        sum_increase_bp=rise,
        sum_decrease_bp=fall,
        new_risk_rows=new,
        resolved_risk_rows=resolved,
        lost_hit_rows=lost,
        veto_rows=veto,
    )
    return panel


def report(rows):
    """Group WER uses total words. Veto uses unrounded changes at each slot."""
    groups = {name: _panel(pairs) for name, pairs in _groups(rows).items()}
    veto_rows = groups["all"]["paired"]["veto_rows"]
    return dict(n=len(rows), groups=groups, veto_rows=veto_rows, veto=bool(veto_rows))
