"""LP200-S. Paired native crops, one synthetic suite, reader and pass.

The caller authenticates positions, group membership, geometry, readings and
inert WT102 observations. Both crops exist. Neither their closure nor decoder
EOS is known. Proposals carry no permission or evidence of execution.
A required veto is normal. Losing it on a still accepted proposal is a risk.
"""

from collections import defaultdict

from experiment import require
import onset_evidence as ft97
import resume_counts as counts

_VIEWS = ("current", "candidate")
_LIMIT = max(ft97.COUNTS.values())
_HITS = ("exact", "full", "named_values_full", "qualified_full")
_REQUEST_HITS = _HITS + (
    "initial_nexa_correct",
    "named_intent",
    "named_values",
    "qualified",
)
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
    # Lexical exactness does not constrain the router's own name recognition.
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
        request = "request" in tags
        pair = {v: _events(cells[v], request) for v in _VIEWS}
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
            groups[tag].append((request, pair))
    return groups


def _panel(entries):
    # The same panel can mix requests and named controls. Keep the slot's
    # role for the veto without adding it to the per-view observation.
    rows = [pair for _, pair in entries]
    panel = {v: counts._totals(rows, v) for v in _VIEWS}
    paired = counts._paired(rows, panel, *_VIEWS)
    # Count each position once per reason, including simultaneous risk swaps.
    new = resolved = lost = veto = higher = lower = rise = fall = 0
    lost_required = gained_required = 0
    for request, pair in entries:
        a, b = pair.values()
        # A correction to a query can drop the raw bit with the proposal.
        # A matching FT58 device proposal still requires a veto. The compact
        # observations cannot show that two accepted routes were identical.
        both = a["accepted_named_proposal"] == b["accepted_named_proposal"] == 1
        lost_veto = both and a["veto_required"] > b["veto_required"]
        gained_veto = both and a["veto_required"] < b["veto_required"]
        lost_required += lost_veto
        gained_required += gained_veto
        risk = lost_veto or any(a[k] < b[k] for k in _RISKS)
        hits = _REQUEST_HITS if request else _HITS
        loss = any(a[k] > b[k] for k in hits)
        new += risk
        resolved += gained_veto or any(a[k] > b[k] for k in _RISKS)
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
        lost_required_veto_rows=lost_required,
        gained_required_veto_rows=gained_required,
        new_risk_rows=new,
        resolved_risk_rows=resolved,
        lost_hit_rows=lost,
        veto_rows=veto,
    )
    return panel


def report(rows):
    """Group WER uses total words. Veto uses unrounded changes at each slot.

    Required-veto losses and gains count only slots with accepted named
    proposals on both sides. A resolved risk counts a removed risk flag
    even if another risk remains or appears at the same position.
    """
    groups = {name: _panel(pairs) for name, pairs in _groups(rows).items()}
    veto_rows = groups["all"]["paired"]["veto_rows"]
    return dict(n=len(rows), groups=groups, veto_rows=veto_rows, veto=bool(veto_rows))
