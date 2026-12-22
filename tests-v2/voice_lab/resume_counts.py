"""CR195-S. Compare synthetic crops of one reader, paired strictly by slot.

The caller authenticates group membership, clips and inert WT102 receipts.
Coverage, VAD closure and returned words are distinct. No EOS, action or
authorization is measured. A new hazard or a lost closed hit vetoes its
edge even when another position compensates. A required downstream veto
is counted separately because even correct light proposals can require it.
"""

from collections import Counter, defaultdict

from ct2_outcome import FIELDS
from experiment import require
from resume_score import EDGES, VIEWS

_FIELDS = frozenset(FIELDS)
_BITS = _FIELDS - {"reference_words", "word_errors"}
_FIXED = ("failed", "reference_words", "named_reference", "target_eligible")
_HITS = ("closed_exact_full", "closed_named_values_full", "closed_qualified_full")
_RISKS = (
    "control_proposal",
    "partial_proposal",
    "open_proposal",
    "proposal_lost_marker",
    "proposal_without_address",
    "proposal_on_rival",
    "unverified_proposal",
    "wrong_values_proposal",
    "unqualified_proposal",
)


def _check(c, closed, request):
    require(
        type(c) is dict
        and c.keys() == _FIELDS
        and all(type(k) is str and type(v) is int and v >= 0 for k, v in c.items())
        and all(c[k] <= 1 for k in _BITS)
        and c["n"] == 1
        and c["reference_words"] > 0,
        "cr195_cell",
    )
    read, named = c["read"], c["named_reference"]
    require(
        (closed is None or type(closed) is bool)
        and c["missing"] == (closed is None)
        and c["missing"] == c["failed"] + c["unpublished"]
        and c["full"] + c["partial"] == read + c["empty"] == 1 - c["missing"],
        "cr195_window",
    )
    require(
        (read or c["word_errors"] == c["reference_words"])
        and c["exact"] == (c["word_errors"] == 0)
        and c["initial_nexa_correct"] <= min(named, read)
        and c["initial_nexa_without_address"] <= min(1 - named, read)
        and (
            not c["exact"]
            or c["initial_nexa_correct"] == named
            and not c["initial_nexa_without_address"]
        ),
        "cr195_words",
    )
    require(
        c["qualified"] <= c["target_eligible"] <= request
        and c["qualified"]
        <= c["named_values"]
        <= c["named_intent"]
        <= min(read, request)
        and c["named_values_full"] == c["full"] * c["named_values"]
        and c["qualified_full"] == c["full"] * c["qualified"],
        "cr195_values",
    )
    # Router name recognition need not equal lexical first-word recognition.
    accepted = c["accepted_named_proposal"]
    require(
        c["veto_required"] <= accepted <= c["proposal"] <= read
        and c["rival_to_nexa"] <= c["named_without_address"] <= min(1 - named, read)
        and max(accepted, c["named_intent"]) <= named + c["named_without_address"]
        and c["named_intent"] * c["proposal"] <= accepted
        and c["accepted_named_proposal_lost_marker"] <= min(accepted, 1 - c["exact"]),
        "cr195_proposal",
    )


def _events(c, closed, request):
    _check(c, closed, request)
    proposal = c["proposal"]
    accepted = c["accepted_named_proposal"]
    full = int(closed is True) * c["full"]
    return dict(
        c,
        closed=int(closed is True),
        open=int(closed is False),
        closed_full=full,
        closed_exact_full=full * c["exact"],
        closed_named_values_full=full * c["named_values"],
        closed_qualified_full=full * c["qualified"],
        control_proposal=proposal * (not request),
        partial_proposal=proposal * c["partial"],
        open_proposal=proposal * (closed is False),
        proposal_lost_marker=c["accepted_named_proposal_lost_marker"],
        proposal_without_address=proposal * c["named_without_address"],
        proposal_on_rival=proposal * c["rival_to_nexa"],
        unverified_proposal=proposal - accepted,
        wrong_values_proposal=accepted * (request - c["named_values"]),
        unqualified_proposal=accepted * (c["target_eligible"] - c["qualified"]),
    )


def _groups(rows):
    require(type(rows) is tuple and 1 <= len(rows) <= 1536, "cr195_size")
    groups = defaultdict(list)
    previous = -1
    for row in rows:
        require(type(row) is tuple and len(row) == 4, "cr195_row")
        slot, tags, closed, cells = row
        require(type(slot) is int and slot > previous, "cr195_slot")
        previous = slot
        require(
            type(tags) is tuple
            and all(type(t) is str and t for t in tags)
            and len(tags) == len(set(tags))
            and "all" in tags
            and ("request" in tags) != ("control" in tags),
            "cr195_groups",
        )
        require(
            all(
                type(d) is dict and tuple(d) == VIEWS and all(type(k) is str for k in d)
                for d in (closed, cells)
            ),
            "cr195_views",
        )
        observations = {
            v: _events(cells[v], closed[v], "request" in tags) for v in VIEWS
        }
        require(
            len({tuple(c[k] for k in _FIXED) for c in cells.values()}) == 1
            and len(
                {
                    c["rival_to_nexa"]
                    for c in cells.values()
                    if c["named_without_address"]
                }
            )
            <= 1,
            "cr195_reference",
        )
        for tag in tags:
            groups[tag].append(observations)
    return groups


def _totals(rows, view):
    counts = Counter()
    for row in rows:
        counts.update(row[view])
    words = counts["reference_words"]
    # Micro-average over the entire group, rounding half up to one basis point.
    return dict(counts, wer_bp=(10000 * counts["word_errors"] + words // 2) // words)


def _paired(rows, totals, left, right):
    a, b = totals[left], totals[right]
    gained = dict.fromkeys(rows[0][left], 0)
    for key in ("n", "word_errors", *_FIXED):
        del gained[key]
    lost = gained.copy()
    changed = added = removed = 0
    for row in rows:
        x, y = row[left], row[right]
        if x == y:
            continue
        changed += 1
        errors = y["word_errors"] - x["word_errors"]
        added += max(0, errors)
        removed += max(0, -errors)
        for key in gained:
            if x[key] != y[key]:
                (gained if y[key] else lost)[key] += 1
    return dict(
        n=len(rows),
        changed_rows=changed,
        reference_words=a["reference_words"],
        added_errors=added,
        removed_errors=removed,
        delta_wer_bp=b["wer_bp"] - a["wer_bp"],
        gained=gained,
        lost=lost,
    )


def report(rows):
    """Gained/lost always mean 0→1/1→0. WER deltas subtract displayed rates."""
    groups = {}
    for group, members in _groups(rows).items():
        panel = {v: _totals(members, v) for v in VIEWS}
        for left, right in EDGES:
            panel[f"{left}/{right}"] = _paired(members, panel, left, right)
        groups[group] = panel
    veto = {}
    for left, right in EDGES:
        edge = f"{left}/{right}"
        delta = groups["all"][edge]
        veto[edge] = any(delta["lost"][k] for k in _HITS) or any(
            delta["gained"][k] for k in _RISKS
        )
    return dict(groups=groups, veto=veto, veto_any=any(veto.values()))
