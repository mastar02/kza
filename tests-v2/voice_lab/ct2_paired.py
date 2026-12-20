"""WT102-P. Compare sealed synthetic positions, never deduplicated decoder keys.

The caller binds both traversals to the authenticated catalog in slot order.
Groups follow FT97 and overlap. Each order has its own totals. WER counts all
missing and empty reads as deletions, available includes empty responses,
and nonempty requires normalized words. Partial intervals stay in all three
when present and nonempty. There is no observation of EOS or execution.

Changes are paired by position, from base to the corresponding adapter, native
to the corresponding view, or forward to reverse. Gained/lost denote 0→1/1→0
even for adverse flags. Equal indicators do not prove identical transcripts.
Only BA1 has room labels. A qualified match never grants authority.
"""

import addressed_words
from experiment import Invalid, require
from hybrid_run import encode
import measure
import onset_evidence as ft97
import transfer_proposals as typed
from voice_design_capture import BAD
import whisper_edges_router as route
from whisper_edges_words import ARMS, ORDERS, VIEWS

FIELDS = tuple(
    (
        "n missing failed unpublished full partial empty read reference_words "
        "word_errors exact initial_nexa_correct initial_nexa_without_address "
        "named_reference named_intent named_values qualified target_eligible "
        "named_values_full qualified_full accepted_named_proposal proposal "
        "accepted_named_proposal_lost_marker rival_to_nexa named_without_address "
        "veto_required"
    ).split()
)
_FIELDS = frozenset(FIELDS)
_BITS = _FIELDS - {"reference_words", "word_errors"}
_GEOMETRY = ("missing", "full", "partial")
_CHANGES = (
    "missing",
    "full",
    "partial",
    "read",
    "empty",
    "proposal",
    "named_without_address",
    "exact",
    "initial_nexa_correct",
    "initial_nexa_without_address",
    "named_intent",
    "named_values",
    "named_values_full",
    "qualified",
    "qualified_full",
    "accepted_named_proposal",
    "rival_to_nexa",
    "accepted_named_proposal_lost_marker",
    "veto_required",
)


def _catalog(suite, slots):
    require(
        type(suite) is str
        and suite in ft97.COUNTS
        and type(slots) is list
        and len(slots) == ft97.COUNTS[suite],
        "wt102p_slots",
    )
    refs, groups = [], {}
    for i, slot in enumerate(slots):
        require(type(slot) is tuple and len(slot) == 3, "wt102p_slot")
        case, wave, marks = slot
        require(
            type(case) is dict
            and type(case["text"]) is str
            and (words := measure.words(case["text"]))
            and (
                type(marks) is dict
                if suite != "vd54" or wave is not None
                else marks is None
            )
            and (suite != "ba1" or wave is not None)
            and (suite == "ba1" or "room" not in case)
            and (
                suite != "vd86" or (type(marks["slot"]) is int and marks["slot"] == i)
            ),
            "wt102p_slot",
        )
        request = case["request"]
        target = typed._expected(case) is not None
        require(
            type(request) is bool
            and target == (suite == "ba1" and request)
            and (
                (case["goal"], case["expected"]) in typed._GOALS
                if request
                else case["goal"] is None and case["expected"] == "none"
            ),
            "wt102p_target",
        )
        refs.append((words, wave is None, request, target))
        for name in ft97._groups(suite, i, slot):
            groups.setdefault(name, set()).add(i)
    return refs, groups


def _check(row, ref):
    words, failed, request, target = ref
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and all(type(k) is str and type(v) is int and v >= 0 for k, v in row.items())
        and all(row[k] <= 1 for k in _BITS)
        and row["n"] == 1,
        "wt102p_counts",
    )
    present = 1 - row["missing"]
    require(
        row["failed"] == failed
        and row["missing"] == row["failed"] + row["unpublished"]
        and row["full"] + row["partial"] == present == row["read"] + row["empty"],
        "wt102p_partition",
    )
    named = words[0] == "nexa"
    require(
        row["reference_words"] == len(words)
        and row["named_reference"] == named
        and row["target_eligible"] == target,
        "wt102p_reference",
    )
    read = row["read"]
    require(
        (read or row["word_errors"] == len(words))
        and row["exact"] == (row["word_errors"] == 0)
        and row["initial_nexa_correct"] <= min(read, named)
        and row["initial_nexa_without_address"] <= min(read, not named)
        and (
            not row["exact"]
            or row["initial_nexa_correct"] == named
            and not row["initial_nexa_without_address"]
        ),
        "wt102p_words",
    )
    require(
        row["qualified"] <= target
        and row["qualified"]
        <= row["named_values"]
        <= row["named_intent"]
        <= min(read, request)
        and row["named_values_full"] == row["named_values"] * row["full"]
        and row["qualified_full"] == row["qualified"] * row["full"],
        "wt102p_values",
    )
    # The router's named flag is independent of the lexical first-word flag.
    accepted = row["accepted_named_proposal"]
    require(
        row["veto_required"] <= accepted <= row["proposal"] <= read
        and row["named_without_address"] <= min(read, not named)
        and (not accepted or named or row["named_without_address"])
        and row["rival_to_nexa"]
        == row["named_without_address"] * (words[0] in route._RIVALS)
        and row["accepted_named_proposal_lost_marker"] <= accepted
        and (
            not row["accepted_named_proposal_lost_marker"]
            or ("cancela" in words or route.rate_views.markers(words))
            and not row["exact"]
        ),
        "wt102p_risk",
    )


def _domain(obj, keys):
    require(
        type(obj) is dict
        and obj.keys() == set(keys)
        and all(type(k) is str for k in obj),
        "wt102p_domain",
    )


def _validate(cells, refs):
    _domain(cells, ORDERS)
    for order in ORDERS:
        views = cells[order]
        _domain(views, VIEWS)
        for view, arms in views.items():
            _domain(arms, ARMS)
            for arm in ARMS:
                rows = arms[arm]
                require(type(rows) is list and len(rows) == len(refs), "wt102p_length")
                for i, row in enumerate(rows):
                    _check(row, refs[i])
                    base = cells["forward"][view]["base"][i]
                    require(
                        all(row[k] == base[k] for k in _GEOMETRY), "wt102p_geometry"
                    )


def _totals(groups, rows):
    scores = dict(enumerate(rows))

    def wer(ids):
        total = addressed_words._summed(scores, ids)
        return {k: total[k] for k in ("n", "reference_words", "word_errors", "wer_pct")}

    available = {i for i, r in scores.items() if not r["missing"]}
    nonempty = {i for i in available if rows[i]["read"]}
    return {
        group: dict(
            addressed_words._summed(scores, ids),
            available=wer(ids & available),
            nonempty=wer(ids & nonempty),
        )
        for group, ids in groups.items()
    }


def _paired(groups, left, right):
    def flags(rows):
        return {k: {i for i, r in enumerate(rows) if r[k]} for k in _CHANGES}

    a, b = flags(left), flags(right)
    gained = {k: b[k] - a[k] for k in _CHANGES}
    lost = {k: a[k] - b[k] for k in _CHANGES}
    changed = {i for i in range(len(left)) if left[i] != right[i]}
    delta = [
        later["word_errors"] - prior["word_errors"]
        for prior, later in zip(left, right, strict=True)
    ]
    return {
        group: dict(
            n=len(ids),
            changed_rows=len(ids & changed),
            added_errors=sum(delta[i] for i in ids if delta[i] > 0),
            removed_errors=sum(-delta[i] for i in ids if delta[i] < 0),
            gained={k: len(ids & gained[k]) for k in _CHANGES},
            lost={k: len(ids & lost[k]) for k in _CHANGES},
        )
        for group, ids in groups.items()
    }


def _panel(groups, views):
    return dict(
        by_view={v: {a: _totals(groups, views[v][a]) for a in ARMS} for v in VIEWS},
        by_model_change={
            v: {
                "base_to_" + a: _paired(groups, views[v]["base"], views[v][a])
                for a in ARMS[1:]
            }
            for v in VIEWS
        },
        by_view_change={
            a: {
                "native_to_" + v: _paired(groups, views["native"][a], views[v][a])
                for v in VIEWS[1:]
            }
            for a in ARMS
        },
    )


def report(suite, slots, cells) -> dict:
    """Consume authenticated WT102-I slots and per-position integer observations."""
    try:
        refs, groups = _catalog(suite, slots)
        _validate(cells, refs)
        result = dict(
            schema="nexa-synthetic-wt102-paired-v1",
            suite=suite,
            slots=len(slots),
            cohorts={name: len(ids) for name, ids in groups.items()},
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            room_scored=suite == "ba1",
            eos_observed=False,
            by_order_change={
                v: {
                    a: _paired(groups, cells["forward"][v][a], cells["reverse"][v][a])
                    for a in ARMS
                }
                for v in VIEWS
            },
            **{order: _panel(groups, cells[order]) for order in ORDERS},
        )
        require(len(encode(result)) < 5 << 20, "wt102p_limit")
        return result
    except BAD:
        raise Invalid("wt102p_input") from None
