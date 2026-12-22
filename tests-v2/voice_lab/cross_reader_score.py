"""CR187-S. Retention of synthetic VD54 observations on the same exact crop.

The caller binds WT102 and FT56 to the same PCM and authenticates both FT58
projections. All counts are positions, including repeated use of a PCM key.
Groups overlap. Compare like orders separately, never as independent trials.

Baseline is WT102 alone. Initial requires the reviewer's first normalized
token to be Nexa. Tokens additionally requires identical normalized sequences.
Proposal requires Initial plus two named, accepted, specific proposals
with matching typed fields. This checks the reviewer's first token only.
A named CT2 receipt cannot establish that CT2 began with an address.
Every mask only removes observations from WT102. In particular a retained
veto remains a veto. No reference selects a mask.

Missed excludes synthesis failures. Within each view, present counts crops.
The reviewer's empty, truncated and starts_nexa counts use that denominator.
Partial refers to CT2 crop geometry regardless of transcription. Order drift
compares raw CT2 strings and whole FT56 items, respectively.
"""

import ct2_outcome as observer
from ct2_outcome import ARMS, ORDERS, VIEWS
import ct2_paired as paired
from experiment import Invalid, require
from hybrid_run import encode
import measure
import transfer_projection as projection
import transfer_proposals as typed
import transfer_router as router
from voice_design_capture import BAD

REVIEWERS = ("ctces", "rnnte", "q17", "cohere", "nano")
_METRICS = (
    "read",
    "exact",
    "initial_nexa_without_address",
    "named_values",
    "named_values_full",
    "accepted_named_proposal",
    "accepted_named_proposal_lost_marker",
    "rival_to_nexa",
    "named_without_address",
    "veto_required",
    "partial",
)


def _validate(pcm, readings, alternate, receipts):
    require(
        type(readings) is dict
        and readings.keys() == set(REVIEWERS)
        and all(type(name) is str for name in readings)
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(
                type(column) is dict and column.keys() == pcm.keys() for column in pair
            )
            for pair in readings.values()
        ),
        "cr187_readings",
    )
    # Bind the two traversals of unique crops before expanding them to slots.
    forward = tuple(pcm)
    reverse = forward[::-1]
    require(
        all(tuple(a) == forward and tuple(b) == reverse for a, b in readings.values()),
        "cr187_order",
    )
    # FT58 validates each FT56 item, excludes truncated hypotheses only,
    # and binds receipts to the unnormalized UTF-8 bytes (even empty text).
    texts = router._texts(readings)
    require(
        type(alternate) is dict and alternate.keys() == texts.keys(), "cr187_receipts"
    )
    for digest, row in alternate.items():
        observer.route._receipt(digest, row)
        require(digest not in receipts or row == receipts[digest], "cr187_shared")


def _specific(row):
    return (
        row["named"]
        and row["accepted"]
        and row["proposal"]
        and row["intent"] in projection._SPECIFIC
    )


def _masks(texts, receipts, column, alternate):
    """Select PCM keys without access to cases, references or clip geometry."""
    masks = dict(initial=set(), tokens=set(), proposal=set())
    for key, item in column.items():
        if item["status"] != "ok":
            continue
        tokens = measure.words(item["text"])
        if tokens[:1] != ["nexa"]:
            continue
        masks["initial"].add(key)
        if tokens == measure.words(texts[key]):
            masks["tokens"].add(key)
        original = receipts[router.key(texts[key])]
        other = alternate[router.key(item["text"])]
        if _specific(original) and _specific(other) and typed.same(original, other):
            masks["proposal"].add(key)
    return masks


def _events(rows, closed):
    flags = {k: {i for i, r in enumerate(rows) if r[k]} for k in _METRICS}
    flags["initial_nexa"] = flags["initial_nexa_without_address"] | {
        i for i, r in enumerate(rows) if r["initial_nexa_correct"]
    }
    accepted = flags["accepted_named_proposal"]
    flags["accepted_named_proposal_partial"] = accepted & flags["partial"]
    flags["accepted_named_proposal_on_rival"] = accepted & flags["rival_to_nexa"]
    flags["accepted_named_proposal_closed"] = accepted & closed
    flags["named_values_full_closed"] = flags["named_values_full"] & closed
    return flags


def _groups(slots, layout, cohorts):
    groups = {
        k: cohorts[k]
        for k in (
            "all",
            "request",
            "control",
            "f02",
            "off_literal",
            "split/evaluation/request",
            "split/evaluation/control",
        )
    }
    groups["control/other_name"] = {
        i for i in groups["control"] if slots[i][0]["family"] == "other_name"
    }
    failed = {i for i, (_, wave, _) in enumerate(slots) if wave is None}
    published = {i for i, r in enumerate(layout) if r["native"] is not None}
    missed = groups["all"] - failed - published
    for name in ("request", "control", "f02", "off_literal", "control/other_name"):
        groups["missed/" + name] = groups[name] & missed
    return groups, {
        name: dict(
            n=len(ids),
            failed=len(ids & failed),
            published=len(ids & published),
            missed=len(ids & missed),
            views={},
            forward={},
            reverse={},
        )
        for name, ids in groups.items()
    }


def _counts(flags, ids):
    return {k: len(ids & indices) for k, indices in flags.items()}


def _score(slots, layout, tapes, receipts, readings, alternate, cells, cohorts):
    groups, result = _groups(slots, layout, cohorts)
    texts = {
        o: {a: {r["key"]: r["text"] for r in tapes[o][a]} for a in ARMS} for o in ORDERS
    }
    # A crop may occur in more than one view or position. Compare it once
    # per reader and order, then count every occurrence in the matching view.
    selected = {
        (order, arm, name): _masks(
            texts[order][arm], receipts, readings[name][idx], alternate
        )
        for idx, order in enumerate(ORDERS)
        for arm in ARMS
        for name in REVIEWERS
    }
    for view in VIEWS:
        keys = {i: r[view]["key"] for i, r in enumerate(layout) if r[view] is not None}
        closed = {i for i in keys if layout[i][view]["closed"] is True}
        opened = {i for i in keys if layout[i][view]["closed"] is False}
        ct2_changed = {
            a: {
                i
                for i, k in keys.items()
                if texts["forward"][a][k] != texts["reverse"][a][k]
            }
            for a in ARMS
        }
        reviewer_changed = {
            name: {i for i, k in keys.items() if pair[0][k] != pair[1][k]}
            for name, pair in readings.items()
        }
        for group, ids in groups.items():
            # Native has no closure label in WT102. Neither counters nor
            # comparisons impute a quiet ending from a publication.
            result[group]["views"][view] = dict(
                present=len(ids & keys.keys()),
                closed=len(ids & closed),
                open=len(ids & opened),
                ct2_text_changed=_counts(ct2_changed, ids),
                reviewer_item_changed=_counts(reviewer_changed, ids),
            )
        for idx, order in enumerate(ORDERS):
            for arm in ARMS:
                flags = _events(cells[order][view][arm], closed)
                for group, ids in groups.items():
                    result[group][order].setdefault(view, {})[arm] = dict(
                        baseline=_counts(flags, ids), reviewers={}
                    )
                for name in REVIEWERS:
                    column = readings[name][idx]
                    masks = {
                        m: {i for i, k in keys.items() if k in s}
                        for m, s in selected[order, arm, name].items()
                    }
                    missing = {
                        state: {
                            i for i, k in keys.items() if column[k]["status"] == state
                        }
                        for state in ("empty", "truncated")
                    }
                    for group, ids in groups.items():
                        result[group][order][view][arm]["reviewers"][name] = {
                            **_counts(missing, ids),
                            "starts_nexa": len(ids & masks["initial"]),
                            **{m: _counts(flags, ids & s) for m, s in masks.items()},
                        }
    return result


def report(slots, pcm, layout, tapes, receipts, readings, alternate) -> dict:
    """Compare each reviewer independently. All input stays in memory."""
    try:
        cells = observer.observe("vd54", slots, pcm, layout, tapes, receipts)
        refs, cohorts = paired._catalog("vd54", slots)
        paired._validate(cells, refs)
        _validate(pcm, readings, alternate, receipts)
    except BAD:
        raise Invalid("cr187_input") from None
    try:
        result = dict(
            schema="nexa-synthetic-cr187-v1",
            suite="vd54",
            slots=len(slots),
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            functional_success_measured=False,
            independent_validation=False,
            repeats_are_independent=False,
            room_scored=False,
            eos_observed=False,
            groups=_score(
                slots, layout, tapes, receipts, readings, alternate, cells, cohorts
            ),
        )
        require(len(encode(result)) < 5 << 20, "cr187_limit")
        return result
    except BAD:
        raise Invalid("cr187_score") from None
