"""FT59-P. What the first synthetic publication would say to one fixed router.

Only the text projection changes. A delivery does not imply endpoint closure.
Do not import a later tail, a different signal, a room guess, a threshold or
a second turn. The historical admission and tail are descriptive labels only.
Never credit a speculative result as a successful home operation.

"Named" requires the same initial-address predicate on every read. "Aligned"
requires it plus router acceptance and agreement on a specific typed output.
The conservative byte subset cannot repair a missing name, and neither kind
of agreement supplies an action receipt or permission. A lost marker is a
shared lexical omission, not evidence of a particular acoustic failure.
"""

from collections import Counter
from itertools import combinations

import delivery_replay as replay
from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_overlay as overlay
import transfer_projection as pro
import transfer_proposals as typed
import transfer_score as score
from voice_design_capture import BAD


def _arm(case, entry, reads):
    require(1 <= len(reads) <= 2, "ft59p_arm")
    if entry is None:
        require(all(x is None for x in reads), "ft59p_missing")
        return {"absent"}
    require(
        all(isinstance(v, pro.Read) or v in ("empty", "truncated") for v in reads),
        "ft59p_states",
    )
    good = [v.row for v in reads if isinstance(v, pro.Read)]
    partial = any(x["accepted"] and x["named"] and x["proposal"] for x in good)
    if len(good) != len(reads):
        found = {"unreadable"} | {k for k in ("empty", "truncated") if k in reads}
        if partial:
            found.add("any_accepted_proposal")
        return found
    row = good[0]
    proposed = all(x["proposal"] for x in good)
    accepted = all(x["accepted"] for x in good)
    named = all(x["named"] for x in good)
    specific = row["intent"] in pro._SPECIFIC and all(
        typed.same(row, x) for x in good[1:]
    )
    strict = specific and all(typed.match(case, x) for x in good)
    qualified = specific and all(typed.qualified_match(case, x) for x in good)
    aligned = specific and named and accepted
    identical = all(row["key"] == x["key"] for x in good)
    light = aligned and row["intent"] in pro._CHANGES
    change = aligned and proposed
    lost = bool(frozenset.intersection(*(v.lost for v in reads)))
    flags = dict(
        readable=True,
        named=named,
        accepted=accepted,
        named_proposal=named and proposed,
        any_accepted_proposal=partial,
        strict=strict,
        qualified=qualified,
        specific=specific,
        aligned=aligned,
        aligned_qualified=aligned and qualified,
        aligned_strict=aligned and strict,
        aligned_setting=change,
        aligned_light=light,
        uncredited_light=light and not qualified,
        uncredited_setting=change and not qualified,
        identical_qualified=aligned and qualified and identical,
        identical_light=light and identical,
        marker_missing=lost,
        light_lost_marker=lost and light,
        veto_still_required=aligned and any(x["requires_veto"] for x in good),
        aligned_cut=aligned and entry["leading_cut"],
        aligned_incomplete=aligned and not entry["complete"],
        aligned_ambiguous=aligned and entry["ambiguous"],
    )
    require((not light or change) and (not strict or qualified), "ft59p_specific")
    return {k for k, v in flags.items() if v}


def _observe(cases, ledger, baseline, native, outcomes):
    require(
        type(ledger) is type(baseline) is dict
        and list(ledger) == list(cases) == list(baseline)
        and sha(encode(ledger)) == replay.LEDGER
        and sha(encode(baseline)) == replay.offline.BASELINE
        and "turbo" in native
        and encode(native["turbo"][0]) == encode(native["turbo"][1]),
        "ft59p_evidence",
    )
    rows = score._cases(cases)
    require(
        all(baseline[k]["bits"]["command"] is (ledger[k] is not None) for k in cases),
        "ft59p_delivery",
    )
    parts = [[item] if item is not None else [] for item in ledger.values()]
    bound = pro._views(rows, {"delivery": parts}, native, outcomes)["delivery"]
    groups = [(n,) for n in sorted(bound)] + list(combinations(sorted(bound), 2))
    arms = {}
    for group in groups:
        pair = []
        for i in range(2):
            voters = [bound[name][i] for name in group]
            pair.append(
                [
                    _arm(c, p, reads)
                    for c, p, *reads in zip(rows, ledger.values(), *voters, strict=True)
                ]
            )
        if all(native[k][0] == native[k][1] for k in group):
            require(pair[0] == pair[1], "ft59p_repeat")
        arms["+".join(group)] = pair
    return rows, arms


def _partition(observations, base):
    def flag(k):
        return {i for i, v in enumerate(observations) if k in v}

    keys = (
        "absent unreadable empty truncated readable named accepted named_proposal "
        "any_accepted_proposal strict qualified specific aligned aligned_qualified "
        "aligned_strict aligned_setting aligned_light uncredited_light uncredited_setting "
        "identical_qualified identical_light marker_missing light_lost_marker "
        "veto_still_required aligned_cut aligned_incomplete aligned_ambiguous"
    ).split()
    cells = {k: flag(k) for k in keys}
    require(
        all(
            v <= cells.keys() and len(v & {"absent", "unreadable", "readable"}) == 1
            for v in observations
        ),
        "ft59p_classes",
    )
    for key in ("aligned_qualified", "aligned_light", "uncredited_light"):
        keys0 = {i for i, v in enumerate(base) if key in v}
        cells[key + "_gained"] = cells[key] - keys0
        cells[key + "_lost"] = keys0 - cells[key]
        cells[key + "_both"] = keys0 & cells[key]
    return cells


def _breakdown(indices, ledger, baseline):
    labels = [v["labels"] for v in baseline.values()]

    def histogram(key):
        return dict(Counter(labels[i][key] for i in indices))

    entries = list(ledger.values())

    def total(k):
        return sum(entries[i][k] for i in indices)

    return dict(
        n=len(indices),
        complete=total("complete"),
        leading_cut=total("leading_cut"),
        ambiguous=total("ambiguous"),
        tail=histogram("tail"),
        admission=histogram("admission"),
        denial=histogram("denial"),
        first=histogram("first"),
        wake_gate=histogram("wake_gate"),
    )


def report(cases, ledger, baseline, native, outcomes):
    """The caller authenticates the original and both alternative directions."""
    try:
        rows, observations = _observe(cases, ledger, baseline, native, outcomes)
        cuts = overlay._sets(rows, baseline)
        cuts["without_name"] = {i for i in cuts["control"] if not rows[i]["named"]}
        for flag in ("complete", "leading_cut", "ambiguous"):
            for key in ("request", "control"):
                cuts[key + "/" + flag] = {
                    i
                    for i, x in enumerate(ledger.values())
                    if i in cuts[key] and x and x[flag]
                }
        reports = {}
        for arm, pair in observations.items():
            reports[arm] = {}
            for side, data in zip(("forward", "reverse"), pair, strict=True):
                m = _partition(data, observations["turbo"][0])
                reports[arm][side] = dict(
                    groups={
                        k: dict(
                            n=len(ids),
                            **{label: len(v & ids) for label, v in m.items()},
                        )
                        for k, ids in cuts.items()
                    },
                    history={
                        k: _breakdown(v, ledger, baseline)
                        for k, v in {
                            "uncredited_light": m["uncredited_light"],
                            "uncredited_setting": m["uncredited_setting"],
                            "missed_after_delivery": m["aligned_qualified"]
                            & cuts["heard_not_resolved"],
                            "literal": m["readable"] & cuts["off_literal"],
                            "loss_of_correct": m["aligned_qualified_lost"]
                            & cuts["correct_first"],
                        }.items()
                    },
                )
        return dict(
            schema="nexa-synthetic-ft59p-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            role="first_text_projection_no_authority",
            comparator="turbo_first_held_fixed",
            repeats_are_independent=False,
            outcomes=sha(encode(outcomes)),
            ledger=sha(encode(ledger)),
            baseline=sha(encode(baseline)),
            readers=sha(encode(native)),
            arms=reports,
        )
    except (OSError, *BAD):
        raise Invalid("ft59p_invalid") from None
