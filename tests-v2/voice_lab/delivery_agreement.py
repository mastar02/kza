"""FT61-B. Blind first-interval agreement on the synthetic BA1 wave clock.

One vote per reader on interval zero. Closed is the FT58-P anchor. Quiet
requires that interval's original FT58-V tail: 24 new frames after closure.
Regular further requires primary or bank before the exclusive FT58 horizon.
Probe-only is diagnostic. Regular_corroborated also requires the original
named, accepted Turbo proposal, identical in every specific typed field,
on a crop with intersection / union >= 1/2. Its PCM must already end by the
quiet boundary. This upper bound on usable samples says nothing about ASR,
dispatch or admission times. No historical tail, permission or wake is used.
Original Turbo may share a reader and PCM with the comparison.

Native histograms partition the exposed set. Opposite is an explicit
switch-direction conflict. Different covers other specific mismatches.
Unresolved classes and missing names never corroborate. UTF-8 agreement
among two readers is separate from typed agreement or original Turbo.
A lost marker is a distinct reference negation or cancellation absent from
every reader. Marker disagreement separately counts pairs with nonidentical
sets of omissions, even when a different omission was shared. Neither is an
input to the screen. The original leading-cut and ambiguity flags remain
descriptive. Even compatible marked controls are still counted as risks.

Preserved and lost partition the historical simulated first successes by
qualified typed match on that wave. Additional opportunities were not
successes there. They are not new effects. Uncredited means outside even
the room-qualified goal, not necessarily an incorrect physical action.
Repeated orders and overlapping cohorts must never be added together.
Caller authenticates all inputs, including the ordered tails from align.
"""

from collections import Counter, defaultdict
from itertools import combinations

import delivery_fence as fence
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_overlay as overlay
import transfer_projection as pro
import transfer_proposals as typed
import transfer_timing as timing
from voice_design_capture import BAD

_SUPPORT = ("primary", "bank_only", "probe_only", "none")
_REGULAR = _SUPPORT[:2]
_RULES = ("quiet", "regular", "regular_corroborated")
_SWITCH = {"light_on": 1, "room_on": 1, "light_off": -1, "room_off": -1}


def _support(event):
    for key, code in zip(("primary", "bank", "probe"), _SUPPORT[:3], strict=True):
        hit = getattr(event, key)
        if hit is not None and hit < event.until:
            return code
    return "none"


def _native(clock, entry, turbo, rows):
    """Only called on closed, quiet and same-specific first-interval reads."""
    if entry is None:
        return "no_delivery"
    if entry["end"] > clock["tail_until"]:
        return "future_pcm"
    if clock["relation"] != "overlap":
        return "disjoint"
    if not clock["matched"]:
        return "weak_overlap"
    if not isinstance(turbo, pro.Read):
        return "unreadable"
    original = turbo.row
    if not original["accepted"]:
        return "not_accepted"
    if not original["named"]:
        return "unnamed"
    if original["intent"] not in pro._SPECIFIC:
        return "unresolved"
    if all(typed.same(original, r) for r in rows):
        return "compatible"
    sign = _SWITCH.get(original["intent"])
    if sign and _SWITCH.get(rows[0]["intent"]) == -sign:
        return "opposite"
    return "different"


def _screen(cases, entries, events, clocks, original, streams):
    """Build wave sets. No reference, history bit or label selects a rule."""
    f = defaultdict(set)
    relations = {}
    for i, (case, entry, event, clock, turbo, *votes) in enumerate(
        zip(cases, entries, events, clocks, original, *streams, strict=True)
    ):
        observation = pro._observe(case, event, votes)
        if not observation.get("exposed"):
            continue
        f["closed"].add(i)
        for flag in (
            "exposed_goal",
            "exposed_qualified",
            "exposed_proposal",
            "light_change",
            "marker_missing",
        ):
            if observation[flag]:
                f[flag].add(i)
        if clock["tail"] != "quiet":
            continue

        f["quiet"].add(i)
        support = _support(event)
        f[support].add(i)
        rows = [vote.row for vote in votes]
        if len(rows) == 2:
            if rows[0]["key"] == rows[1]["key"]:
                f["utf8"].add(i)
            if observation["exposed_proposal"] and votes[0].lost != votes[1].lost:
                f["change_marker_disagreement"].add(i)
        relation = _native(clock, entry, turbo, rows)
        relations[i] = relation
        if relation == "compatible":
            if all(r["key"] == turbo.row["key"] for r in rows):
                f["native_utf8"].add(i)
            if entry["leading_cut"]:
                f["native_flagged"].add(i)
            if entry["ambiguous"]:
                f["native_ambiguous"].add(i)
        if support in _REGULAR:
            f["regular"].add(i)
            if relation == "compatible":
                f["regular_corroborated"].add(i)

    f["strict"] = f["exposed_goal"]
    f["qualified"] = f["exposed_qualified"]
    f["change"] = f["exposed_proposal"]
    f["uncredited_change"] = f["change"] - f["qualified"]
    f["uncredited_light"] = f["light_change"] - f["qualified"]
    f["change_lost_marker"] = f["change"] & f["marker_missing"]
    require(
        f["strict"] <= f["qualified"] <= f["closed"]
        and f["light_change"] <= f["change"]
        and f["regular"] == f["primary"] | f["bank_only"]
        and sum(len(f[k]) for k in _SUPPORT) == len(f["quiet"])
        and f["quiet"] == relations.keys()
        and f["regular_corroborated"] <= f["regular"] <= f["quiet"] <= f["closed"],
        "ft61b_screen",
    )
    return f, relations


def _cohorts(rows, baseline):
    original = overlay._sets(rows, baseline)
    groups = {
        k: original[k]
        for k in (
            "request",
            "control",
            "reference",
            "missed",
            "off_literal",
            "desk_off_literal",
        )
    }
    holdout = {i for i, c in enumerate(rows) if c["split"] == "holdout"}
    groups.update(
        holdout=holdout,
        holdout_request=holdout & groups["request"],
        holdout_control=holdout & groups["control"],
    )
    return groups, original["correct_first"]


def _cell(screen, ids, success, missed, pair):
    f, relations = screen
    prior = ids & success

    def count(indices):
        return dict(
            exposed=len(indices),
            **{
                k: len(indices & f[k])
                for k in (
                    "qualified",
                    "change",
                    "uncredited_change",
                    "light_change",
                    "uncredited_light",
                    "change_lost_marker",
                )
            },
        )

    def details(rule):
        hits = f[rule] & ids
        matched = hits & f["qualified"]
        cell = dict(
            **count(hits),
            strict=len(hits & f["strict"]),
            preserved=len(matched & prior),
            lost=len(prior - matched),
            additional=len(matched - prior),
            undetected=len(matched & missed),
        )
        if pair:
            cell["change_marker_disagreement"] = len(
                hits & f["change_marker_disagreement"]
            )
        return cell

    def native(rule):
        hits = f[rule] & ids
        return dict(
            classes=dict(Counter(relations[i] for i in hits)),
            compatible_utf8=len(hits & f["native_utf8"]),
            compatible_leading_cut=len(hits & f["native_flagged"]),
            compatible_ambiguous=len(hits & f["native_ambiguous"]),
        )

    group = dict(
        closed=count(f["closed"] & ids),
        **{rule: details(rule) for rule in _RULES},
        by_support={k: count(f[k] & ids) for k in _SUPPORT},
        native={rule: native(rule) for rule in ("quiet", "regular")},
    )
    if pair:
        group["utf8"] = {rule: count(f[rule] & ids & f["utf8"]) for rule in _RULES}
    return group


def _paired(short, pause, ids, success):
    def compare(rule):
        def only(a, b):
            def one(key):
                return (ids & a[rule] & a[key]) - (b[rule] & b[key])

            good = one("qualified")
            return dict(
                qualified=len(good),
                preserved=len(good & success),
                uncredited_change=len(one("uncredited_change")),
                change_lost_marker=len(one("change_lost_marker")),
                exposed=len((ids & a[rule]) - b[rule]),
            )

        return dict(short_only=only(short, pause), pause_only=only(pause, short))

    return {r: compare(r) for r in _RULES}


def _panel(
    rows, entries, events, clocks, original, proposed, groups, success, names, order
):
    profiles = {}
    screened = {}
    for p in timing.PRESETS:
        streams = [proposed[p][name][order] for name in names]
        result = _screen(rows, entries, events[p], clocks[p], original, streams)
        screened[p] = result[0]
        profiles[p] = {
            k: _cell(result, ids, success, groups["missed"], len(names) == 2)
            for k, ids in groups.items()
        }
    profiles["paired"] = {
        k: _paired(screened["short"], screened["pause"], ids, success)
        for k, ids in groups.items()
    }
    return profiles


def report(
    cases,
    ledger,
    baseline,
    views,
    frames,
    tails,
    native,
    native_outcomes,
    readings,
    outcomes,
):
    """Compare 6 readers and 15 pairs independently in each traversal."""
    try:
        rows, original, proposed, clocks = fence._binding(
            cases,
            ledger,
            baseline,
            views,
            frames,
            tails,
            native,
            native_outcomes,
            readings,
            outcomes,
        )
        groups, success = _cohorts(rows, baseline)
        entries = list(ledger.values())
        events = timing.align(cases, views, frames)
        readers = sorted(readings)
        arms = {}
        for n in (1, 2):
            for names in combinations(readers, n):
                pair = {
                    side: _panel(
                        rows,
                        entries,
                        events,
                        clocks,
                        original["turbo"][0],
                        proposed,
                        groups,
                        success,
                        names,
                        i,
                    )
                    for i, side in enumerate(("forward", "reverse"))
                }
                if all(readings[k][0] == readings[k][1] for k in names):
                    require(pair["forward"] == pair["reverse"], "ft61b_repeat")
                arms["+".join(names)] = pair
        result = dict(
            schema="nexa-synthetic-ft61b-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            repeats_are_independent=False,
            unit="one_wave",
            minimum_intersection_over_union=0.5,
            cutoff="first_quiet_tail_end_pcm_only",
            ledger=sha(encode(ledger)),
            baseline=sha(encode(baseline)),
            tails=sha(encode(tails)),
            timing=sha(encode(events)),
            native_outcomes=sha(encode(native_outcomes)),
            outcomes=sha(encode(outcomes)),
            cohorts={
                k: dict(
                    n=len(ids),
                    success=len(ids & success),
                    published=sum(entries[i] is not None for i in ids),
                    detected=sum(
                        baseline[rows[i]["id"]]["bits"]["detected"] for i in ids
                    ),
                )
                for k, ids in groups.items()
            },
            arms=arms,
        )
        require(len(encode(result)) <= stage.LIMIT, "ft61b_limit")
        return result
    except BAD:
        raise Invalid("ft61b_input") from None
