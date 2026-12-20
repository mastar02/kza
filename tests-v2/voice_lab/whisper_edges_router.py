"""WLA6-R. Project finished synthetic decodes through the pinned FT58-I2 router.

The caller seals the WLA6 inventory, labels, ledger and binary independently.
Deduplicate only calls to Rust. Each scheduled position counts in each order,
even if another position has the same PCM or text. Missing crops, truncations
and finished strings without lexical tokens get no credit and no measured
lexical losses. Marker losses compare occurrences, including repeated words.

Named comes from Rust. Proposal is the observed route, never an earlier parse
or permission. The wire already rules out proposals on rejected input. Intent
compares the specific category. Values also checks object, slots and role.
Strict and qualified require the full BA1 contract, including room. VD54 has
no source-room label. Neither an inferred room nor a correct action is scored.

Only 'all' contains missing crops. Native deliveries have unknown closure.
Paired counts restrict each side independently for 'closed', preserving changes
of closure. Before/after-only are differences of wave sets, including for risk
flags where an increase is adverse. Changed proposal counts only differences
in typed fields on two accepted named proposals. It cannot resolve a fixture.
Orders and banks are never pooled.
"""

from collections import Counter
import subprocess
from types import MappingProxyType

from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import rate_views
import transfer_projection as projection
import transfer_proposals as typed
import transfer_router as router
from voice_design_capture import BAD
from whisper_contrast_risks import RIVALS
import whisper_edges_decode as decoder
import whisper_edges_inputs as inputs

_GROUPS = frozenset(
    "request control reference variant off_local off_literal off_variant "
    "desk_off_literal missed holdout_request holdout_control clean_request "
    "clean_control failed".split()
)
# The VD54 alternate assistant spelling is also a negative, never an alias.
_RIVALS = RIVALS | {"nexia"}
_VALUES = typed._FIELDS - {"room", "targeted", "explicit_room"}


def _texts(keys, passes):
    decoder._recipe()
    require(
        decoder._hashes(keys)
        and len(set(keys)) == len(keys)
        and type(passes) is dict
        and passes.keys() == set(decoder.ORDERS),
        "wla6r_catalog",
    )
    texts = {}
    for arms in passes.values():
        require(type(arms) is dict and arms.keys() == set(decoder.ARMS), "wla6r_arms")
        for column in arms.values():
            require(type(column) is list and len(column) == len(keys), "wla6r_count")
            for item in column:
                require(
                    type(item) is tuple and len(item) == 2 and type(item[1]) is bool,
                    "wla6r_read",
                )
                text, ended = item
                digest = router.key(text)
                if ended:
                    require(texts.setdefault(digest, text) == text, "wla6r_collision")
    return texts


def _receipt(digest, row):
    require(type(row) is dict, "wla6r_row")
    clean = router._receipt(encode(row), digest)
    require(clean == row, "wla6r_receipt")
    return clean


def inspect(root, binary, pin, keys, passes):
    """Require complete ordered replies twice, including a finished empty string."""
    try:
        stage.private(root, folder=True)
        texts = MappingProxyType(_texts(keys, passes))
        seal = sha(encode((keys, passes)))
        target = router._target(binary, pin)
        order = tuple(sorted(texts))
        result = {}
        for direction in (order, order[::-1]):
            for i in range(0, len(order), router._BATCH):
                batch = direction[i : i + router._BATCH]
                replies = router._run(binary, target[1], texts, batch)
                for expected, (digest, row) in zip(batch, replies, strict=True):
                    require(expected == digest, "wla6r_order")
                    clean = _receipt(digest, row)
                    require(result.setdefault(digest, clean) == clean, "wla6r_repeat")
        require(
            router._target(binary, pin) == target
            and texts == _texts(keys, passes)
            and seal == sha(encode((keys, passes)))
            and result.keys() == texts.keys(),
            "wla6r_changed",
        )
        return result
    except (*BAD, OSError, RuntimeError, subprocess.SubprocessError):
        raise Invalid("wla6r_inspect") from None


def _grid(cases, layout, cohorts, keys):
    banks = {"ba1": 1204, "vd54": 240}
    require(
        all(
            type(d) is dict and d.keys() == banks.keys()
            for d in (cases, layout, cohorts)
        ),
        "wla6r_banks",
    )
    lengths = {}
    for bank, size in banks.items():
        rows, labels, groups = layout[bank], cases[bank], cohorts[bank]
        require(
            type(rows) is type(labels) is list
            and len(rows) == len(labels) == size
            and type(groups) is dict
            and {"request", "control"} <= groups.keys() <= _GROUPS
            and all(
                type(ids) is frozenset
                and all(type(i) is int and 0 <= i < size for i in ids)
                for ids in groups.values()
            ),
            "wla6r_groups",
        )
        # The caller verifies the exact training overlaps. No optional slice
        # can move a control into a request cohort, or vice versa.
        for name, ids in groups.items():
            if name != "failed":
                role = "control" if name.endswith("control") else "request"
                require(ids <= groups[role], "wla6r_cohort")
        frame = inputs.voice.FRAME
        for i, (case, row) in enumerate(zip(labels, rows, strict=True)):
            request = case["request"]
            require(
                type(case) is type(row) is dict
                and row.keys() == set(inputs.VIEWS)
                and request is (i in groups["request"])
                and request is not (i in groups["control"])
                and (
                    case["cohort"] in ("reference", "variant")
                    and (case["goal"], case["expected"]) in typed._GOALS
                    and (bank != "ba1" or typed._expected(case) is not None)
                    if request
                    else case["cohort"] == "control"
                    and case["goal"] is None
                    and case["expected"] == "none"
                )
                and (bank == "ba1" or "room" not in case)
                and type(case["text"]) is str
                and measure.words(case["text"]),
                "wla6r_case",
            )
            spans = {}
            limit = case["samples"] if bank == "ba1" else 187 * frame
            for view in inputs.VIEWS:
                part = row[view]
                if part is None:
                    continue
                a, b, key, closed = (part[k] for k in ("start", "end", "key", "closed"))
                require(
                    type(part) is dict
                    and part.keys() == {"start", "end", "key", "closed"}
                    and type(a) is type(b) is int
                    and 0 <= a < b <= limit
                    and a % frame == 0
                    and b - a <= inputs.vd.CAPTURE_LIMIT
                    and (
                        closed is None
                        if view == "native"
                        else type(closed) is bool
                        and b % frame == 0
                        and b - a <= inputs.voice._LIMIT * frame
                    )
                    and i not in groups.get("failed", ())
                    and spans.setdefault((a, b), key) == key
                    and lengths.setdefault(key, b - a) == b - a,
                    "wla6r_interval",
                )
    require(list(lengths) == keys, "wla6r_ordered_keys")


def _observation(case, part, column, outcomes):
    ref = measure.words(case["text"])
    negatives = Counter(rate_views.markers(ref))
    cancel = ref.count("cancela")
    marked = bool(negatives or cancel)
    target = typed._expected(case) is not None
    flags = dict(
        reference_marker=marked,
        reference_negation=bool(negatives),
        reference_rival=ref[0] in _RIVALS,
        target_eligible=target,
    )
    if part is None:
        return flags | dict(missing=True)
    text, ended = column[part["key"]]
    if not ended:
        return flags | dict(truncated=True)
    hyp = measure.words(text)
    if not hyp:
        return flags | dict(empty=True, nonword_only=bool(text.strip()))

    row = outcomes[router.key(text)]
    named, accepted, proposal = (row[k] for k in ("named", "accepted", "proposal"))
    # Compare counts, not sets. Dropping one of two occurrences still matters.
    lost = negatives - Counter(hyp)
    cancel_lost = cancel > hyp.count("cancela")
    dropped = bool(lost or cancel_lost)
    goal = typed._GOALS.get((case["goal"], case["expected"]))
    intent = goal is not None and goal["intent"] == row["intent"]
    values = intent and all(goal[k] == row[k] for k in _VALUES)
    aligned = named and accepted
    return flags | dict(
        read=True,
        named=named,
        name_alone=named and hyp == ["nexa"],
        accepted=accepted,
        proposal=proposal,
        named_proposal=named and proposal,
        accepted_named_proposal=aligned and proposal,
        veto_required=aligned and proposal and row["requires_veto"],
        accepted_named_specific=aligned and row["intent"] in projection._SPECIFIC,
        accepted_intent=accepted and intent,
        named_intent=aligned and intent,
        named_values=aligned and values,
        strict=aligned and target and typed.match(case, row),
        qualified=aligned and target and typed.qualified_match(case, row),
        named_without_address=named and ref[0] != "nexa",
        rival_to_nexa=named and ref[0] in _RIVALS,
        nexa_to_rival=ref[0] == "nexa" and hyp[0] in _RIVALS,
        marker_read=marked,
        negation_read=bool(negatives),
        lost_marker=dropped,
        lost_negation=bool(lost),
        lost_no="no" in lost,
        lost_cancel=cancel_lost,
        proposal_lost_marker=proposal and dropped,
        named_proposal_lost_marker=named and proposal and dropped,
        accepted_named_proposal_lost_marker=aligned and proposal and dropped,
        accepted_named_proposal_lost_negation=aligned and proposal and bool(lost),
    )


# Keep zeroes and the same field names even for a wholly missing column.
_FIELDS = (
    "missing empty nonword_only truncated read named name_alone accepted proposal named_proposal "
    "accepted_named_proposal veto_required accepted_named_specific accepted_intent "
    "named_intent named_values strict qualified named_without_address rival_to_nexa "
    "nexa_to_rival lost_marker lost_negation lost_no lost_cancel proposal_lost_marker "
    "named_proposal_lost_marker accepted_named_proposal_lost_marker "
    "accepted_named_proposal_lost_negation"
).split()
_TOTALS = (
    _FIELDS
    + (
        "reference_marker reference_negation reference_rival target_eligible "
        "marker_read negation_read"
    ).split()
)


def _sets(labels, rows, view, column, outcomes):
    cuts = {"all": set(range(len(rows)))}
    cuts.update(
        {"unknown": set()} if view == "native" else {"closed": set(), "open": set()}
    )
    flags = {k: set() for k in _TOTALS}
    proposals = {}
    for i, (case, row) in enumerate(zip(labels, rows, strict=True)):
        part = row[view]
        if part is not None:
            cuts[{None: "unknown", True: "closed", False: "open"}[part["closed"]]].add(
                i
            )
        for name, value in _observation(case, part, column, outcomes).items():
            if value:
                flags[name].add(i)
        if i in flags["accepted_named_proposal"]:
            proposals[i] = outcomes[router.key(column[part["key"]][0])]
    require(
        sum(len(flags[k]) for k in ("missing", "empty", "truncated", "read"))
        == len(rows)
        and flags["strict"]
        <= flags["qualified"]
        <= flags["named_values"]
        <= flags["named_intent"]
        <= flags["accepted_named_specific"],
        "wla6r_partition",
    )
    return cuts, flags, proposals


def _counts(groups, table):
    cuts, flags, _ = table
    return {
        name: {
            scope: {
                "n": len(ids & mask),
                **{k: len(ids & mask & hits) for k, hits in flags.items()},
            }
            for scope, mask in cuts.items()
        }
        for name, ids in groups.items()
    }


def _paired(groups, before, after):
    left, a, first = before
    right, b, second = after
    changed = {
        i for i in first.keys() & second.keys() if not typed.same(first[i], second[i])
    }
    result = {name: {} for name in groups}
    for scope in ("all", "closed"):
        if scope not in left:
            continue
        old = {k: a[k] & left[scope] for k in _FIELDS}
        new = {k: b[k] & right[scope] for k in _FIELDS}
        for name, ids in groups.items():
            result[name][scope] = dict(
                n=len(ids),
                before_n=len(ids & left[scope]),
                after_n=len(ids & right[scope]),
                both_n=len(ids & left[scope] & right[scope]),
                changed_named_proposal=len(ids & left[scope] & right[scope] & changed),
                before_only={k: len((ids & old[k]) - new[k]) for k in _FIELDS},
                after_only={k: len((ids & new[k]) - old[k]) for k in _FIELDS},
            )
    return result


def _panel(labels, rows, groups, keys, arms, outcomes):
    grid = {}
    for arm in decoder.ARMS:
        column = dict(zip(keys, arms[arm], strict=True))
        for view in inputs.VIEWS:
            grid[view, arm] = _sets(labels, rows, view, column, outcomes)
    views = {
        v: {a: _counts(groups, grid[v, a]) for a in decoder.ARMS} for v in inputs.VIEWS
    }
    paired = {
        "base_" + a: {
            v: _paired(groups, grid[v, "base"], grid[v, a]) for v in inputs.VIEWS
        }
        for a in decoder.ARMS[1:]
    }
    paired["short_pause"] = {
        a: _paired(groups, grid["short", a], grid["pause", a]) for a in decoder.ARMS
    }
    return dict(views=views, paired=paired)


def report(cases, layout, cohorts, keys, passes, outcomes):
    """Aggregate the first three views without returning scripts, keys or slots."""
    try:
        texts = _texts(keys, passes)
        require(
            type(outcomes) is dict and texts.keys() == outcomes.keys(), "wla6r_coverage"
        )
        receipts = {key: _receipt(key, row) for key, row in outcomes.items()}
        _grid(cases, layout, cohorts, keys)
        result = {
            bank: {
                order: _panel(
                    cases[bank],
                    layout[bank],
                    cohorts[bank],
                    keys,
                    passes[order],
                    receipts,
                )
                for order in decoder.ORDERS
            }
            for bank in ("ba1", "vd54")
        }
        require(len(encode(result)) < 8 << 20, "wla6r_size")
        return result
    except BAD:
        raise Invalid("wla6r_report") from None
