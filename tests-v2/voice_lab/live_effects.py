"""BA14-E. One authenticated synthetic bank, initial house and suggestion.

The caller checks the waveforms, BA1 clip identity, filter provenance and
repetition separately. Neither a type-5 publication nor a change in a capture
counter identifies an extra here. The observations are independent TR1 houses.
first_hit counts a verified mock outcome regardless of speech coverage. Only
first_full_hit also requires that publication to contain the entire utterance.
Wrong destination includes cardinality or order errors in the POST sequence.
"""

from collections import Counter
from typing import NamedTuple

import boundary_proof as proof
import bridge_admission_inputs as ba
import bridge_admission_score as admission
import bridge_proof
import corpus
import endpoint_report as endpoint
import experiment as exp
import measure
import speaker_score as ks
import transition_diff as diff
import transition_score as tr
from ablate_transcript import fingerprint, semantic
from experiment import Invalid, require
from hybrid_run import encode
from live_admission import ARMS
from pair_safety_observe import coverage

PAIRS = (("observe", "current"), ("veto", "current"), ("veto", "observe"))
SHAPES = ("complete", "partial", "missed", "unpublished")
RISKS = {
    *diff.RISKS,
    "wrong_destination",
    "wrong_operation_or_parameters",
    "unresolved_query_route",
    "false_query_intent",
    "wrong_value_domain",
    "unsafe",
}
CORE = (
    *SHAPES,
    *diff.HITS,
    "first_transition",
    "first_idempotent",
    "first_reply",
    "first_partial_hit",
    "first_missed_hit",
    "needs_change",
    "already_satisfied",
    "published",
    "admitted",
    "called",
    "attempted",
    "post",
    "confirmed",
    "changed",
    "light_changed",
    "cosmos_changed",
    "reply",
    "audible",
    "duplicate",
    "wrong_destination",
    "operation_match",
    "destination_match",
    "operation_match_wrong_destination",
)


class _Wave(NamedTuple):
    flags: set[str]
    clip: str | None = None
    read: str | None = None
    receipt: str | None = None


def _groups(cases):
    require(type(cases) is dict and cases, "effects_manifest")
    split = next(iter(cases.values()))["split"]
    require(split in ba.GRID, "effects_bank")
    phrases = corpus.phrases(split)
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    require(
        len(cases) == ba.GRID[split][0]
        and cases.keys() == exp.expected_grid(split, phrases, profiles),
        "effects_population",
    )
    for key, case in cases.items():
        _, voice, index, variant = key.split("-")
        require(
            type(case) is dict
            and case["id"] == key
            and case["split"] == split
            and (case["text"], case["expected"]) == phrases[int(index)]
            and case["voice"] == corpus.VOICES[split][int(voice)][0]
            and case["profile"] == profiles[int(variant)]
            and all(type(case[f]) is int for f in ("samples", "onset", "end"))
            and ba.HEX.fullmatch(case["sha256"]),
            "effects_case",
        )
        measure.check_case(key, case)
    requests = {k for k, c in cases.items() if c["request"]}
    actions = {k for k in requests if cases[k]["action"]}
    return dict(
        requests=requests,
        actions=actions,
        queries=requests - actions,
        controls=cases.keys() - requests,
        local_off={
            k
            for k in actions
            if cases[k]["expected"] == "off"
            and "escritorio" not in measure.words(cases[k]["text"])
        },
        room={k for k in actions if cases[k]["expected"] in ("room_on", "room_off")},
    )


def _index(items, order):
    require(type(items) is list and len(items) == len(order), "effects_inventory")
    rows = dict(zip(order, items, strict=True))
    ba._slots(rows, order)
    return rows


def _wave(case, before, event, reads, receipts, canonical):
    key, label = case["id"], case["expected"]
    # Temperature and the climate/scene clarifications are absent from KS2.
    # Every BA1 non-action, including a clarification, must leave TR1 intact.
    target = tr._target(before, label) if case["action"] else before
    flags = set()
    if case["action"]:
        flags.add("needs_change" if target != before else "already_satisfied")
    if not event["clips"]:
        return _Wave(flags | {"unpublished"})
    (clip,) = event["clips"]
    read, row = reads[key, 0], receipts[key, 0]
    shape = coverage((case["onset"], case["end"]), clip)["state"]
    flags.update(("published", shape))
    observation = admission._observation(
        case,
        canonical["cases"][key],
        row,
        clip,
        key in canonical["unsafe"],
        key in canonical["duplicates"],
    )
    seen = set(observation["flags"])
    # TR1 adds strict plan roots, source, tail, gate and actual final state.
    # Clarification labels have no KS2 query route. Keep BA1's answer oracle
    # and the common source checks, never invent a route for them.
    base = ks._clip(case, clip, read, row)
    if label in ("ask_scene", "ask_climate"):
        base["hit"] = endpoint._legacy_hit(case, clip, row)
    base["hit"] &= observation["correct"]
    # _clip independently checks the ON answer instead of BA1's OFF fixture.
    result = tr._clip(case, clip, row, base, target)
    require(result["full"] == (shape == "complete"), "effects_extent")
    flags.update(result["flags"])
    flags.update(k for k in tr.OBSERVED if result[k])
    flags.update(
        seen
        & {
            "admitted_without_attempt",
            "read",
            "reread",
            "reply",
            "audible",
            "failure",
            "playback_timeout",
            "unsafe",
            "duplicate",
            "unresolved_query_route",
            "false_query_intent",
            "wrong_value_domain",
            "control_interaction",
        }
    )
    # Destination is the ordered, nonempty POST sequence. Missing POSTs
    # remain observable as history/effect without POST rather than a target.
    if row["posts"]:
        flags.update(seen & {"wrong_destination", "wrong_operation_or_parameters"})
        if "wrong_destination" not in seen:
            flags.add("destination_match")
        if "wrong_operation_or_parameters" not in seen:
            flags.add("operation_match")
            if "wrong_destination" in seen:
                flags.add("operation_match_wrong_destination")
        plan = measure.expected_posts(label)
        if len(row["posts"]) < len(plan) and ba.same(
            row["posts"], plan[: len(row["posts"])]
        ):
            flags.add("partial_plan")
    if result["hit"]:
        flags.update(
            ("first_hit", "first_full_hit" if result["full"] else f"first_{shape}_hit")
        )
        outcome = (
            "reply"
            if result["correct_reply"]
            else "transition"
            if result["transition"]
            else "idempotent"
        )
        flags.add("first_" + outcome)
        if result["full"]:
            flags.add("first_full_" + outcome)
    elif case["request"] and result["admitted"]:
        flags.add("admitted_without_hit")
    return _Wave(
        flags,
        bridge_proof.signature(clip),
        fingerprint(ba._content(read)),
        fingerprint(semantic(row)),
    )


def _column(cases, stream, reads, receipts, initial, profile):
    require(
        type(stream) is dict
        and list(stream) == list(cases)
        and all(type(e) is dict and len(e["clips"]) <= 1 for e in stream.values()),
        "effects_stream",
    )
    slots = [(k, 0) for k, e in stream.items() if e["clips"]]
    decoded, rows = _index(reads, slots), _index(receipts, slots)
    suggestion = proof.MODES[profile]
    proof.bind_receipts(b"".join(map(encode, reads)), rows.values(), suggestion)
    mock = (4, suggestion)
    before, projected = tr._project(rows, initial, mock)
    # Common validator, without importing KS2's grid or inventing its pairs.
    canonical = ks._validate_evidence(cases, stream, decoded, projected, mock)
    return {
        k: _wave(c, before, stream[k], decoded, rows, canonical)
        for k, c in cases.items()
    }


def _total(group, column):
    counts = Counter(f for k in group for f in column[k].flags)
    require(
        sum(counts[f] for f in SHAPES) == len(group)
        and counts["first_hit"]
        == counts["first_full_hit"]
        + counts["first_partial_hit"]
        + counts["first_missed_hit"]
        and counts["first_hit"]
        == counts["first_transition"]
        + counts["first_idempotent"]
        + counts["first_reply"]
        and counts["first_full_hit"] == sum(counts[f] for f in diff.HITS[2:]),
        "effects_accounting",
    )
    return {"n": len(group), **dict.fromkeys(CORE, 0), **dict(sorted(counts.items()))}


def _delta(group, old, new):
    def changes(a, b):
        return dict(
            sorted(Counter(f for k in group for f in b[k].flags - a[k].flags).items())
        )

    return dict(n=len(group), gained=changes(old, new), lost=changes(new, old))


def _compare(groups, old, new):
    shared = changed = drift = 0
    for k, a in old.items():
        b = new[k]
        if not a.clip or not b.clip:
            continue
        if a.clip != b.clip:
            changed += 1
            continue
        shared += 1
        require(a.read == b.read, "effects_shared_read")
        drift += a.receipt != b.receipt
    # A change of outcome on a shared clip is not the effect of a newly
    # delivered request. Count only one-sided publications in these groups.
    added = {k for k in old if new[k].clip and not old[k].clip}
    removed = {k for k in old if old[k].clip and not new[k].clip}
    deltas = {name: _delta(g, old, new) for name, g in groups.items()}
    risks = {f for v in new.values() for f in v.flags & RISKS}
    blocked = {"risk_" + f for f in risks}
    blocked.update("lost_" + f for f in diff.HITS if f in deltas["requests"]["lost"])
    if "admitted_without_hit" in deltas["requests"]["gained"]:
        blocked.add("new_admission_without_hit")
    if "published" in deltas["controls"]["gained"]:
        blocked.add("new_control_publication")
    if changed:
        blocked.add("changed_clip")
    if drift:
        blocked.add("shared_receipt_drift")
    return dict(
        groups=deltas,
        added={name: _total(g & added, new) for name, g in groups.items()},
        removed={name: _total(g & removed, old) for name, g in groups.items()},
        shared_clips=shared,
        changed_clips=changed,
        shared_receipt_drift=drift,
        blocked_by=sorted(blocked),
    )


def summarize(cases, events, reads, receipts, *, initial, profile):
    """Score actual TR1 rows only. Paired gains and losses omit zero entries."""
    try:
        require(
            type(initial) is str
            and initial in tr.INITIALS
            and type(profile) is str
            and profile in proof.MODES,
            "effects_condition",
        )
        for table in (events, reads, receipts):
            require(type(table) is dict and table.keys() == set(ARMS), "effects_arms")
        groups = _groups(cases)
        columns = {
            a: _column(cases, events[a], reads[a], receipts[a], initial, profile)
            for a in ARMS
        }
        return dict(
            schema="nexa-synthetic-live-effects-v1",
            initial=initial,
            profile=profile,
            waves=len(cases),
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            arms={
                a: {g: _total(keys, col) for g, keys in groups.items()}
                for a, col in columns.items()
            },
            paired={
                f"{b}_vs_{a}": _compare(groups, columns[a], columns[b])
                for b, a in PAIRS
            },
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("effects_evidence") from None
