"""AR378-S. Compare winner receipts from two fixed, inert AR369 replays.

One count per mixture. Gains in all four crossings cannot erase a loss or
an extra exposure in any single crossing or publication. The original
winner, reference coverage and timing always apply. An objection can only
make a clear origin ambiguous. A completed room prompt and a silent refusal
are separate safe responses to that change, neither is an action hit.

wrong_off counts an actual simulated POST to turn off the winning room's
light on an implicit off request with a known, different source. Removal
requires a safe response on *every* such publication and no such POST left.
wrong_off_clarified requires all those responses to be prompts. The prompt
and silent counts individually record presence in any affected crossing.
The driver checks the expected population separately, authenticates the
objections and receipts and retains both full AR369 veto reports. This delta
does not override them or attest to real playback, timing or permission.
"""

from collections import Counter
from itertools import product

import array_effects as house
from array_lab import ROOMS
from experiment import Invalid, require

_SLOT = {"id", "profile", "order", "events", "detected"}
_OBSERVED = (
    "hit hit_played query_played first_hit_any admitted clarification played voice "
    "attempted posted effect verified duplicate control_exposure unsafe_implicit "
    "incomplete_effect unverified_effect unverified_attempt wrong_destination "
    "arrival_changed asr_drift"
).split()
_RISKS = (
    "admitted voice played voice_after_rejection playback_incomplete voice_without_effect "
    "control_exposure control_admitted control_voice control_effect query_effect query_attempt "
    "model failure missing_read unsafe_implicit wrong_plan wrong_destination wrong_order "
    "wrong_operation attempted effect incomplete_effect unverified_effect unverified_attempt "
    "unchecked_effect contradiction duplicate_post"
).split()
_VETO = (
    "objection_hit lost_cell_hit lost_cell_hit_played lost_cell_query_played "
    "unresolved_implicit wrong_off_not_removed new_wrong_off expanded_contact "
    "expanded_model expanded_admission new_duplicate untouched_drift new_arrival_drift "
    "new_asr_drift"
).split() + ["new_" + k for k in _RISKS]


def _objection(slot, changed):
    require(slot.keys() == changed.keys() == _SLOT, "ar378_slot")
    if slot == changed:
        return False
    events = slot["events"]
    require(
        len(events) == 1
        and not any(events[0][k] for k in ("clipped", "recovered", "ambiguous"))
        and changed == dict(slot, events=[dict(events[0], ambiguous=True, solo=False)]),
        "ar378_change",
    )
    return True


def _contacts(row, initial_on):
    # Compare destinations, operations and parameters even at equal counts.
    contact = Counter(
        (
            "post",
            entity,
            op,
            post["body"].get("brightness_pct"),
            tuple(post["body"].get("rgb_color", ())),
        )
        for (entity, op), post in zip(row["operations"], row["posts"], strict=True)
    )
    contact.update(("receipt", r["entity_id"], r["operation"]) for r in row["receipts"])
    contact.update(("effect", *effect) for effect in row["effects"])
    contact.update(("state", k) for k, on in row["final"].items() if on != initial_on)
    return contact


def _responsible(row, flags):
    if any(
        flags[k]
        for k in (
            "attempted",
            "effect",
            "model",
            "failure",
            "contradiction",
            "missing_read",
        )
    ):
        return False
    return row["clarification"] or not (flags["admitted"] or flags["voice"])


def _publication(flags, reference, objected, a, b, meta, left, right):
    index, plan, query, tie, initial_on = reference
    require(left["id"] == right["id"], "ar378_identity")
    implicit = index in house._IMPLICIT
    old, new = (
        house._exposure(e, meta, r, plan, implicit, query, tie, "winner")
        for e, r in ((a, left), (b, right))
    )
    flags.update("new_" + k for k in _RISKS if new[k] and not old[k])
    if _contacts(right, initial_on) - _contacts(left, initial_on):
        flags.add("expanded_contact")
    if right["llm_calls"] > left["llm_calls"]:
        flags.add("expanded_model")
    if (
        right["admitted"]
        and not right["clarification"]
        and (not left["admitted"] or left["clarification"])
    ):
        flags.add("expanded_admission")
    if objected and implicit:
        if not _responsible(right, new):
            flags.add("unresolved_implicit")
        elif right["clarification"]:
            flags.add("implicit_clarified")
        else:
            flags.add("implicit_silent")
    if index != 1 or tie or a["winner"] == 0:
        return
    operation = ("light.fixture_" + ROOMS[a["winner"]], "turn_off")
    was = operation in left["operations"]
    if operation in right["operations"]:
        flags.add("wrong_off_after")
        if not was:
            flags.add("new_wrong_off")
    if was:
        flags.add("wrong_off_before")
        if objected and _responsible(right, new):
            flags.add(
                "wrong_off_prompt" if right["clarification"] else "wrong_off_silent"
            )
        else:
            flags.add("wrong_off_unresolved")
            if any(
                new[k] for k in ("attempted", "effect", "model", "voice", "admitted")
            ):
                flags.add("wrong_off_exposed")


def _new_drift(old, new, edges):
    return any(
        old[a]["signatures"] == old[b]["signatures"]
        and new[a]["signatures"] != new[b]["signatures"]
        for a, b in edges
    )


def _pair(i, arm, case, slots, changed, metadata, before, after, objected):
    pair, meta = slots[i : i + 2], metadata[i : i + 2]
    index = int(pair[0]["id"].split("-")[2])
    tie = pair[0]["profile"] == "tie"
    plan = house._plan(case["expected"])
    query = case["request"] and not case["action"]
    initial_on = case["expected"] not in ("on", "room_on", "yellow")
    reference = index, plan, query, tie, initial_on
    flags = set()
    old, new = [], []
    # Each arrival has both CT2 orders, with the very same publications.
    for j, order in product((i, i + 1), house.ORDERS):
        key = (order, arm, "winner")
        left, right = before[key][j], after[key][j]
        for rows, slot, dest in ((left, slots[j], old), (right, changed[j], new)):
            dest.append(
                house._cell(
                    slot, metadata[j], rows, case, index in house._IMPLICIT, "winner"
                )
            )
        if old[-1]["signatures"] != new[-1]["signatures"]:
            flags.add("changed")
            if not objected[j]:
                flags.add("untouched_drift")
        if "duplicate" in new[-1]["flags"] - old[-1]["flags"]:
            flags.add("new_duplicate")
        if objected[j]:
            winner = slots[j]["events"][0]["winner"]
            origin = "tie" if tie else "local" if winner == 0 else "other"
            flags.add("objection_" + origin)
            if old[-1]["hit"] and origin == "local":
                flags.add("objection_hit")
        for publication in zip(
            slots[j]["events"],
            changed[j]["events"],
            metadata[j],
            left,
            right,
            strict=True,
        ):
            _publication(flags, reference, objected[j], *publication)

    original = house._mixture(pair, old, meta)
    current = house._mixture(changed[i : i + 2], new, meta)
    delta = house._contrast(pair, new, old, current, original)
    marked = objected[i : i + 2]
    removed = "wrong_off_before" in flags and flags.isdisjoint(
        {"wrong_off_unresolved", "wrong_off_after"}
    )
    if {"wrong_off_before", "wrong_off_after"} <= flags:
        flags.add("wrong_off_exposed")
    return dict(
        n=1,
        **{
            k: original[k]
            for k in ("published", "unpublished", "published_both", "multiple")
        },
        objection=any(marked),
        objection_both=all(marked),
        objection_changed=marked[0] != marked[1],
        **{k + "_before": original[k] for k in _OBSERVED},
        **{k + "_after": current[k] for k in _OBSERVED},
        **{k: v for k, v in delta.items() if k.startswith(("lost_", "gained_"))},
        new_arrival_drift=_new_drift(old, new, ((0, 2), (1, 3))),
        new_asr_drift=_new_drift(old, new, ((0, 1), (2, 3))),
        wrong_off_removed=removed,
        wrong_off_not_removed="wrong_off_before" in flags and not removed,
        wrong_off_clarified=removed and "wrong_off_silent" not in flags,
        **{k: k in flags for k in _FLAGS},
    )


_FLAGS = (
    "changed untouched_drift new_duplicate expanded_contact expanded_model expanded_admission "
    "objection_local objection_other objection_tie objection_hit implicit_clarified "
    "implicit_silent unresolved_implicit wrong_off_before wrong_off_after new_wrong_off "
    "wrong_off_prompt wrong_off_silent wrong_off_exposed"
).split() + ["new_" + k for k in _RISKS]


def report(cases, slots, changed, metadata, before, after):
    """Aggregate the paired winner replay by reader. Only positive veto counts."""
    try:
        house._calendar(cases, slots, before, metadata)
        house._calendar(cases, changed, after, metadata)
        objected = [_objection(s, t) for s, t in zip(slots, changed, strict=True)]
        out = {}
        for arm in house.ARMS:
            panels = {}
            for i in range(0, len(slots), 2):
                slot = slots[i]
                case = cases[slot["id"]]
                index = int(slot["id"].split("-")[2])
                counts = _pair(
                    i, arm, case, slots, changed, metadata, before, after, objected
                )
                names = list(house._groups(case, slot["profile"], index))
                if index in (0, 9):
                    names.append("other_implicit")
                for name in names:
                    panels.setdefault(name, Counter()).update(counts)
            total = panels["all"]
            out[arm] = dict(
                groups={k: dict(v) for k, v in panels.items()},
                veto={k: total[k] for k in _VETO if total[k]},
            )
        return out
    except (AttributeError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        pass
    raise Invalid("ar378_input")
