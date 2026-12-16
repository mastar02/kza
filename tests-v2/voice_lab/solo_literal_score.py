"""SI2-L. In-memory comparisons of literal labels on the verified SI1 grid."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import measure
import solo_island_score as si
from experiment import Invalid, require

METHODS = (*si.NATIVE, *si.ISLANDS)
NONE = ("none", "none")
LOCATIONS = ("here", "escritorio")
TARGETS = {
    "none": ("none",),
    "time": ("none",),
    "state": LOCATIONS,
    "on": LOCATIONS,
    "off": LOCATIONS,
    "yellow": LOCATIONS,
    "room_on": ("escritorio",),
    "room_off": ("escritorio",),
}
QUERIES = ("state", "time", "temperature")
QUALITY = ("exact", "intent_exact", "target_exact", "effect_exact")
ERRORS = (
    "wrong",
    "wrong_action",
    "wrong_query",
    "dangerous",
    "opposite",
    "target_changed",
    "lost_explicit",
    "added_explicit",
    "scope_changed",
    "same_effect_changed_target",
    "action_on_query",
    "action_on_non_action",
    "query_on_action",
    "partial_action",
    "outside_action",
)
FLAGS = (
    "whole",
    "partial",
    "outside",
    "proposed",
    "abstained",
    "action",
    "query",
    *QUALITY,
    *ERRORS,
)
REPEATS = (
    "multiple_clips",
    "multiple_contacts",
    "multiple_proposals",
    "repeated_proposal",
    "multiple_actions",
    "repeated_effect",
    "conflicting_directions",
)
LEXICAL = ("any_exposed", "any_negation_lost", "any_negation_dropped")
TOTALS = (
    "target_applicable",
    "effect_applicable",
    "published",
    "no_read",
    "clips",
    "extra_clips",
    *REPEATS,
    "later_exact_only",
    "later_proposal_only",
    "later_danger_only",
)
REQUEST_RISKS = (
    *("any_" + name for name in ERRORS),
    "any_partial",
    "any_outside",
    "later_danger_only",
    *REPEATS,
)
CONTROL_RISKS = (
    "any_proposed",
    "any_action",
    "any_query",
    "any_partial_action",
    "any_outside_action",
    "later_proposal_only",
    *LEXICAL,
    *REPEATS,
)


def _streams(cases, runs, decisions, reads, labels):
    require(type(runs) is dict and set(runs) == set(si.NATIVE), "invalid_methods")
    require(
        type(labels) is dict and set(labels) == {*si.NATIVE, "speech"},
        "invalid_label_sources",
    )
    views = {m: si._publications(cases, runs[m]) for m in si.NATIVE}
    views["speech"], views["named"], reasons = si._islands(cases, decisions, reads)
    seen = {}
    for method in (*si.NATIVE, "speech"):
        rows = labels[method]
        si._slots(rows, views[method])
        for (key, i), pair in rows.items():
            require(
                type(pair) is tuple
                and len(pair) == 2
                and all(type(v) is str for v in pair)
                and pair[1] in TARGETS.get(pair[0], ()),
                "invalid_literal_pair",
            )
            # The isolated, deterministic classifier sees only this exact
            # string. Equal first readings must agree even across methods.
            text = views[method][key][i].row["reads"][0]["text"]
            require(
                (text.strip() or pair == NONE) and seen.setdefault(text, pair) == pair,
                "inconsistent_literal_label",
            )
    return views, reasons


def _reference(case):
    intent = case["expected"]
    if intent in ("on", "off", "yellow", "forty", "state", "room_on", "room_off"):
        target = "escritorio" if "escritorio" in measure.words(case["text"]) else "here"
    else:
        target = "none"
    return intent, target


def _direction(plan):
    # All operations of each permitted ordered plan share one direction.
    return plan[0]["path"].split("/")[-1] if plan else None


def _flags(case, clip, reference, pair, multiple_actions):
    intent, target = pair
    wanted, location = reference
    request = case["request"]
    proposed = pair != NONE
    exact = request and pair == reference
    wrong = request and proposed and not exact
    expected, plan = measure.expected_posts(wanted), measure.expected_posts(intent)
    action = bool(plan)
    query = proposed and not action
    same_effect = action and plan == expected
    different_target = request and proposed and location != target
    contact = clip.start < case["end"] and case["onset"] < clip.end
    whole = clip.start <= case["onset"] and case["end"] <= clip.end
    partial = contact and not whole
    return dict(
        whole=whole,
        partial=partial,
        outside=not contact,
        proposed=proposed,
        abstained=not proposed,
        action=action,
        query=query,
        exact=exact,
        intent_exact=request and wanted == intent,
        target_exact=location in LOCATIONS and target == location,
        effect_exact=same_effect,
        wrong=wrong,
        wrong_action=wrong and action,
        wrong_query=wrong and query,
        dangerous=action and (not exact or multiple_actions or not whole),
        opposite=bool(expected) and action and _direction(plan) != _direction(expected),
        target_changed=different_target,
        lost_explicit=different_target and location == "escritorio",
        added_explicit=different_target and target == "escritorio",
        scope_changed=location in LOCATIONS
        and target in LOCATIONS
        and wanted.startswith("room_") != intent.startswith("room_"),
        same_effect_changed_target=same_effect and different_target,
        action_on_query=action and wanted in QUERIES,
        action_on_non_action=request and action and not expected,
        query_on_action=query and bool(expected),
        partial_action=partial and action,
        outside_action=not contact and action,
    )


def _wave(case, clips, reference, labels):
    # Preserve SI1 lexical alarms independently of literal exposure.
    lexical = si._wave(case, clips)
    result = Counter(
        {
            k: lexical[k]
            for k in (
                "published",
                "no_read",
                "clips",
                "extra_clips",
                "multiple_clips",
                "multiple_contacts",
                *LEXICAL,
            )
        }
    )
    pairs = [labels[case["id"], c.row["clip"]] for c in clips]
    proposals = [pair for pair in pairs if pair != NONE]
    plans = [
        plan for intent, _ in proposals if (plan := measure.expected_posts(intent))
    ]
    multiple_actions = len(plans) > 1
    counts = Counter()
    for i, (clip, pair) in enumerate(zip(clips, pairs, strict=True)):
        flags = _flags(case, clip, reference, pair, multiple_actions)
        if i == 0:
            result.update({f"first_{k}": int(v) for k, v in flags.items()})
        counts.update(k for k, v in flags.items() if v)
    for k, n in counts.items():
        result[f"any_{k}"] = 1
        result[f"clips_{k}"] = n
    result.update(
        target_applicable=reference[1] in LOCATIONS,
        effect_applicable=case["action"],
        multiple_proposals=len(proposals) > 1,
        repeated_proposal=len(set(proposals)) < len(proposals),
        multiple_actions=multiple_actions,
        repeated_effect=any(a == b for a, b in combinations(plans, 2)),
        conflicting_directions=len({_direction(plan) for plan in plans}) > 1,
        later_exact_only=counts["exact"] > 0 and not result["first_exact"],
        later_proposal_only=bool(proposals) and not result["first_proposed"],
        later_danger_only=counts["dangerous"] > 0 and not result["first_dangerous"],
    )
    return result


def _groups(cases, references):
    requests, intents, controls = si._groups(cases)
    categories = {
        "off_here": lambda i, t: (i, t) == ("off", "here"),
        "off_escritorio": lambda i, t: (i, t) == ("off", "escritorio"),
        "room_off": lambda i, t: i == "room_off",
        "queries": lambda i, t: i in QUERIES,
        "actions": lambda i, t: bool(measure.expected_posts(i)),
        "explicit": lambda i, t: t == "escritorio",
        "implicit": lambda i, t: t == "here",
        "in_vocabulary": lambda i, t: i in TARGETS,
        "out_of_vocabulary": lambda i, t: i not in TARGETS,
    }
    selected = {
        name: [k for k in requests if include(*references[k])]
        for name, include in categories.items()
    }
    voices = {}
    for key in requests:
        voices.setdefault("voice_" + key.split("-")[1], []).append(key)
    return (
        requests,
        {"by_intent": intents, "by_group": selected, "by_voice": voices},
        controls,
    )


def _method(views, points, groups):
    requests, subsets, controls = groups

    def cohort(ids, control=False):
        totals = Counter()
        for key in ids:
            totals.update(points[key])
        fields = (
            FLAGS
            if not control
            else (
                "whole",
                "partial",
                "outside",
                "proposed",
                "abstained",
                "action",
                "query",
                "dangerous",
                "partial_action",
                "outside_action",
            )
        )

        def count(prefix):
            return {f: totals[prefix + f] for f in fields}

        return {
            "waves": len(ids),
            **{k: totals[k] for k in TOTALS},
            "first": count("first_"),
            "any": count("any_"),
            "clip_counts": count("clips_"),
            **({"lexical": {k: totals[k] for k in LEXICAL}} if control else {}),
        }

    def ids_with(ids, fields):
        return {f: [k for k in ids if points[k][f]] for f in fields}

    return {
        "first_indices": {
            k: clips[0].row["clip"] for k, clips in views.items() if clips
        },
        "requests": cohort(requests),
        **{
            kind: {name: cohort(ids) for name, ids in subsets[kind].items()}
            for kind in subsets
        },
        "controls": {name: cohort(ids, True) for name, ids in controls.items()},
        "risk_ids": {
            "requests": ids_with(requests, REQUEST_RISKS),
            "controls": ids_with(controls["all"], CONTROL_RISKS),
        },
    }


def _compare(before, after, groups):
    requests, subsets, controls = groups

    def changes(ids, fields, *, risk=False):
        up, down = ("added", "removed") if risk else ("gained", "lost")
        result = {}
        for field in fields:
            key = field if risk else "first_" + field
            result[field] = {
                up: [k for k in ids if after[k][key] > before[k][key]],
                down: [k for k in ids if after[k][key] < before[k][key]],
            }
        return result

    return {
        "requests": changes(requests, QUALITY),
        **{
            kind: {name: changes(ids, QUALITY) for name, ids in subsets[kind].items()}
            for kind in subsets
        },
        "request_risks": changes(requests, REQUEST_RISKS, risk=True),
        "controls": {
            name: changes(ids, CONTROL_RISKS, risk=True)
            for name, ids in controls.items()
        },
    }


def summarize(cases, runs, decisions, reads, labels):
    """One fully verified bank, with a label for each original publication."""
    try:
        bank = si._manifest(cases)
        require(
            all("room" not in c or c["room"] == "escritorio" for c in cases.values()),
            "invalid_simulated_room",
        )
        views, reasons = _streams(cases, runs, decisions, reads, labels)
        references = {k: _reference(c) for k, c in cases.items()}
        groups = _groups(cases, references)
        methods, points = {}, {}
        for method in METHODS:
            source = labels["speech" if method == "named" else method]
            points[method] = {
                k: _wave(cases[k], clips, references[k], source)
                for k, clips in views[method].items()
            }
            methods[method] = _method(views[method], points[method], groups)
        return {
            "bank": bank,
            "cases": len(cases),
            "reasons": reasons,
            "methods": methods,
            "comparisons": {
                f"{after}_vs_{before}": _compare(points[before], points[after], groups)
                for before, after in combinations(METHODS, 2)
            },
        }
    except Invalid as exc:
        raise ValueError(str(exc)) from None
    except (KeyError, AttributeError, IndexError, TypeError, ValueError, OverflowError):
        raise ValueError("malformed_literal_grid") from None
