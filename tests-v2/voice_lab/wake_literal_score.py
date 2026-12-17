"""WN9-M. Compare four absolute CTC masses with WN6 on authenticated slots.

The caller seals both passes, their positional inputs and WN6 reference votes.
Bare numbers do not identify a slot. No decision here grants any authority.

Only literal hits with both attributes and full coverage count as
correct_complete. Paired gains/losses use direction alone, since WN6 cannot
identify the object. A variant can retain that direction while independently
failing the literal gate. Without a window, neither model gets a vote.
The four disjoint groups are literal, variants, other_requests and controls.
In FJ1 'other_request' within by_control retains the original control label.
The five paired outcomes on closed windows are agreed, switched, new, removed
and both_abstained. An agreement compares the direction only.
"""

from collections import Counter, defaultdict
import math
from typing import NamedTuple

from experiment import Invalid, require
import wake_complete_score as wn6
import wake_encoder_votes as encoder

_CLASSES = ("on_light", "off_light", "on_desk", "off_desk")
_EXPECTED = dict(zip(("on", "off", "room_on", "room_off"), _CLASSES, strict=True))
_BA15 = ("off_light",) * 4 + ("on_light", "on_light", "off_desk", "on_desk")
_RULES = dict(
    literal=0.01, agreement=0.01, floor_1e_6=1e-6, floor_1e_4=1e-4, floor_1e_1=0.1
)
# Disjoint: literal switches, other switches, other requests, controls.
_COUNTS = {
    "ba15": (64, 64, 64, 960),
    "wn4v": (0, 32, 32, 320),
    "fj1": (30, 80, 112, 982),
}
_LITERAL = {
    "ba15": dict.fromkeys(_CLASSES, 16),
    "wn4v": {},
    "fj1": dict.fromkeys(("f01", "f02", "f03", "f04", "f05"), 6),
}
_BLOCK = ("outside_positive", "wrong_direction", "wrong_object", "incomplete_positive")


class _Wave(NamedTuple):
    target: str | None
    literal: str | None
    control: str | None
    left: bool
    right: bool
    old: str | None
    masses: tuple | None


def _reference(bench, c):
    if bench == "fj1":
        target = _EXPECTED.get(c["expected"])
        literal = c["goal"] if target and c["cohort"] == "reference" else None
        return target, literal, c["control"]
    if c["category"] != "request":
        return None, None, c["category"]
    i = c["item"]
    if bench == "ba15":
        target = _BA15[i] if i < len(_BA15) else None
        return target, target if i in (0, 4, 6, 7) else None, None
    return _EXPECTED.get(i), None, None


def _slots(bank, masses, votes):
    require(
        type(masses) is type(votes) is list
        and len(masses) == len(votes) == 2567
        and all(
            type(m) is tuple
            and len(m) == 4
            and all(map(wn6._prob, m))
            and math.fsum(m) <= 1 + 1e-9
            for m in masses
        )
        and all(
            type(p) is tuple
            and len(p) == 3
            and all(map(wn6._prob, p))
            and abs(sum(p) - 1) <= 1e-6
            for p in votes
        ),
        "wn9_numeric",
    )
    # Checks slot order, identity, PCM, trace intervals and closure masks.
    ready = encoder._population(bank)
    groups = {}
    cursor = 0
    for bench in _COUNTS:
        fj = bench == "fj1"
        rows = bank.journey_rows if fj else bank.before[bench]
        cases = bank.cases.values() if fj else rows
        group = []
        for c, r in zip(cases, rows, strict=True):
            m = p = None
            if r["trace"]["result"] == "closed":
                m, p = masses[cursor], votes[cursor]
                cursor += 1
            target, literal, control = _reference(bench, c)
            if fj:
                r = dict(
                    r,
                    voice=int(c["id"].split("-")[1]),
                    profile=c["profile"],
                    onset=c["onset"],
                    end=c["end"],
                    category=control or "request",
                    item=c["expected"],
                )
            old = wn6._observe(dict(r, probs=p), "alone")
            require(
                old["target"] == (target.partition("_")[0] if target else "control"),
                "wn9_target",
            )
            group.append(
                _Wave(
                    target,
                    literal,
                    control,
                    old["cut_start"],
                    old["cut_end"],
                    old["prediction"],
                    m,
                )
            )
        require(sum(w.masses is not None for w in group) == ready[bench], "wn9_mask")
        require(
            Counter(w.literal for w in group if w.literal) == _LITERAL[bench],
            "wn9_literals",
        )
        groups[bench] = group
    require(cursor == len(masses), "wn9_count")
    return groups


def _choice(m, floor):
    if m is None:
        return None
    best = max(m)
    i = m.index(best)
    if best >= floor and best > 4 * math.fsum(m[:i] + m[i + 1 :]):
        return _CLASSES[i]
    return None


def _metrics(w, floor, agreement):
    choice = _choice(w.masses, floor)
    sense = choice.partition("_")[0] if choice else None
    veto = agreement and sense is not None and sense != w.old
    if agreement and sense != w.old:
        sense = choice = None
    closed = w.masses is not None
    cut = w.left or w.right
    full = closed and not cut
    yes = choice is not None
    prior = w.old is not None
    expected = w.target.partition("_")[0] if w.target else None
    old_hit = prior and w.old == expected
    hit = yes and sense == expected
    return dict(
        n=1,
        closed=closed,
        without_window=not closed,
        covered=full,
        cut_start=w.left,
        cut_end=w.right,
        cut_both=w.left and w.right,
        eligible=w.target is not None,
        abstained=not yes,
        closed_abstained=closed and not yes,
        positive=yes,
        **{name: choice == name for name in _CLASSES},
        correct_direction=hit,
        correct_direction_complete=hit and full,
        correct_complete=full and w.literal is not None and choice == w.target,
        wrong_direction=yes and expected is not None and not hit,
        wrong_object=yes
        and w.target is not None
        and choice.partition("_")[2] != w.target.partition("_")[2],
        incomplete_positive=yes and cut,
        outside_positive=yes and w.literal is None,
        control_positive=yes and w.control is not None,
        other_request_positive=yes and w.control is None and w.target is None,
        wn6_positive=prior,
        wn6_correct_direction=old_hit,
        wn6_correct_direction_complete=old_hit and full,
        wn6_incomplete_positive=prior and cut,
        wn6_wrong_direction=prior and expected is not None and not old_hit,
        wn6_exposed=prior and expected is None,
        both_abstained=closed and not prior and not yes,
        agreed=yes and sense == w.old,
        switched=yes and prior and sense != w.old,
        agreement_opposite=veto and prior,
        agreement_missing=veto and not prior,
        new=yes and not prior,
        removed=prior and not yes,
        gained_direction=hit and not old_hit,
        lost_direction=old_hit and not hit,
        gained=full and hit and not old_hit,
        lost=full and old_hit and not hit,
        retained=full and hit and old_hit,
    )


def _views(bench, group, floor, agreement):
    parts = defaultdict(list)
    tables = {k: defaultdict(list) for k in ("by_control", "by_literal", "by_target")}
    for w in group:
        counters = _metrics(w, floor, agreement)
        parts["total"].append(counters)
        if w.control is not None:
            parts["controls"].append(counters)
            tables["by_control"][w.control].append(counters)
        elif w.target is None:
            parts["other_requests"].append(counters)
        else:
            tables["by_target"][w.target].append(counters)
            if w.literal is None:
                parts["variants"].append(counters)
            else:
                parts["literal"].append(counters)
                tables["by_literal"][w.literal].append(counters)
                if w.target == "off_light":
                    parts["off_literal"].append(counters)
    groups = ("literal", "variants", "other_requests", "controls")
    require(tuple(len(parts[g]) for g in groups) == _COUNTS[bench], "wn9_groups")

    def cell(rows):
        return {k: sum(row[k] for row in rows) for k in parts["total"][0]}

    return dict(
        **{k: cell(parts[k]) for k in ("total", *groups, "off_literal")},
        **{
            k: {tag: cell(rows) for tag, rows in sorted(table.items())}
            for k, table in tables.items()
        },
    )


def _rule(groups, floor, agreement):
    issues = []
    views = {}
    for name, group in groups.items():
        view = views[name] = _views(name, group, floor, agreement)
        issues.extend(name + "_" + k for k in _BLOCK if view["total"][k])
        if name != "wn4v" and not view["off_literal"]["correct_complete"]:
            issues.append(name + "_no_off_literal")
    return dict(**views, blockers=sorted(issues), discard=bool(issues))


def summarize(bank, masses, votes):
    """Only the primary literal rule sets discard for this narrow verification.

    The new rule is not a replacement. Measure all losses versus WN6
    separately. The five joint outcomes are post-veto. Distinguish a
    vetoed conflict from absent WN6 support using the agreement counters.
    """
    try:
        groups = _slots(bank, masses, votes)
        rules = {
            name: _rule(groups, floor, name == "agreement")
            for name, floor in _RULES.items()
        }
        return dict(
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            rules=rules,
            blockers=list(rules["literal"]["blockers"]),
            discard=rules["literal"]["discard"],
        )
    except (
        Invalid,
        ArithmeticError,
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        RuntimeError,
    ):
        raise Invalid("wn9_score_invalid") from None
