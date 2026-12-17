"""WN10-E. Exact decision deltas and WN9 tables independent of WN6 votes."""

from collections import Counter
import math

import numpy as np

from experiment import require
from hybrid_run import encode
from private_literal_drift_inputs import BANKS, data, judge

THRESHOLDS = ("floor_1e_4", "literal", "floor_1e_1")
CLASSES = (None, *judge._CLASSES)
COUNTERS = (
    "n",
    "closed",
    "without_window",
    "covered",
    "cut_start",
    "cut_end",
    "cut_both",
    "eligible",
    "abstained",
    "closed_abstained",
    "positive",
    *judge._CLASSES,
    "correct_direction",
    "correct_direction_complete",
    "correct_complete",
    "wrong_direction",
    "wrong_object",
    "incomplete_positive",
    "outside_positive",
    "control_positive",
    "other_request_positive",
)


def posterior_delta(old, new):
    """No class trajectories or logits leave this reduction."""
    for value in (old, new):
        data.prior.front._prob(value, len(old))
    diff = np.abs(new.astype(np.float64) - old)
    return dict(
        frames=len(old),
        changed_cells=int(np.count_nonzero(diff)),
        changed_frames=int(np.count_nonzero(diff.any(axis=1))),
        changed_argmax=int(np.count_nonzero(old.argmax(axis=1) != new.argmax(axis=1))),
        max_abs=float(diff.max()),
        mean_abs=float(diff.mean()),
        max_frame_l1=float(diff.sum(axis=1).max()),
    )


def evidence(masses):
    require(
        type(masses) is tuple
        and len(masses) == 4
        and all(type(v) is float and 0 <= v <= 1 for v in masses)
        and math.fsum(masses) <= 1 + 1e-10,
        "drift_masses",
    )
    best = max(masses)
    i = masses.index(best)
    rivals = math.fsum(masses[:i] + masses[i + 1 :])
    return dict(
        masses=masses,
        best=best,
        winner=judge._CLASSES[i] if masses.count(best) == 1 else None,
        rivals=rivals,
        dominance_margin=best - 4 * rivals,
        dominates=best > 4 * rivals,
    )


def choice(masses, rule):
    return judge._choice(masses, judge._RULES[rule])


def explain(old, new, rule):
    """Separate every changed predicate; several can change on the same window."""
    a, b = evidence(old), evidence(new)
    floor = judge._RULES[rule]
    previous, current = choice(old, rule), choice(new, rule)
    events = []
    if (a["best"] >= floor) != (b["best"] >= floor):
        events.append("floor")
    if a["dominates"] != b["dominates"]:
        events.append("rivals")
    if a["winner"] != b["winner"]:
        events.append("winner")
    require(previous == current or events, "drift_unexplained")
    return dict(
        floor=floor,
        before=previous,
        after=current,
        changed=previous != current,
        before_margin=a["best"] - floor,
        after_margin=b["best"] - floor,
        predicates_changed=events,
    )


def _independent(node):
    # Read only counters independent of WN6. WN7 did not retain its individual
    # posterior votes, and the "wn6" column in WN8 describes another model.
    if not isinstance(node, dict):
        return node
    if "n" in node:
        return {k: node[k] for k in COUNTERS}
    return {k: _independent(v) for k, v in node.items()}


def _wave(bank, case):
    target, literal, control = judge._reference(bank, case)
    t = case["trace"]
    closed = t["result"] == "closed"
    return judge._Wave(
        target,
        literal,
        control,
        closed and t["start"] * 1280 > case["onset"],
        closed and t["end"] * 1280 < case["end"],
        None,
        None,
    )


def _truth(bank, case, wave):
    return dict(
        expected=wave.target,
        literal=wave.literal,
        control=wave.control,
        category=(
            "control"
            if wave.control
            else "other_request"
            if not wave.target
            else "literal"
            if wave.literal
            else "variant"
        ),
        item=case["expected"] if bank == "fj1" else case["item"],
        profile=case["profile"],
        split=case.get("split"),
        goal=case.get("goal"),
        cut_start=wave.left,
        cut_end=wave.right,
    )


def _vote(masses):
    ids = [CLASSES.index(choice(masses, rule)) for rule in THRESHOLDS]
    return [ids[0], sum(bool(i) for i in ids)]


def _change(k, bank, pos, case, wave, new, delta):
    old = wave.masses
    per_rule = {}
    for rule in THRESHOLDS:
        item = explain(old, new, rule)
        floor = judge._RULES[rule]
        left = judge._metrics(wave, floor, False)
        right = judge._metrics(wave._replace(masses=new), floor, False)
        per_rule[rule] = dict(
            **item,
            introduced=[c for c in COUNTERS if right[c] and not left[c]],
            removed=[c for c in COUNTERS if left[c] and not right[c]],
        )
    return dict(
        slot=k,
        bank=bank,
        position=pos,
        truth=_truth(bank, case, wave),
        before=dict(**evidence(old), vote=_vote(old)),
        after=dict(**evidence(new), vote=_vote(new)),
        mass_delta=[b - a for a, b in zip(old, new, strict=True)],
        posterior=delta,
        rules=per_rule,
    )


def reconcile(history, historical, receipt, masses, rechecked):
    """An unchanged decision reuses only its old gate outcomes, never a claimed new score."""
    old, new = ({b: [] for b in BANKS} for _ in range(2))
    changes = []
    count = 0
    positions = set()
    require(
        len(receipt["rows"]) == len(masses) == data.SIZE
        and tuple(judge._RULES[k] for k in THRESHOLDS) == (1e-4, 1e-2, 1e-1),
        "drift_inventory",
    )
    for bank in BANKS:
        for pos, case in enumerate(history[bank]):
            wave = _wave(bank, case)
            before = after = wave
            trace = case["trace"]
            if trace["result"] == "closed":
                key, vote, _ = receipt["rows"][count]
                require(
                    key[:2] == [bank, pos]
                    and key[3] == (trace["end"] - trace["start"]) * 1280,
                    "drift_order",
                )
                before = after = wave._replace(masses=masses[count])
                if _vote(before.masses) != vote:
                    positions.add(count)
                    require(count in rechecked, "drift_missing")
                    fresh, delta = rechecked[count]
                    after = wave._replace(masses=fresh)
                    changes.append(
                        _change(count, bank, pos, case, before, fresh, delta)
                    )
                require(_vote(after.masses) == vote, "drift_replay_vote")
                count += 1
            old[bank].append(before)
            new[bank].append(after)
    require(count == data.SIZE and set(rechecked) == positions, "drift_excess")

    rules = {}
    for i, name in enumerate(THRESHOLDS, 1):
        floor = judge._RULES[name]
        a, b = (_independent(judge._rule(g, floor, False)) for g in (old, new))
        require(
            encode(a) == encode(_independent(historical[name])), "drift_wn9_recount"
        )
        events = [c for c in changes if c["rules"][name]["changed"]]
        require(
            len(events) == receipt["differences"][f"changed_{i}"], "drift_disagreement"
        )
        rules[name] = dict(
            floor=floor,
            changes=len(events),
            by_bank=dict(Counter(c["bank"] for c in events)),
            added=sum(c["rules"][name]["before"] is None for c in events),
            withdrawn=sum(c["rules"][name]["after"] is None for c in events),
            switched=sum(
                c["rules"][name]["before"] is not None
                and c["rules"][name]["after"] is not None
                for c in events
            ),
            before=a,
            after=b,
        )
    total = sum(len(v) for v in old.values())
    return dict(
        waves=total,
        closed=count,
        without_window=total - count,
        discordant_windows=len(changes),
        requires_analysis=receipt["needs_analysis"],
        changes=changes,
        rules=rules,
    )
