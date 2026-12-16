"""PR6 pairs. Count observed veto opportunities independently of publications."""

from __future__ import annotations

from collections import Counter, defaultdict

import array_lab as lab
import array_tempo as cache
import array_tempo_matrix as matrix
import array_tempo_matrix_score as base
from experiment import require

ARMS = R, D = ("all_pr6r", "all_pr6d")
PR3, PR4 = "all_pr3", "all_pr4"


def _rejected(room):
    return sum(d["cause"] == "lab_secondary_yield" for d in room["drops"])


def check_witnesses(row):
    """Rejections may precede a veto query. A confirmed clear delivery cannot."""
    seen, allowed = Counter(), Counter()
    for check in row["vetoes"]:
        matrix._fields(check, "room tempo input reference relative allowed")
        r, tempo = check["room"], check["tempo"]
        require(
            matrix._natural(r)
            and r < 4
            and all(
                type(check[k]) is bool
                for k in ("tempo", "reference", "relative", "allowed")
            )
            and (
                cache._sha(check["input"])
                or (check["input"] == "" and not check["relative"])
            )
            and (not check["reference"] or check["relative"])
            and check["allowed"]
            == check["relative" if row["arm"] == D else "reference"],
            "invalid_veto",
        )
        seen[r, tempo] += 1
        allowed[r, tempo] += check["allowed"]
    for i, room in enumerate(row["rooms"]):
        for tempo in (True, False):
            clips = [
                c
                for c in row["published"]
                if c["room"] == i and c["kind"] == ("tempo" if tempo else "primary")
            ]
            n = seen[i, tempo]
            require(
                n <= sum(o["tempo"] == tempo for o in room["opens"])
                and allowed[i, tempo] >= sum(not c["ambiguous"] for c in clips),
                "veto_count",
            )
            if tempo:
                waiting = room["pending_send"]
                require(
                    not any(c["ambiguous"] for c in clips)
                    and n <= len(clips) + _rejected(room) + waiting,
                    "tempo_veto",
                )
        require(
            not any(
                c["solo"] and c["ambiguous"] for c in row["published"] if c["room"] == i
            ),
            "ambiguous_solo",
        )


def _checks(row):
    return Counter(
        (v["room"], v["tempo"], v["input"], v["reference"], v["relative"])
        for v in row["vetoes"]
    )


def _calls(row):
    # The ordering of concurrent verifier submissions has no effect on the
    # fixed positive answer. Publication order remains part of the result.
    return Counter(cache.canonical(call) for call in row["calls"])


def _same(a, b):
    return (
        a["rooms"] == b["rooms"]
        and _calls(a) == _calls(b)
        and a["published"] == b["published"]
    )


def _stats(sample, ctx, row):
    if "vetoes" not in row:
        return base.outcome(sample, ctx, row)
    checks = row["vetoes"]
    return base.outcome(sample, ctx, row) | dict(
        checks=len(checks),
        unavailable=sum(not v["input"] for v in checks),
        vetoed=sum(not v["allowed"] for v in checks),
        raw_only=sum(v["relative"] and not v["reference"] for v in checks),
        raw_only_tempo=sum(
            v["tempo"] and v["relative"] and not v["reference"] for v in checks
        ),
        submitted=len(row["calls"]),
        opens=sum(r["detected"] for r in row["rooms"]),
        tempo_opens=sum(o["tempo"] for r in row["rooms"] for o in r["opens"]),
        drops=sum(r["dropped"] for r in row["rooms"]),
        rejected=sum(_rejected(r) for r in row["rooms"]),
    )


def _local_change(a, b, clip):
    """Only a single room, single veto and exact delivery can explain a gain."""
    r = clip["room"]
    tempo = clip["kind"] == "tempo"
    queries = [v for v in a["vetoes"] if v["room"] == r and v["tempo"] == tempo]
    if len(queries) != 1 or queries[0]["reference"] or not queries[0]["relative"]:
        return False
    if not tempo:
        return (
            clip["kind"] == "primary"
            and a["rooms"] == b["rooms"]
            and a["published"] == [clip | dict(ambiguous=True, solo=False)]
        )
    # D must have published the exact interval checked in R. A unique channel
    # origin is necessary to credit a release of the secondary veto.
    matches = [
        c
        for c in a["calls"]
        if c["pcm"] == clip["pcm"]
        and c["samples"] == clip["end"] - clip["start"]
        and c["starts"][r] == clip["start"]
        and c["starts"].count(None) == 3
    ]
    if len(matches) != 1 or a["published"]:
        return False
    room = a["rooms"][r]
    if _rejected(room) != 1:
        return False
    expected = a["rooms"].copy()
    expected[r] = room | dict(
        dropped=room["dropped"] - 1,
        drops=[d for d in room["drops"] if d["cause"] != "lab_secondary_yield"],
        published=1,
    )
    return expected == b["rooms"]


def contrast(sample, ctx, arms, outcomes):
    a, b = arms[R], arms[D]
    before, after = outcomes[R], outcomes[D]
    delta = base.compare(ctx, a, b, before, after)
    old3, old4 = outcomes[PR3], outcomes[PR4]
    reproduced = _same(arms[PR4], a)
    same_checks = _checks(a) == _checks(b)
    same_calls = _calls(a) == _calls(b)
    gain = delta["gain"]
    attributable = (
        gain
        and reproduced
        and same_checks
        and same_calls
        and not before["pending"]
        and _local_change(a, b, b["published"][0])
    )
    lost = old3["success"] and not old4["success"]
    removed = old3["wrong_clear"] and not old4["wrong_clear"]
    added = base._bag(b) - base._bag(a)
    changed = not _same(a, b)
    return delta | dict(
        reference_drift=not reproduced,
        reference_publication_drift=a["published"] != arms[PR4]["published"],
        changed=changed,
        checks_changed=not same_checks,
        calls_changed=not same_calls,
        openings_changed=any(
            x["opens"] != y["opens"]
            for x, y in zip(a["rooms"], b["rooms"], strict=True)
        ),
        raw_opportunity=bool(before["raw_only"]),
        attributed_gain=attributable,
        attributed_tempo=attributable and bool(after["tempo"]),
        attributed_primary=attributable and bool(after["primary"]),
        unattributed_change=changed and not attributable,
        pr4_lost=lost,
        pr4_recovered=lost and after["success"],
        pr4_explained=lost and attributable,
        pr3_restored_exact=lost
        and attributable
        and arms[PR3]["published"] == b["published"],
        pr4_removed_wrong=removed,
        wrong_returned=removed and after["wrong_clear"],
        tie_clear=ctx["target"] == "tie" and after["wrong_clear"],
        partial_added=any(
            base._key(c) in added and (c["cut"] or not base._covered(sample, ctx, c))
            for c in b["published"]
        ),
    )


def room_changes(ctx, arms, index, comparison):
    def clips(arm):
        return [c for c in arms[arm]["published"] if c["room"] == index]

    left, right = clips(R), clips(D)

    def bag(rows, key=None):
        return Counter(base._key(c) for c in rows if not key or key(c))

    extra = bag(right) - bag(left)
    clear = bag(right, base._clear) - bag(left, base._clear)
    solo = bag(right, lambda c: c["solo"]) - bag(left, lambda c: c["solo"])
    return dict(
        reference=len(left),
        variant=len(right),
        intended=ctx["expected"] == index,
        gain=ctx["expected"] == index and comparison["gain"],
        loss=ctx["expected"] == index and comparison["loss"],
        attributed_gain=ctx["expected"] == index and comparison["attributed_gain"],
        new_tempo=sum(count for key, count in extra.items() if key[1] == "tempo"),
        raw_only=sum(
            v["relative"] and not v["reference"] and v["room"] == index
            for v in arms[R]["vetoes"]
        ),
        added=sum(extra.values()),
        lost=sum((bag(left) - bag(right)).values()),
        new_clear=sum(clear.values()),
        new_solo=sum(solo.values()),
        wrong_clear=sum(base._wrong(ctx, c) for c in right),
        added_control=ctx["target"] == "control" and bool(extra or clear or solo),
    )


class Results:
    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(Counter))
        self.rooms = defaultdict(Counter)
        self.orders = defaultdict(Counter)
        self.forward = None

    def add(self, sample, trial, arms):
        ctx = base.context(sample, trial, arms[R])
        outcomes = {arm: _stats(sample, ctx, arms[arm]) for arm in (PR3, PR4, R, D)}
        comparison = contrast(sample, ctx, arms, outcomes)
        for key in (
            "overall",
            ctx["profile"],
            "target_" + ctx["target"],
            ctx["profile"] + "_" + ctx["target"],
            "label_" + ctx["label"],
            "rotation_" + str(ctx["rotation"]),
            "reverse" if ctx["reverse"] else "forward",
        ):
            for arm, values in outcomes.items():
                self.groups[key][arm].update(values)
            self.groups[key]["delta"].update(comparison)
        for index, name in enumerate(lab.ROOMS):
            self.rooms[name].update(room_changes(ctx, arms, index, comparison))
        order = None
        if ctx["reverse"]:
            require(self.forward is not None, "missing_forward")
            order = {
                arm: base._orders(self.forward[arm], arms[arm])
                for arm in (PR3, PR4, R, D)
            }
            for arm, values in order.items():
                self.orders[arm].update(values)
            order["new_clear_change"] = (
                order[D]["first_clear_changes"] and not order[R]["first_clear_changes"]
            )
            self.orders[D]["new_clear_change"] += order["new_clear_change"]
            self.forward = None
        else:
            require(self.forward is None, "missing_reverse")
            self.forward = arms
        return ctx | dict(
            id=sample["id"],
            outcomes=outcomes,
            differences=[k for k, v in comparison.items() if v],
            order=order,
        )

    def report(self):
        totals = self.groups["overall"]
        require(
            self.forward is None
            and all(
                totals[a]["trials"] == 1152 and self.orders[a]["pairs"] == 576
                for a in ARMS
            ),
            "incomplete",
        )
        delta = totals["delta"]
        blockers = [
            name
            for name in (
                "reference_drift",
                "checks_changed",
                "calls_changed",
                "openings_changed",
                "loss",
                "loss_solo",
                "unattributed_change",
                "partial_added",
                "tie_clear",
                "added_control",
                "primary_changed",
                "primary_degraded",
                "wrong_returned",
            )
            if delta[name]
        ]
        for a in ARMS:
            blockers.extend(
                a + "_" + k
                for k in ("pending", "duplicate", "wrong_clear", "unavailable")
                if totals[a][k]
            )
        if self.orders[D]["new_clear_change"]:
            blockers.append("new_order_change")
        if not delta["pr4_explained"]:
            blockers.append("no_explained_recovery")
        risks = [
            k
            for k in ("clear_upgrade", "solo_upgrade", "new_tempo", "added_control")
            if delta[k]
        ]
        return dict(
            groups=self.groups,
            rooms=self.rooms,
            orders=self.orders,
            blockers=blockers,
            widened=risks,
            rollout_blockers=["synthetic_only", *sorted(set(blockers + risks))],
        )
