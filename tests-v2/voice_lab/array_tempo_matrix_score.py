"""PR5-B. Apply fixture labels only after the native evidence has been validated."""

from __future__ import annotations

from collections import Counter, defaultdict

import array_lab as lab
from experiment import require

ARMS = ("desk", "all_pr3", "all_pr4", "desk_pr4")
PAIRS = [("desk", arm) for arm in ARMS[1:]] + [("all_pr3", "all_pr4")]


def context(sample, trial, row):
    number = int(sample["id"].split("-")[2])
    profile = trial["profile"]
    if profile == "quiet":
        label = "silent"
    elif number < 17:
        label = "request"
    elif number < 19:
        label = "unnamed"
    elif number < 56:
        label = "mention"
    else:
        label = "negated"
    target = (
        "control" if label != "request" else "tie" if profile == "tie" else "directed"
    )
    return dict(
        index=row["index"],
        rotation=row["rotation"],
        reverse=row["reverse"],
        profile=profile,
        label=label,
        target=target,
        expected=row["rotation"] if target == "directed" else None,
    )


def _clear(clip):
    return clip is not None and not clip["ambiguous"]


def _wrong(ctx, clip):
    return (
        ctx["target"] != "control" and _clear(clip) and clip["room"] != ctx["expected"]
    )


def _covered(sample, ctx, clip):
    role = (clip["room"] - ctx["rotation"]) % 4
    profile = lab.PROFILES[ctx["profile"]]
    delay = profile["delay"][role] * lab.FRAME
    return (
        profile["signal"][role] > 0
        and clip["start"] <= sample["onset"] + delay
        and clip["end"] >= sample["end"] + delay
    )


def outcome(sample, ctx, row):
    sent = row["published"]
    first = sent[0] if sent else None
    pending = sum(r["pending_capture"] + r["pending_send"] for r in row["rooms"])
    directed = ctx["target"] == "directed"
    control = ctx["target"] == "control"
    correct = directed and _clear(first) and first["room"] == ctx["expected"]
    intact = first is not None and not first["cut"] and _covered(sample, ctx, first)
    success = correct and intact and len(sent) == 1 and not pending
    first_wrong = _wrong(ctx, first)
    return dict(
        trials=1,
        directed=directed,
        ties=ctx["target"] == "tie",
        controls=control,
        pending=bool(pending),
        pending_count=pending,
        delivered=bool(sent),
        publications=len(sent),
        duplicate=len(sent) > 1,
        primary=sum(c["kind"] != "tempo" for c in sent),
        recovered=sum(c["kind"] == "recovered" for c in sent),
        tempo=sum(c["kind"] == "tempo" for c in sent),
        ambiguous=sum(c["ambiguous"] for c in sent),
        solo=sum(c["solo"] for c in sent),
        cut=sum(c["cut"] for c in sent),
        first_intact=intact,
        first_correct=correct,
        first_wrong=first_wrong,
        first_wrong_tempo=first_wrong and first["kind"] == "tempo",
        first_wrong_primary=first_wrong and first["kind"] != "tempo",
        wrong_clear=any(_wrong(ctx, c) for c in sent),
        exposure=control and bool(sent),
        clear_exposure=control and any(_clear(c) for c in sent),
        tempo_exposure=control and any(c["kind"] == "tempo" for c in sent),
        solo_exposure=control and any(c["solo"] for c in sent),
        miss=directed and not sent and not pending,
        success=success,
        success_solo=success and first["solo"],
    )


def _key(c):
    return c["room"], c["kind"], c["start"], c["end"], c["pcm"], c["score"], c["cut"]


def _bag(row, keep=lambda _: True):
    return Counter(_key(c) for c in row["published"] if keep(c))


def compare(ctx, a, b, before, after):
    def primary(c):
        return c["kind"] != "tempo"

    def solo(c):
        return c["solo"]

    def tempo(c):
        return c["kind"] == "tempo"

    added = _bag(b) - _bag(a)
    first = b["published"][0] if after["first_wrong"] else None
    inherited = first is not None and _key(first) in _bag(a, _clear)
    promoted = (_bag(b, _clear) - _bag(a, _clear)) & _bag(a)
    solo_up = (_bag(b, solo) - _bag(a, solo)) & _bag(a)
    return dict(
        gain=after["success"] and not before["success"],
        loss=before["success"] and not after["success"],
        loss_solo=before["success_solo"] and not after["success_solo"],
        new_duplicate=after["duplicate"] and not before["duplicate"],
        new_wrong=after["wrong_clear"] and not before["wrong_clear"],
        wrong_first_inherited=inherited,
        wrong_first_new_tempo=after["first_wrong_tempo"] and not inherited,
        wrong_first_new_primary=after["first_wrong_primary"] and not inherited,
        wrong_resolved=before["wrong_clear"]
        and not after["wrong_clear"]
        and not after["pending"],
        new_exposure=after["exposure"] and not before["exposure"],
        added_control=ctx["target"] == "control" and bool(added or promoted or solo_up),
        exposure_removed=before["exposure"]
        and not after["exposure"]
        and not after["pending"],
        new_tempo=bool(_bag(b, tempo) - _bag(a, tempo)),
        removed_tempo=bool(_bag(a, tempo) - _bag(b, tempo)),
        primary_changed=_bag(a, primary) != _bag(b, primary),
        primary_degraded=bool((_bag(a, _clear) - _bag(b, _clear)) & _bag(b, primary)),
        clear_upgrade=bool(promoted),
        solo_upgrade=bool(solo_up),
    )


def _orders(a, b):
    def first(row, clear_only):
        if not row["published"]:
            return None
        clip = row["published"][0]
        if clear_only and clip["ambiguous"]:
            return None
        return clip["room"]

    def signature(row):
        return [(_key(c), c["ambiguous"], c["solo"]) for c in row["published"]]

    return dict(
        pairs=1,
        first_room_changes=first(a, False) != first(b, False),
        first_clear_changes=first(a, True) != first(b, True),
        publication_changes=signature(a) != signature(b),
    )


class Results:
    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(Counter))
        self.pairs = defaultdict(Counter)
        self.orders = defaultdict(Counter)
        self.forward = None
        self.losses = defaultdict(Counter)

    def add(self, sample, t, arms):
        ctx = context(sample, t, arms["desk"])
        groups = (
            "overall",
            ctx["profile"],
            ctx["target"],
            "label_" + ctx["label"],
            "rotation_" + str(ctx["rotation"]),
        )
        outcomes = {}
        for arm, row in arms.items():
            result = outcomes[arm] = outcome(sample, ctx, row)
            for group in groups:
                self.groups[group][arm].update(result)
            totals = self.groups["overall"][arm]
            totals["verified"] += len(row["calls"])
            for room in row["rooms"]:
                totals.update(
                    {
                        k: room[k]
                        for k in lab.COUNTERS
                        | {"guard", "pending_capture", "pending_send"}
                        if k not in ("published", "recovered")
                    }
                )
                totals["tempo_opens"] += sum(o["tempo"] for o in room["opens"])
                totals["primary_opens"] += sum(not o["tempo"] for o in room["opens"])
                self.losses[arm].update(
                    d["stage"] + "/" + d["cause"] for d in room["drops"]
                )
        contrasts = {}
        for a, b in PAIRS:
            key = a + "_to_" + b
            delta = compare(ctx, arms[a], arms[b], outcomes[a], outcomes[b])
            self.pairs[key].update(delta)
            contrasts[key] = [k for k, v in delta.items() if v]
        if ctx["reverse"]:
            require(self.forward is not None, "missing_forward")
            for arm in ARMS:
                self.orders[arm].update(_orders(self.forward[arm], arms[arm]))
            self.forward = None
        else:
            require(self.forward is None, "missing_reverse")
            self.forward = arms
        return ctx | dict(outcomes=outcomes, comparisons=contrasts)

    def report(self):
        require(self.forward is None, "missing_reverse")
        blocked = {}
        for arm in ARMS[1:]:
            totals = self.groups["overall"][arm]
            base = self.pairs["desk_to_" + arm]
            checks = [k for k in ("pending", "duplicate", "wrong_clear") if totals[k]]
            if self.groups["overall"]["desk"]["pending"]:
                checks.append("baseline_pending")
            for a, b in PAIRS:
                if arm == b:
                    delta = self.pairs[a + "_to_" + b]
                    checks.extend(
                        a + "_" + k
                        for k in (
                            "loss",
                            "loss_solo",
                            "added_control",
                            "primary_changed",
                            "clear_upgrade",
                            "solo_upgrade",
                        )
                        if delta[k]
                    )
            if not (base["gain"] or base["wrong_resolved"] or base["exposure_removed"]):
                checks.append("no_improvement")
            blocked[arm] = checks
        return dict(
            groups=dict(self.groups),
            pairs=dict(self.pairs),
            orders=dict(self.orders),
            drops=dict(self.losses),
            blockers=blocked,
        )
