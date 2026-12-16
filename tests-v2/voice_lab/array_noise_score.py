"""PR7. Keep detector crossings, arbitration and system exposure separate."""

from __future__ import annotations

from collections import Counter, defaultdict

import array_contrast_score as pr6
import array_lab as lab
import array_tempo as cache
import array_tempo_matrix_score as base
from experiment import require

PROFILES = ("gain", "flat", "swap")
R, D = pr6.ARMS


def edges(trace):
    result = {}
    for lane, threshold in (
        ("primary", cache.THRESHOLD),
        ("tempo11", cache.EXTRA),
        ("tempo12", cache.EXTRA),
        ("extra", cache.EXTRA),
        ("vad", 0.5),
    ):
        scores = trace[lane] if lane in ("extra", "vad") else trace[lane]["scores"]
        above = [cache.engine.probability(v) >= threshold for v in scores]
        result[lane] = [
            n for n, h in enumerate(above) if h and (not n or not above[n - 1])
        ]
    return result


def timing(before, after):
    return dict(
        waves=1,
        crossed=bool(after),
        rises=len(after),
        lost=bool(before) and not after,
        appeared=bool(after) and not before,
        changed=before != after,
        first_later=bool(before and after) and after[0] > before[0],
        first_earlier=bool(before and after) and after[0] < before[0],
        removed=len(set(before) - set(after)),
        added=len(set(after) - set(before)),
    )


def _reason(after):
    for key in ("pending", "duplicate", "wrong_clear"):
        if after[key]:
            return key
    if after["delivered"]:
        return "partial" if not after["first_intact"] else "ambiguous"
    if not after["opens"]:
        return "no_open"
    return "secondary_veto" if after["rejected"] else "not_published"


def compare(sample, ctx, a, b, before, after):
    change = base.compare(ctx, a, b, before, after)
    if change["loss"]:
        change["loss_" + _reason(after)] = True
    opens_changed = any(
        left["opens"] != right["opens"]
        for left, right in zip(a["rooms"], b["rooms"], strict=True)
    )
    added = base._bag(b) - base._bag(a)
    clearer = base._bag(b, base._clear) - base._bag(a, base._clear)
    return change | dict(
        pairs=1,
        opens_changed=opens_changed,
        first_open_lost=bool(before["opens"]) and not after["opens"],
        first_open_new=not before["opens"] and bool(after["opens"]),
        loss_same_opens=change["loss"] and not opens_changed,
        verification_changed=pr6._calls(a) != pr6._calls(b),
        published_changed=a["published"] != b["published"],
        partial_added=any(
            (base._key(c) in added or base._key(c) in clearer)
            and (c["cut"] or not base._covered(sample, ctx, c))
            for c in b["published"]
        ),
    )


def _group():
    return defaultdict(Counter)


class Results:
    def __init__(self):
        self.detectors = defaultdict(lambda: defaultdict(lambda: defaultdict(_group)))
        self.groups = defaultdict(lambda: defaultdict(_group))
        self.rooms = defaultdict(_group)
        self.orders = defaultdict(_group)
        self.stability = defaultdict(Counter)

    def _detectors(self, target, signals):
        all_edges = {p: [edges(s) for s in signals[p]] for p in PROFILES}
        for p, channels in all_edges.items():
            for role, views in enumerate(channels):
                for lane, risings in views.items():
                    origin = all_edges["gain"][role][lane]
                    self.detectors[p][target][str(role)][lane].update(
                        timing(origin, risings)
                    )
        return all_edges

    def _case(self, sample, ctx, p, arms, reference, anchor):
        a, b = arms[R], arms[D]
        outcomes = {k: pr6._stats(sample, ctx, arms[k]) for k in (R, D)}
        delta = compare(sample, ctx, a, b, outcomes[R], outcomes[D])
        delta["checks_changed"] = pr6._checks(a) != pr6._checks(b)
        delta["reference_drift"] = p == "gain" and not pr6._same(a, reference)
        delta["attributed_gain"] = (
            delta["gain"]
            and not delta["reference_drift"]
            and not outcomes[R]["pending"]
            and not delta["checks_changed"]
            and not delta["verification_changed"]
            and pr6._local_change(a, b, b["published"][0])
        )
        delta["unattributed_gain"] = delta["gain"] and not delta["attributed_gain"]
        values = outcomes | {"delta": delta}
        if anchor:
            for arm in (R, D):
                original = anchor[arm]
                values["from_gain_" + arm] = compare(
                    sample,
                    ctx,
                    original,
                    arms[arm],
                    pr6._stats(sample, ctx, original),
                    outcomes[arm],
                )
        for group in (
            "overall",
            ctx["target"],
            "label_" + ctx["label"],
            "rotation_" + str(ctx["rotation"]),
        ):
            for name, stats in values.items():
                self.groups[p][group][name].update(stats)
        for index, name in enumerate(lab.ROOMS):
            self.rooms[p][name].update(pr6.room_changes(ctx, arms, index, delta))
        return values

    def add(self, sample, trial, signals, rows, history):
        ctx = base.context(sample, trial, rows["gain", False][R])
        details = []
        for reverse in (False, True):
            comparisons = {}
            for p in PROFILES:
                values = self._case(
                    sample,
                    ctx,
                    p,
                    rows[p, reverse],
                    history[reverse],
                    None if p == "gain" else rows["gain", reverse],
                )
                comparisons[p] = values
            for arm in (R, D):
                ok, flat, swap = (comparisons[p][arm]["success"] for p in PROFILES)
                self.stability[arm].update(
                    dict(
                        control=ok,
                        retained_both=ok and flat and swap,
                        lost_flat_only=ok and not flat and swap,
                        lost_swap_only=ok and flat and not swap,
                        lost_both=ok and not flat and not swap,
                    )
                )
            for p in PROFILES[1:]:
                rloss, dloss = (
                    comparisons[p]["from_gain_" + arm]["loss"] for arm in (R, D)
                )
                self.stability[p].update(
                    dict(
                        both_lost=rloss and dloss,
                        r_only=rloss and not dloss,
                        d_only=dloss and not rloss,
                    )
                )
            details.append(dict(reverse=reverse, profiles=comparisons))
        for p in PROFILES:
            for arm in (R, D):
                order = base._orders(rows[p, False][arm], rows[p, True][arm])
                self.orders[p][arm].update(order)
        return dict(
            id=sample["id"],
            index=ctx["index"],
            rotation=ctx["rotation"],
            target=ctx["target"],
            label=ctx["label"],
            expected=ctx["expected"],
            edges=self._detectors(ctx["target"], signals),
            pairs=details,
        )

    def report(self):
        blocked = []
        widened = []
        for p in PROFILES:
            overall = self.groups[p]["overall"]
            for arm in (R, D):
                stats = overall[arm]
                require(
                    (
                        stats["trials"],
                        stats["directed"],
                        stats["controls"],
                        self.orders[p][arm]["pairs"],
                    )
                    == (144, 102, 42, 72),
                    "incomplete",
                )
                for k in ("pending", "duplicate", "wrong_clear", "unavailable"):
                    if stats[k]:
                        blocked.append(f"{p}/{arm}/{k}")
                if self.orders[p][arm]["first_clear_changes"]:
                    blocked.append(f"{p}/{arm}/order")
            for pair in ("delta", "from_gain_" + R, "from_gain_" + D):
                if pair not in overall:
                    continue
                counts = overall[pair]
                for k in ("loss", "loss_solo", "added_control", "partial_added"):
                    if counts[k]:
                        blocked.append(f"{p}/{pair}/{k}")
                for k in (
                    "clear_upgrade",
                    "solo_upgrade",
                    "new_tempo",
                    "added_control",
                ):
                    if counts[k]:
                        widened.append(f"{p}/{pair}/{k}")
            delta = overall["delta"]
            for k in (
                "reference_drift",
                "unattributed_gain",
                "primary_changed",
                "primary_degraded",
                "opens_changed",
                "checks_changed",
                "verification_changed",
            ):
                if delta[k]:
                    blocked.append(f"{p}/{k}")
            if not delta["attributed_gain"]:
                blocked.append(f"{p}/no_explained_gain")
        return dict(
            groups=self.groups,
            detectors=self.detectors,
            rooms=self.rooms,
            orders=self.orders,
            stability=self.stability,
            blockers=blocked,
            widened=widened,
        )
