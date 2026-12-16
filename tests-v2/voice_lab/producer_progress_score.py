"""Pair a fixed asynchronous design, check causality and retain every outcome."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json

import producer_progress_cases as cases
from producer_progress_model import BUDGETS, POLICIES, Message, Pick, play


class Invalid(ValueError):
    pass


def require(value, reason):
    if not value:
        raise Invalid(reason)


def encoded(value):
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def digest(value):
    return sha256(encoded(value)).hexdigest()


def lane_data(stream, ports, mode):
    """Only skew moves delivery times. No permutation may change a producer's data."""
    rows = [[] for _ in range(ports)]
    fences = []
    for p in stream:
        if isinstance(p.event, Message):
            rows[p.event.lane].append(p.event if mode == "skew" else p)
        else:
            fences.append(p)
    return digest((rows, fences))


def scan(consumer=None):
    """Hash events and labels separately. An actor never receives expected roles."""
    input_hash, truth = sha256(), sha256()
    seen = set()
    n = 0
    scenes, modes = Counter(), Counter()
    for scene, mode, rotation, orders in cases.groups():
        gen = cases.roster(scene)
        key = scene.name, mode, rotation
        require(key not in seen, "duplicate_group")
        seen.add(key)
        require(orders == tuple(permutations(range(len(gen)))), "wrong_permutations")
        gold = scene.expected(rotation)
        equivalent = None
        for order in orders:
            stream = cases.schedule(scene, mode, rotation, order)
            channels = lane_data(stream, len(gen), mode)
            if equivalent is None:
                equivalent = channels
            require(channels == equivalent, "producer_data_changed")
            proof = cases.availability(stream, gen)
            require(
                proof.invalid == (mode in cases.CANCEL), "unexpected_stream_condition"
            )
            identity = digest((gen, stream))
            header = dict(
                index=n,
                scene=scene.name,
                mode=mode,
                rotation=rotation,
                order=order,
                input_sha256=identity,
            )
            input_hash.update(encoded(header))
            truth.update(encoded((n, gold, proof)))
            if consumer is not None:
                consumer.receive(header, stream, gen, gold, proof)
            n += 1
            modes[mode] += 1
            scenes[scene.name] += 1
        if consumer is not None:
            consumer.end_group()
    require((n, len(seen)) == GRID, "incomplete_design")
    return dict(
        schedules=n,
        groups=len(seen),
        paired_decisions=n * len(BUDGETS),
        policies=POLICIES,
        budgets_ms=BUDGETS,
        by_scene=dict(scenes),
        by_delivery=dict(modes),
        input_sha256=input_hash.hexdigest(),
        reference_sha256=truth.hexdigest(),
    )


# Per transport, 2 two-port, 2 three-port and 13 four-port scenes.
# The 13 additional controls each use four rotations by 24 permutations.
GRID = (14168, 672)


def percentile(values):
    n = len(values)
    ordered = sorted(values)
    return {
        "n": n,
        **{
            f"p{q}": ordered[(q * n + 99) // 100 - 1] if n else None
            for q in (50, 95, 99)
        },
    }


def observe(orders, proof, budget, gold):
    """Keep timely correctness separate from missing evidence and abstentions."""
    require(bool(orders), "missing_outcome")
    d = orders[0]
    access = proof.access(budget)
    due = None if proof.first is None else proof.first + budget
    wait = (
        None
        if d.at is None or proof.first is None or d.at < proof.first
        else d.at - proof.first
    )
    emitted = sum(o.pick.lane is not None for o in orders)
    selected = emitted > 0
    target = gold.lane is not None
    correct = target and d.pick.lane == gold.lane
    ready = access == "ready"
    counts = dict(
        n=1,
        ready=ready,
        late=access == "late",
        absent=access == "absent",
        cancelled=access == "cancelled",
        idle=access == "idle",
        candidate=target,
        ready_candidate=ready and target,
        ready_exact=ready and target and d.pick == gold,
        selected=selected,
        abstained=not selected,
        duplicate=max(0, emitted - 1),
        repeated_decision=len(orders) - 1,
        missing=target and not selected,
        wrong_clip=selected and not correct,
        ambiguous=selected and not d.pick.clear,
        fallback=d.pick.fallback,
        correct_clear=d.pick.clear and gold.clear and correct,
        wrong_clear=d.pick.clear and not (gold.clear and correct),
        unproved_clear=d.pick.clear and not ready,
        unproved_publication=selected and not ready,
        protected_abstention=not selected and not ready and access != "idle",
        after_deadline=due is not None and d.at is not None and d.at > due,
        **{"reason/" + d.reason: 1},
    )
    return counts, wait


def consistent(progress, proof, budget, gold):
    if len(progress) != 1:
        return False
    d = progress[0]
    access = proof.access(budget)
    if access == "ready":
        return (
            d.pick == gold
            and d.at == proof.available
            and d.reason not in ("timeout", "idle")
        )
    if d.pick != Pick():
        return False
    if access == "idle":
        return d.reason == "idle" and d.at is None
    if access == "cancelled":
        return d.at is not None and d.reason in {
            "generation",
            "missing_or_excess_sequence",
            "advanced_past_active",
            "second_or_covered_open",
            "conflicting_replay",
            "invalid_advance",
            "reopened",
            "interrupted",
            "overflow",
        }
    return d.reason == "timeout" and d.at == proof.first + budget


class Meter:
    def __init__(self):
        self.counts = Counter()
        self.waits = {k: [] for k in ("all", "selected", "abstained")}

    def add(self, counts, wait):
        self.counts.update(counts)
        if wait is not None:
            self.waits["all"].append(wait)
            key = "selected" if counts["selected"] else "abstained"
            self.waits[key].append(wait)

    def report(self):
        c = self.counts
        return dict(
            counts={k: int(v) for k, v in c.items()},
            timely_exact_pct=round(100 * c["ready_exact"] / c["ready_candidate"], 4)
            if c["ready_candidate"]
            else None,
            wait_simulated_ms={
                key: percentile(values) for key, values in self.waits.items()
            },
        )


def run_policy(stream, gen, policy, budget, pin):
    """Verify actual consumption, including late messages after the terminal latch."""
    consumed = []

    def events():
        for packet in stream:
            consumed.append(packet)
            yield packet

    result = play(events(), gen, budget, policy)
    require(digest((gen, consumed)) == pin, "different_policy_inputs")
    return result


class Audit:
    def __init__(self, emit):
        self.emit = emit
        self.counters = {
            (str(b), p): defaultdict(Meter) for b in BUDGETS for p in POLICIES
        }
        self.order = defaultdict(set)
        self.checked = Counter()
        self.different = Counter()
        self.blockers = defaultdict(list)
        self.hidden = Counter()
        self.control = None
        self.row_hash = sha256()

    def receive(self, header, stream, gen, gold, proof):
        mode = header["mode"]
        row = header | dict(expected=gold, proof=proof, by_budget={})
        for b in BUDGETS:
            pair = {}
            for p in POLICIES:
                key = str(b), p
                outcomes = run_policy(stream, gen, p, b, header["input_sha256"])
                pair[p] = outcomes
                counts, wait = observe(outcomes, proof, b, gold)
                for name in (
                    "all",
                    "transport/" + mode,
                    "scene/" + header["scene"],
                    f"ports/{len(gen)}",
                ):
                    self.counters[key][name].add(counts, wait)
                self.order[key, proof.access(b)].add(tuple(d.pick for d in outcomes))
                if (
                    counts["duplicate"]
                    or counts["repeated_decision"]
                    or counts["after_deadline"]
                ):
                    self.blockers[p + "/non_unique_or_late"].append(
                        [header["index"], b]
                    )
                if p == "progress" and not consistent(outcomes, proof, b, gold):
                    self.blockers["invalid_closure"].append([header["index"], b])
            row["by_budget"][str(b)] = pair
            old = pair["timer"][0].pick
            new = pair["progress"][0].pick
            if (
                header["scene"] == "four"
                and mode.startswith("hold")
                and gold.clear
                and old.clear
                and old.lane != gold.lane
                and new == Pick()
                and proof.access(b) == "late"
            ):
                self.hidden[str(b)] += 1
            if (header["scene"], mode, header["rotation"], header["order"], b) == (
                "four",
                "burst",
                0,
                (0, 1, 2, 3),
                80,
            ):
                self.control = indistinguishable(
                    stream, gen, header["input_sha256"], new
                )
        line = encoded(row)
        self.row_hash.update(line)
        self.emit(line)

    def end_group(self):
        for (key, _), signatures in self.order.items():
            self.checked[key] += 1
            self.different[key] += len(signatures) > 1
        self.order.clear()

    def finish(self):
        results = {}
        for b in BUDGETS:
            label = str(b)
            results[label] = {}
            for p in POLICIES:
                key = label, p
                tables = {k: v.report() for k, v in self.counters[key].items()}
                c = tables["all"]["counts"]
                if p == "progress" and (
                    self.different[key]
                    or c["wrong_clear"]
                    or c["unproved_publication"]
                    or c["ready_exact"] != c["ready_candidate"]
                ):
                    self.blockers["order_or_safety"].append(b)
                results[label][p] = dict(
                    comparable_groups=self.checked[key],
                    order_differences=self.different[key],
                    overall=tables.pop("all"),
                    groups=tables,
                )
            if not self.hidden[label]:
                self.blockers["unproven_contrast"].append(b)
        require(self.control is not None, "missing_limit_control")
        return dict(
            state="blocked" if self.blockers else "consistent_on_simulation",
            blockers=dict(self.blockers),
            by_budget=results,
            hidden_rival=dict(self.hidden),
            observations_sha256=self.row_hash.hexdigest(),
            limit_control=self.control,
        )


def indistinguishable(stream, gen, pin, first):
    """Identical summaries admit mutually incompatible physical explanations."""
    repeat = run_policy(stream, gen, "progress", 80, pin)
    require(
        len(repeat) == 1 and repeat[0].pick == first, "non_repeatable_limit_control"
    )
    return dict(
        input_sha256=pin,
        hypothetical_interpretations=["single_source", "overlapping_requests"],
        same_pick=first,
        can_distinguish_from_summaries=False,
        authority=False,
    )
