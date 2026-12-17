"""PR8. Label each source once and keep its rotations and arrival orders paired."""

from __future__ import annotations

from collections import Counter, defaultdict

from array_arrival_signals import DELAYS, MIXES
from array_tempo_matrix_score import context
from experiment import require


def _covered(sample, mix, rotation, first):
    if first is None or first["cut"]:
        return False
    offset = DELAYS[mix][(first["room"] - rotation) % 4]
    return (
        first["start"] <= sample["onset"] + offset
        and first["end"] >= sample["end"] + offset
    )


def describe(sample, mix, ctx, row):
    directed = ctx["target"] == "directed"
    expected = ctx["expected"]
    sent = row["published"]
    first = sent[0] if sent else None
    crossing = [r["opens"][0]["frame"] if r["opens"] else None for r in row["rooms"]]
    earliest = min((v for v in crossing if v is not None), default=None)
    leaders = [i for i, v in enumerate(crossing) if v == earliest and v is not None]
    pending = sum(r["pending_capture"] + r["pending_send"] for r in row["rooms"])
    covered = _covered(sample, mix, ctx["rotation"], first)
    if not first:
        status = "pending" if pending else "absent"
    elif first["ambiguous"]:
        status = "ambiguous"
    elif not directed:
        status = "exposed"
    else:
        status = "correct" if first["room"] == expected else "wrong"
    first_room = first["room"] if first else None
    return dict(
        status=status,
        first_room=first_room,
        open_frames=crossing,
        leaders=leaders,
        first_kind=first["kind"] if first else None,
        counters=dict(
            timelines=1,
            opening=bool(leaders),
            opening_tie=len(leaders) > 1,
            origin_open_first=directed and leaders == [expected],
            origin_in_tie=directed and len(leaders) > 1 and expected in leaders,
            open_leader_published=len(leaders) == 1 and first_room == leaders[0],
            sent=bool(sent),
            publications=len(sent),
            multiple=len(sent) > 1,
            exposure=not directed and bool(sent),
            clear_exposure=not directed and any(not c["ambiguous"] for c in sent),
            wrong_any=directed
            and any(not c["ambiguous"] and c["room"] != expected for c in sent),
            ambiguous_any=any(c["ambiguous"] for c in sent),
            pending_work=bool(pending),
            first_covered=covered,
            correct_single_intact=status == "correct"
            and covered
            and not pending
            and len(sent) == 1,
        ),
    )


def _signature(row):
    return (
        row["status"],
        row["first_room"],
        row["first_kind"],
        row["counters"]["publications"],
        row["counters"]["pending_work"],
        row["counters"]["first_covered"],
    )


def _percentiles(costs):
    seq = sorted(costs)
    require(seq, "empty")
    return {f"p{p}": seq[(len(seq) * p + 99) // 100 - 1] for p in (50, 95, 99)}


def _shift(before, after):
    a, b = before["counters"], after["counters"]
    return dict(
        pairs=1,
        first_changed=_signature(before) != _signature(after),
        room_changed=before["first_room"] != after["first_room"],
        gained=not a["correct_single_intact"] and b["correct_single_intact"],
        lost=a["correct_single_intact"] and not b["correct_single_intact"],
        new_wrong=not a["wrong_any"] and b["wrong_any"],
        new_multiple=not a["multiple"] and b["multiple"],
        new_clear=not a["clear_exposure"] and b["clear_exposure"],
        new_exposure=not a["exposure"] and b["exposure"],
        removed_exposure=a["exposure"] and not b["exposure"],
    )


class Results:
    def __init__(self):
        self.sources = Counter()
        self.total = defaultdict(Counter)
        self.orders = defaultdict(Counter)
        self.pairs = defaultdict(Counter)
        self.blind = defaultdict(Counter)
        self.costs = defaultdict(list)
        self.ids = set()

    def add(self, sample, trial, i, scenes):
        require(i == len(self.ids) and sample["id"] not in self.ids, "source_order")
        require(tuple(scenes) == MIXES, "mix_order")
        self.ids.add(sample["id"])
        index = 4 * i + 1
        first_ctx = context(sample, trial, dict(index=index, rotation=0, reverse=False))
        target = first_ctx["target"]
        require(
            target in {"directed", "control"} and trial["profile"] == "gain", "label"
        )
        self.sources[target] += 1
        table = {}
        for mix, (probe, rows) in scenes.items():
            tag = mix + "/" + target
            self._probe(tag, target, probe)
            outputs = []
            require(len(rows) == 8, "timelines")
            for k, row in enumerate(rows):
                rotation, reverse = divmod(k, 2)
                require(
                    row["index"] == index
                    and row["rotation"] == rotation
                    and row["reverse"] is bool(reverse),
                    "identity",
                )
                signal = describe(sample, mix, context(sample, trial, row), row)
                counter = self.total[tag]
                counter.update(signal["counters"])
                counter["first_" + signal["status"]] += 1
                if signal["first_room"] is not None:
                    role = (signal["first_room"] - rotation) % 4
                    counter[f"published_role_{role}"] += 1
                for r, frame in enumerate(signal["open_frames"]):
                    if frame is not None:
                        counter[f"opened_role_{(r-rotation)%4}"] += 1
                if reverse:
                    self.orders[tag].update(_shift(outputs[-1], signal))
                outputs.append(signal)
            table[mix] = dict(probe=probe, observations=outputs)
        for a, b in zip(MIXES, MIXES[1:]):
            changes = self.pairs[a + "_" + b + "/" + target]
            for x, y in zip(
                table[a]["observations"], table[b]["observations"], strict=True
            ):
                changes.update(_shift(x, y))
        return dict(
            index=index,
            source=sample["id"],
            target=target,
            label=first_ctx["label"],
            scenes=table,
        )

    def _probe(self, tag, target, probe):
        total = self.blind[tag]
        role = probe["role"]
        total["sources"] += 1
        total["reason_" + probe["reason"]] += 1
        if role is None:
            total["abstained"] += 1
        elif target == "control":
            total["indicated"] += 1
        else:
            total["correct" if role == 0 else "wrong"] += 1
        self.costs[tag].append(probe["elapsed_ns"])

    def report(self):
        require(self.sources == {"directed": 51, "control": 21}, "source_count")
        for target, n in self.sources.items():
            for mix in MIXES:
                key = mix + "/" + target
                require(
                    self.total[key]["timelines"] == n * 8
                    and self.blind[key]["sources"] == n
                    and self.orders[key]["pairs"] == n * 4,
                    "incomplete_profiles",
                )
            for a, b in zip(MIXES, MIXES[1:]):
                require(
                    self.pairs[a + "_" + b + "/" + target]["pairs"] == n * 8,
                    "incomplete_pairs",
                )
        return dict(
            sources=self.sources,
            timelines=self.total,
            paired_orders=self.orders,
            paired_conditions=self.pairs,
            probe=self.blind,
            elapsed_ns={k: _percentiles(v) for k, v in self.costs.items()},
        )
