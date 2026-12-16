"""Invented host-time scenarios. Labels and delivery plans stay outside the actor."""

from __future__ import annotations

from itertools import permutations
from typing import NamedTuple

from producer_progress_model import Delivery, Message, Pick


class Scene(NamedTuple):
    name: str
    voices: tuple
    allowed: tuple = ()
    clear: bool = False
    fallback: bool = False

    def expected(self, rotation):
        # Only a registered diagnostic tie permits more than one clip.
        ports = [(role + rotation) % len(self.voices) for role in self.allowed]
        return Pick(min(ports, default=None), self.clear, self.fallback)


SCENES = (
    Scene("two", (100, 40), (0,), True),
    Scene("three", (100, 40, 26), (0,), True),
    Scene("four", (100, 40, 26, 15), (0,), True),
    Scene("later", (20, 35, 21, 100), (3,), True),
    Scene("loud_end", (100, 0, 0, 0), (0,)),
    Scene("no_voice", (0, 0, 0, 0)),
    Scene("one_detection", (100, "idle", "idle", "idle"), (0,)),
    Scene("silent", ("idle",) * 4),
    Scene("tie", (90, 90, 90, 90), (0, 1, 2, 3)),
    Scene("confidence", (90, 90, 10, 15), (1,)),
    Scene("narrow", (90, 80, 40, 15), (0,)),
    Scene("weak_tie", (30, 30, 90), (2,), True),
    Scene("disconnect", ("loss", 80, 15, 20), (1,), False, True),
    Scene("after_loss", ("loss", 20, 30, 100), (3,), False, True),
    Scene("reject", (100, "rejected", 20, 15)),
    Scene("chain", (100, 40, 20, 15)),
    Scene("uncertain", (100, 40)),
)

NORMAL = (
    "burst",
    "skew",
    "edge80",
    "edge160",
    "edge320",
    "hold96",
    "hold208",
    "hold400",
    "stalled",
    "replay",
)
CANCEL = (
    "gap",
    "conflicting_replay",
    "early_advance",
    "regression",
    "second_open",
    "stale_generation",
    "reopened",
    "interrupted",
    "overflow",
)
EXTRA = ("open_only", "late_end", "stale_cut", "on_cut", *CANCEL)


def scene_named(name):
    return next(s for s in SCENES if s.name == name)


def roster(scene):
    return tuple(11 + 3 * lane for lane in range(len(scene.voices)))


def groups():
    for scene in SCENES:
        size = len(scene.voices)
        for rotation in range(size):
            for mode in (*NORMAL, *(EXTRA if scene.name == "four" else ())):
                yield scene, mode, rotation, tuple(permutations(range(size)))


def interval(name, role):
    # Independent, nonaligned producer bounds in simulated host milliseconds.
    lo, hi = 180 + 11 * role, 220 + 11 * role
    left, right = 917 + role * 7, 944 + role * 7
    if role == 3 and name in ("later", "after_loss"):
        lo, hi = 585, 616
    if name == "chain":
        if role == 0:
            left, right = 650, 668
        if role == 2:
            lo, hi = 710, 740
    if name == "uncertain":
        if role == 0:
            left, right = 700, 725
        else:
            lo, hi = 686, 705
    return lo, hi, left, right


def channel(scene, mode, role, lane, generation):
    voice = scene.voices[role]
    lo, hi, last, end = interval(scene.name, role)
    late = mode in ("late_end", "stale_cut")
    if late and role == 0:
        last, end = 1160, 1174
    frontier = 1001 + 7 * role

    def packet(at, seq, emitted, kind, *fields):
        return Delivery(at, Message(lane, generation, seq, emitted, kind, *fields))

    if voice == "idle":
        return [packet(1040, 1, frontier + 2, "advance", frontier)]
    opening = packet(885 if lo == 585 else 850, 1, hi, "open", lo, hi)
    limited = packet(opening.at + 5, 2, hi + 3, "advance", lo)
    if voice == "loss":
        return [
            opening._replace(at=340),
            limited._replace(at=350),
            packet(850, 3, 570, "loss"),
        ]
    rejected = voice == "rejected"
    level = 0 if rejected else voice
    score = 95 if scene.name == "confidence" and role == 1 else 74
    peak = level * 10 + 10
    final = 2500 if scene.name == "loud_end" and role == 1 else level * 4 + 7
    close = packet(
        1200 if late and role == 0 else 1000,
        3,
        end,
        "rejected" if rejected else "closed",
        last,
        end,
        level,
        score,
        peak,
        final,
    )
    seal = packet(1040, 4, frontier + 2, "advance", frontier)
    if late:
        prior = [] if role == 0 else [seal]
        if mode != "stale_cut" or role != 1:
            prior.append(
                packet(1280, 4 + len(prior), 1260 + role, "advance", 1250 + role)
            )
        return [opening, limited, close, *prior]
    if scene.name == "four" and role == 0:
        if mode == "open_only":
            return [opening, limited]
        if mode == "on_cut":
            seal = seal._replace(event=seal.event._replace(low=965))
        if mode == "gap":
            return [opening, close, seal]
        if mode == "second_open":
            limited = limited._replace(event=opening.event._replace(seq=2))
        if mode == "early_advance":
            # This purported proof even passes all other end bounds, but
            # the speaker on this channel is still recording.
            return [opening, limited, packet(1025, 3, 1020, "advance", 1018)]
        if mode == "regression":
            seal = seal._replace(event=seal.event._replace(low=lo - 1))
        if mode == "stale_generation":
            close = close._replace(
                event=close.event._replace(generation=generation - 1)
            )
        if mode == "conflicting_replay":
            conflict = Delivery(1015, close.event._replace(voice=1))
            return [opening, limited, close, conflict, seal]
    return [opening, limited, close, seal]


def schedule(scene, mode, rotation, order, closing=None):
    """Permute delivery, never attributes. Guards are visible at the same instant."""
    generations = roster(scene)
    size = len(generations)
    if sorted(order) != list(range(size)) or not 0 <= rotation < size:
        raise ValueError("bad_order")
    if mode not in NORMAL and (mode not in EXTRA or scene.name != "four"):
        raise ValueError("unknown_mode")
    if closing is None:
        closing = order
    if sorted(closing) != sorted(order):
        raise ValueError("bad_closing")
    slow = 1 if scene.voices[0] == "loss" else 0
    stream = []
    for role in range(size):
        lane = (role + rotation) % size
        batch = channel(scene, mode, role, lane, generations[lane])
        if role == slow:
            if mode.startswith("edge"):
                batch[-1] = batch[-1]._replace(at=1000 + int(mode[4:]))
            if mode.startswith("hold"):
                end = 1000 + int(mode[4:])
                batch = [
                    p._replace(at=end - len(batch) + 1 + i) for i, p in enumerate(batch)
                ]
            if mode == "stalled":
                batch.pop()
        for packet in batch:
            delay = 0
            if mode == "skew":
                delay = (9 if packet.at == 1040 else 4) * order.index(lane)
            stream.append(packet._replace(at=packet.at + delay))
            if mode == "replay":
                stream.extend(packet._replace(at=packet.at + d) for d in (1, 930))
    if mode in ("interrupted", "overflow", "reopened"):
        stream.append(Delivery(1040 if mode == "interrupted" else 1015, mode))

    def position(p):
        if isinstance(p.event, str):
            return p.at, -1
        seats = closing if p.event.kind in ("closed", "rejected") else order
        return p.at, seats.index(p.event.lane)

    return tuple(sorted(stream, key=position))


class Proof(NamedTuple):
    first: int | None
    available: int | None
    invalid: bool

    def access(self, budget):
        if self.invalid:
            return "cancelled"
        if self.first is None:
            return "idle"
        if self.available is None:
            return "absent"
        if self.available >= self.first + budget:
            return "late"
        return "ready"


def _transcript(deliveries, generation):
    """Offline contract check, including any start after a false certificate."""
    first = {}
    for d in deliveries:
        m = d.event
        if m.generation != generation or m.emitted > d.at:
            return None
        if first.setdefault(m.seq, d).event != m:
            return None
    if len(first) > 8 or list(first) != list(range(1, len(first) + 1)):
        return None
    records = list(first.values())
    sent = [p.event.emitted for p in records]
    if sent != sorted(sent):
        return None
    opens = [p.event for p in records if p.event.kind == "open"]
    endings = [
        p.event for p in records if p.event.kind in ("loss", "closed", "rejected")
    ]
    advances = [p.event for p in records if p.event.kind == "advance"]
    if (
        len(opens) > 1
        or len(endings) > 1
        or len(opens) + len(endings) + len(advances) != len(records)
    ):
        return None
    if endings:
        final = endings[0]
        if final.kind == "loss":
            if final.seq != len(records):
                return None
        elif not opens or opens[0].seq >= final.seq or opens[0].high >= final.low:
            return None
    for a in advances:
        if a.low > a.emitted or any(p.seq < a.seq and p.low > a.low for p in advances):
            return None
        if opens and opens[0].low < a.low and (not endings or endings[0].seq >= a.seq):
            return None
    return records


def availability(stream, generations):
    """Reference from all producer histories. Never supplied to the actor."""
    messages = [p for p in stream if isinstance(p.event, Message)]
    closes = [p for p in messages if p.event.kind in ("closed", "rejected")]
    first = min((p.at for p in closes), default=None)
    lanes = [
        _transcript([p for p in messages if p.event.lane == lane], gen)
        for lane, gen in enumerate(generations)
    ]
    if len(messages) != len(stream) or any(rows is None for rows in lanes):
        return Proof(first, None, True)
    if first is None:
        return Proof(None, None, False)
    horizon = max(p.event.high for p in closes)
    certified = []
    for rows in lanes:
        claims = [p for p in rows if p.event.kind == "open"]
        finals = [p for p in rows if p.event.kind in ("loss", "closed", "rejected")]
        evidence = [
            p.at
            for p in rows
            if p.event.kind == "loss"
            or (p.event.kind == "advance" and p.event.low > horizon)
        ]
        if not evidence or (claims and not finals):
            return Proof(first, None, False)
        if finals:
            certified.append(finals[0].at)
        certified.append(min(evidence))
    return Proof(first, max(certified), False)
