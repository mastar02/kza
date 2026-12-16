"""One bounded synthetic election. No microphone, authorization or service APIs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

BUDGETS = (80, 160, 320)
POLICIES = ("timer", "progress")
CAPACITY = 8
ENDINGS = ("closed", "rejected")
FENCES = ("interrupted", "reopened", "overflow")


class Message(NamedTuple):
    """Producer time is a simulated host bound, independent of queue arrival."""

    lane: int
    generation: int
    seq: int
    emitted: int
    kind: str
    low: int = 0
    high: int = 0
    voice: int = 0
    confidence: int = 0
    peak: int = 0
    final: int = 0


class Delivery(NamedTuple):
    at: int
    event: Message | str  # str is a synchronous guard change, outside the queue.


class Pick(NamedTuple):
    lane: int | None = None
    clear: bool = False
    fallback: bool = False


class Decision(NamedTuple):
    at: int | None
    pick: Pick
    reason: str


class Inconsistent(ValueError):
    """An invalid stream cannot supply evidence for a recording."""


@dataclass(slots=True)
class Lane:
    generation: int
    offset: int = 0
    through: int = 0
    opened: Message | None = None
    ending: Message | None = None
    lost: bool = False
    history: list[Message] = field(default_factory=list)

    @property
    def pending(self):
        return self.opened is not None and self.ending is None and not self.lost

    def accept(self, m):
        if m.generation != self.generation:
            raise Inconsistent("generation")
        if m.seq <= self.offset:
            # Prior transactions have no authority to reopen this one.
            return
        i = m.seq - 1 - self.offset
        if i < len(self.history):
            if self.history[i] != m:
                raise Inconsistent("conflicting_replay")
            return
        if i != len(self.history) or i >= CAPACITY:
            raise Inconsistent("missing_or_excess_sequence")
        if self.lost or self.history and m.emitted < self.history[-1].emitted:
            raise Inconsistent("closed_or_backwards_stream")
        if m.kind in ("open", *ENDINGS):
            if not 0 <= m.low <= m.high <= m.emitted:
                raise Inconsistent("invalid_interval")
            if m.kind == "open":
                if self.opened or m.low < self.through:
                    raise Inconsistent("second_or_covered_open")
                self.opened = m
            else:
                if not self.pending or self.opened.high >= m.low:
                    raise Inconsistent("unmatched_close")
                self.ending = m
        elif m.kind == "advance":
            if not self.through <= m.low <= m.emitted:
                raise Inconsistent("invalid_advance")
            if self.pending and m.low > self.opened.low:
                raise Inconsistent("advanced_past_active")
            self.through = m.low
        elif m.kind == "loss":
            if self.ending:
                raise Inconsistent("lost_after_close")
            self.lost = True
        else:
            raise Inconsistent("unknown_message")
        self.history.append(m)


def reduce_set(lanes, now):
    """The same total reduction for both delivery policies. Never mutate lanes."""
    if any(p.pending for p in lanes):
        return Decision(now, Pick(), "open")
    entries = [p for p in lanes if p.ending]
    if not entries:
        return Decision(now, Pick(), "quiet")
    if any(p.ending.kind == "rejected" for p in entries):
        return Decision(now, Pick(), "rejected")
    if max(p.opened.high for p in entries) >= min(p.ending.low for p in entries):
        return Decision(now, Pick(), "uncertain_overlap")
    # A high final RMS on a nonvoiced endpoint supplies no localization.
    # Its presence can only prevent clarity, never veto the only vocal clip.
    voiced = sorted(
        (p.ending for p in entries if p.ending.voice),
        key=lambda e: (-e.voice, -e.confidence, e.lane),
    )
    if not voiced:
        return Decision(now, Pick(), "unvoiced")
    lead = voiced[0]
    missing = any(p.lost for p in lanes)
    clear = (
        not missing
        and len(voiced) == len(entries)
        and len(voiced) >= 2
        and lead.voice**2 >= 2 * voiced[1].voice ** 2
    )
    return Decision(now, Pick(lead.lane, clear, missing), "selected")


class Election:
    """Process only delivered events. The latch emits at most once per election."""

    def __init__(self, generations, budget, policy):
        if (
            not 2 <= len(generations) <= 4
            or any(type(g) is not int or g < 1 for g in generations)
            or policy not in POLICIES
            or type(budget) is not int
            or budget not in BUDGETS
        ):
            raise ValueError("invalid_election")
        self.lanes = [Lane(g) for g in generations]
        self.budget, self.policy = budget, policy
        self.deadline = self.decision = None
        self.now = 0
        self.transferred = False

    def successor(self):
        """Explicit clean handoff after certified completion; never renew a timer."""
        if (
            self.transferred
            or self.policy != "progress"
            or not self.decision
            or self.decision.reason != "selected"
            or not self.ready()
            or any(p.lost for p in self.lanes)
        ):
            raise ValueError("unsafe_handoff")
        other = Election(
            tuple(p.generation for p in self.lanes), self.budget, self.policy
        )
        self.transferred = True
        other.now = self.now
        for old, new in zip(self.lanes, other.lanes, strict=True):
            new.offset = old.offset + len(old.history)
            new.through = old.through
        return other

    def ready(self):
        target = max((p.ending.high for p in self.lanes if p.ending), default=None)
        return target is not None and all(
            not p.pending and (p.lost or p.through > target) for p in self.lanes
        )

    def _finish(self, choice):
        if self.decision is not None:
            return None
        self.decision = choice
        return choice

    def expire(self):
        if self.decision is not None:
            return None
        if self.deadline is None:
            return self._finish(Decision(None, Pick(), "idle"))
        if self.policy == "timer":
            return self._finish(reduce_set(self.lanes, self.deadline))
        return self._finish(Decision(self.deadline, Pick(), "timeout"))

    def ingest(self, packet):
        now, m = packet
        if type(now) is not int or now < self.now:
            raise ValueError("invalid_queue_time")
        self.now = now
        if self.decision is not None:
            # A closed election ignores exact replays. Any new traffic or
            # guard change before handoff invalidates its old sequence fence.
            if (
                not isinstance(m, Message)
                or not 0 <= m.lane < len(self.lanes)
                or m not in self.lanes[m.lane].history
            ):
                self.transferred = True
            return None
        if self.deadline is not None and (
            now > self.deadline or (now == self.deadline and not isinstance(m, str))
        ):
            return self.expire()
        if isinstance(m, str):
            if m not in FENCES:
                raise ValueError("invalid_fence")
            return self._finish(Decision(now, Pick(), m))
        if (
            not isinstance(m, Message)
            or any(type(x) is not int or x < 0 for x in (*m[:4], *m[5:]))
            or m.seq == 0
            or m.lane >= len(self.lanes)
            or m.emitted > now
        ):
            raise ValueError("invalid_message")
        p = self.lanes[m.lane]
        try:
            p.accept(m)
        except Inconsistent as problem:
            return self._finish(Decision(now, Pick(), str(problem)))
        if self.deadline is None and p.ending:
            self.deadline = now + self.budget
        if self.policy == "progress" and self.ready():
            return self._finish(reduce_set(self.lanes, now))
        return None


def play(stream, generations, budget, policy):
    actor = Election(generations, budget, policy)
    outputs = []
    for arrival in stream:
        received = actor.ingest(arrival)
        if received is not None:
            outputs.append(received)
    at_end = actor.expire()
    if at_end is not None:
        outputs.append(at_end)
    return tuple(outputs)
