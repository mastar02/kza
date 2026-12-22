"""HF483. Virtual board, capture service and clocks; no live observations."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest

from test_xvf_monitor import _block, watch as parser
from test_xvf_right_trial import Board, probe_doubles
import xvf_right_trial as trial


ROOM = "escritorio"
S = 1_000_000_000
BASE = 900 * S
EPOCH = 1_800_000_000 * S


def stamp(ns):
    return dict(monotonic_ns=BASE + ns, time_ns=EPOCH + ns)


class Rig:
    def __init__(self, patch):
        self.dev = Board()
        self.entered = self.closed = False
        self.t = self.cost = self.phase = 0
        self.guards = self.fetches = self.stamps = 0
        self.gaps = set()
        self.control_gaps = set()
        self.waits = {}
        self.costs = {}
        self.disturb = lambda: None
        self.offset = lambda: 0
        self.allowed = lambda: True
        check = trial.monitor.check
        self.watch, self.audio, self.rows = probe_doubles(patch)
        patch.setattr(trial.monitor, "check", check)
        for key in (
            "_FLOOR",
            "_PEER_VOICE",
            "_SOFT_PAIRS",
            "_RAW_PAIRS",
            "_raw_pair_counts",
        ):
            setattr(self.watch, key, getattr(parser, key))
        self.rows.update({name: _block(1, True) for name in self.rows})
        fetch = self.watch.coverage_snapshot

        def coverage(*args, **kwargs):
            self.fetches += 1
            self.cost += self.costs.pop(self.t, 0)
            return fetch(*args, **kwargs)

        self.watch.coverage_snapshot = coverage
        patch.setattr(trial, "device", self.device)
        patch.setattr(trial, "time", self)
        patch.setattr(
            trial,
            "_observe",
            partial(trial._observe, now=self.monotonic, wait=self.tick),
        )

    @contextmanager
    def device(self, rooms, name):
        assert name == ROOM and rooms is None
        self.entered = True
        try:
            yield self.dev
        finally:
            self.closed = True

    def sleep(self, seconds):
        assert seconds == 0.125

    def monotonic(self):
        return self.monotonic_ns() / S

    def monotonic_ns(self):
        return BASE + self.t * S + self.cost

    def time_ns(self):
        self.stamps += 1
        # A measurement clock is never needed to restore the board.
        assert self.closed or len(self.dev.writes) < 2
        return EPOCH + self.t * S + self.cost + self.offset()

    def tick(self, seconds):
        assert seconds == 1
        step = self.waits.get(self.t, 1)
        self.t += step
        self.audio.uptime += step * 1000
        for port in self.audio.ports.values():
            port["frames"] += 12 * step
        block = 1 + (self.t + self.phase) // 60
        self.rows[ROOM] = None if self.t in self.gaps else _block(block, True)
        self.rows["hall"] = None if self.t in self.control_gaps else _block(1, True)
        self.disturb()

    def guard(self):
        self.guards += 1
        return self.allowed()

    def run(self, profile="fast", *, old=False):
        args = (self.watch, self.audio, None, ROOM, profile)
        if old:
            return trial.measure(*args, 2, self.guard, bracketed=True)
        return trial.measure_blocks(*args, self.guard)


@pytest.mark.parametrize("profile", ["fast", "reference", "auto"])
def test_original_v5_checks_and_counts_are_identical(monkeypatch, profile):
    def prepare(patch):
        rig = Rig(patch)
        rig.gaps = {12, 13, 97, 157, 205}
        rig.control_gaps = {14, 167}
        return rig

    with monkeypatch.context() as patch:
        original = prepare(patch)
        baseline = original.run(profile, old=True)
        assert original.stamps == 0
    current = prepare(monkeypatch)
    result = current.run(profile)
    assert result.keys() == {"result", "clock"}
    assert result["result"] == baseline
    assert baseline["counts"]["measured_frames"] == 1500
    assert baseline["target_bracketed_polls"] == 5
    assert baseline["other_room_unavailable_polls"] == 2
    assert current.guards == original.guards == 250
    assert current.fetches == original.fetches == 247
    assert current.stamps == 2 * 241 + 2
    assert current.closed and current.dev.writes == original.dev.writes
    assert current.dev.route == (7, 3)
    assert [x["unavailable_polls"] for x in result["clock"]["edges"]] == [0, 2, 1, 1, 1]


def test_partial_transition_and_two_complete_interiors_include_fetch_uncertainty(
    monkeypatch,
):
    rig = Rig(monkeypatch)
    rig.phase = 42
    # Each of the two polls bracketing B2 itself takes an eighth second.
    rig.costs = {77: S // 8, 78: S // 8}
    clock = rig.run()["clock"]
    edges = []
    for i, t in enumerate((0, 18, 78, 138, 198)):
        edges.append(
            dict(
                index=i,
                polls=(1, 18, 60, 60, 60)[i],
                unavailable_polls=0,
                before=stamp(max(0, t - 1) * S + (S // 4 if i > 2 else 0)),
                after=stamp(t * S + (S // 4 if i >= 2 else 0)),
            )
        )
    margin = S // 10
    start = stamp(78 * S + S // 4 + margin)
    end = stamp(197 * S + S // 4 - margin)
    assert clock == dict(
        schema="xvf-hf483-v1",
        margin_ns=margin,
        edges=edges,
        interior=dict(start=start, end=end),
        blocks=[
            dict(start=start, end=stamp(137 * S + S // 4 - margin)),
            dict(start=stamp(138 * S + S // 4 + margin), end=end),
        ],
    )


def test_four_second_edge_limit_is_inclusive(monkeypatch):
    rig = Rig(monkeypatch)
    rig.waits = {179: 4}
    edge = rig.run()["clock"]["edges"][3]
    assert edge["before"] == stamp(179 * S)
    assert edge["after"] == stamp(183 * S)


def test_clock_slew_is_bounded_across_all_polls(monkeypatch):
    rig = Rig(monkeypatch)
    rig.offset = lambda: rig.t * (S // 10) // 240
    result = rig.run()
    assert result["clock"]["edges"][4]["after"]["time_ns"] == EPOCH + 240 * S + S // 10


@pytest.mark.parametrize("fault", ["wide", "wall", "slew", "backward", "exit", "read"])
def test_invalid_clock_suppresses_result_after_restore(monkeypatch, fault):
    rig = Rig(monkeypatch)
    if fault == "wide":
        rig.waits = {179: 5}
    elif fault == "wall":
        rig.offset = lambda: S // 10 + 1 if rig.t == 39 else 0
    elif fault == "slew":
        rig.offset = lambda: rig.t * 500_000
    elif fault == "backward":
        rig.offset = lambda: -2 * S if rig.t == 81 else 0
    elif fault == "exit":
        rig.offset = lambda: (S // 10 + 1) * rig.closed
    else:

        def failed_read():
            if rig.t == 215:
                raise OSError
            return 0

        rig.offset = failed_read
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        rig.run()
    assert rig.t == 240 and rig.closed
    assert rig.dev.writes == [bytes((6, 2)), bytes((7, 3))]
    assert rig.dev.route == (7, 3)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("crossing_gap", "hf110_invalid"),
        ("early", "hf110_invalid"),
        ("jump", "hf13_invalid"),
        ("fake", "hf13_invalid"),
        ("stale", "hf110_invalid"),
        ("mute", "hf110_invalid"),
        ("withdraw", "hf110_invalid"),
        ("restore", "hf110_unverified"),
    ],
)
def test_unverified_or_interrupted_trial_never_builds_interiors(
    monkeypatch, fault, code
):
    rig = Rig(monkeypatch)

    def disturb():
        if rig.t == 174:
            if fault == "early":
                rig.rows[ROOM] = _block(4, True)
            elif fault == "stale":
                rig.audio.ports["hall"]["stale"] = True
            elif fault == "mute":
                rig.dev.registers["GPI_READ_VALUES"] = (0, 1, 1)
        if rig.t == 180:
            if fault == "jump":
                rig.rows[ROOM] = _block(5, True)
            elif fault == "fake":
                rig.rows[ROOM] = dict(_block(3, True), low_frames=400)

    rig.disturb = disturb
    if fault == "crossing_gap":
        rig.gaps = {179}
    elif fault == "withdraw":
        rig.allowed = lambda: len(rig.dev.writes) != 2
    elif fault == "restore":
        rig.dev.lost = dict.fromkeys((2, 3, 4), "unapplied")
    monkeypatch.setattr(trial, "_bounds", lambda *_: pytest.fail("premature result"))
    error = trial.UnverifiedRestore if fault == "restore" else ValueError
    with pytest.raises(error, match=f"^{code}$"):
        rig.run()
    assert rig.closed
    if fault != "restore":
        assert rig.dev.route == (7, 3)


@pytest.mark.parametrize("clock", ["wall", "monotonic"])
def test_four_seconds_must_hold_on_each_clock(monkeypatch, clock):
    rig = Rig(monkeypatch)
    rig.waits = {179: 4}
    if clock == "wall":
        rig.offset = lambda: int(rig.t >= 183)
    else:
        rig.costs = {183: 1}
        rig.offset = lambda: -rig.cost
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        rig.run()
    assert rig.closed and rig.dev.route == (7, 3)


def test_failed_initial_clock_does_not_enter_trial(monkeypatch):
    rig = Rig(monkeypatch)
    rig.time_ns = lambda: 0
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        rig.run()
    assert not rig.entered and not rig.dev.writes
    assert rig.fetches == rig.guards == 0


def test_slow_clock_read_is_included_in_drift_budget(monkeypatch):
    rig = Rig(monkeypatch)
    wall = rig.time_ns

    def sampled():
        t = wall()
        if rig.t == 41 and not rig.cost:
            rig.cost = S // 10 + 1
        return t

    rig.time_ns = sampled
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        rig.run()
    assert rig.closed and rig.dev.route == (7, 3)


@pytest.mark.parametrize(
    "second",
    [
        (5, 99, 5),  # Only wall time retreats by 1 ns.
        (4, 100, 5),  # The next read starts before the previous one ended.
        (6, 100, 5),  # Reversed monotonic bracket within a single read.
    ],
)
def test_stamp_order_violations_below_relative_drift_budget(second):
    first = (5, 100, 5)
    trial._check_stamps([first, first])
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        trial._check_stamps([first, second])


def test_stamp_order_may_touch_but_never_overlap_the_previous_read():
    first = (4, 100, 6)
    trial._check_stamps([first, (6, 100, 7)])
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        trial._check_stamps([first, (5, 100, 7)])


class DerivedInt(int):
    pass


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("value", [True, 1.0, DerivedInt(1)])
def test_each_timestamp_requires_a_native_integer(index, value):
    stamp = [1, 1, 1]
    trial._check_stamps([stamp])
    stamp[index] = value
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        trial._check_stamps([stamp])


@pytest.mark.parametrize(
    ("valid", "invalid"),
    [
        ((0, 1, 0), (-1, 1, 0)),
        ((0, 1, 0), (0, 0, 0)),
        ((0, 2**64 - 1, 0), (0, 2**64, 0)),
        ((2**64 - 1, 1, 2**64 - 1), (2**64 - 1, 1, 2**64)),
    ],
)
def test_stamp_range_bounds(valid, invalid):
    trial._check_stamps([valid])
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        trial._check_stamps([invalid])


def test_common_slew_has_no_external_reference(monkeypatch):
    rig = Rig(monkeypatch)

    def drift_together():
        rig.cost += 500_000

    # The same 120 ms slew as the wall-only rejection above now affects
    # both clocks together. Their offset stays fixed across the 240 ticks.
    rig.disturb = drift_together
    last = rig.run()["clock"]["edges"][4]
    assert rig.closed and rig.dev.route == (7, 3)
    assert rig.t == 240
    assert last["after"] == stamp(240 * S + 120_000_000)


def test_poll_spacing_uses_previous_fetch_end_even_inside_a_block():
    def at(ns):
        return BASE + ns, EPOCH + ns + 1, BASE + ns + 2

    # Two 2 ns clock brackets and a 2 ns fetch, followed by exactly 1 s.
    step = S + 6
    samples = [
        (at(t * step + 2), at(t * step + 6), 750 * (1 + t // 60)) for t in range(241)
    ]
    opening, closing = at(0), at(241 * step)
    before, after, frames = samples[42]
    a, wall, b = before
    # Make wall time short by 1 ns. Only the monotonic separation matters.
    samples[42] = ((a, wall - 3, b), after, frames)
    prev = samples[41][1]
    assert a - prev[2] == S and wall - 3 - prev[1] == S - 1
    assert len(trial._bounds(opening, samples, closing, 0)["edges"]) == 5
    # Move just the first monotonic reading 1 ns into the required pause.
    # Using either inner endpoint of the two clock brackets would miss it.
    for realtime in (wall - 3, wall):
        samples[42] = ((a - 1, realtime, b), after, frames)
        with pytest.raises(ValueError, match="^hf483_invalid$"):
            trial._bounds(opening, samples, closing, 0)


@pytest.mark.parametrize("phase", ["open", "active", "after", "exit"])
@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("fault", [OSError, OverflowError])
def test_clock_fault_at_each_read_rejects_trial(monkeypatch, phase, index, fault):
    rig = Rig(monkeypatch)
    calls = []
    fetches = []

    def read(which):
        if (
            (phase == "open" and not rig.entered)
            or (
                phase in ("active", "after")
                and rig.t == 215
                and rig.dev.route == (6, 2)
            )
            or (phase == "exit" and rig.closed)
        ):
            calls.append(which)
            fetches.append(rig.fetches)
            if len(calls) == index + 1 + (3 if phase == "after" else 0):
                raise fault
        return getattr(rig, which)()

    # Fail only the observation clock, never HF110's existing monotonic timer.
    clock = SimpleNamespace(
        sleep=rig.sleep,
        monotonic=rig.monotonic,
        time_ns=partial(read, "time_ns"),
        monotonic_ns=partial(read, "monotonic_ns"),
    )
    monkeypatch.setattr(trial, "time", clock)
    with pytest.raises(ValueError, match="^hf483_invalid$"):
        rig.run()
    order = ["monotonic_ns", "time_ns", "monotonic_ns"]
    if phase == "after":
        assert calls == order + order[: index + 1]
        assert fetches == [fetches[0]] * 3 + [fetches[0] + 1] * (index + 1)
    else:
        assert calls[: index + 1] == order[: index + 1]
    if phase == "open":
        assert not rig.entered and not rig.closed and not rig.dev.writes
        assert rig.guards == rig.fetches == 0
    else:
        assert rig.entered and rig.closed
        assert rig.t == 240 and rig.guards == 250 and rig.fetches == 247
        assert rig.dev.writes == [bytes((6, 2)), bytes((7, 3))]
        assert rig.dev.route == (7, 3)
